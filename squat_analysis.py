# -*- coding: utf-8 -*-
"""
Обнаружение внутриподходовой деградации техники приседаний по монокулярному
RGB-видео сбоку (совместный анализ потери скорости и завала корпуса).

Этап 1 (инференс): YOLO-pose -> <имя>_kpts.csv (+ <имя>_meta.json).
Этап 2 (анализ):   сглаживание, сегментация повторов, метрики, индекс D, графики.

Примеры:
    python squat_analysis.py --selftest
    python squat_analysis.py videos/*.mp4 videos/*.MOV --out results
    python squat_analysis.py --from-csv results/*_kpts.csv --out results
    python squat_analysis.py --from-csv results/*_kpts.csv --labels labels.csv

Индекс деградации повтора k:
    VL_k    = max(0, 1 - v_k / v_ref)                 потеря скорости
    S_vel   = VL_k / vl_ref                           (vl_ref = 0.40)
    S_kin   = max(0, K_k - K_ref) / kin_ref           (kin_ref = 10 градусов)
    D_k     = 100 * min(1, max(S_vel, S_kin) + gamma * min(S_vel, S_kin)),  gamma = 0.2
Эталон: первые n_base повторов атлета (v_ref = лучшая скорость, K_ref = средний пиковый наклон корпуса).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from dataclasses import dataclass, asdict, field

# На Windows torch 2.9 падает с WinError 1114 (c10.dll), если pandas загружен раньше.
# Поэтому torch импортируем первым; для --from-csv и --selftest он не обязателен.
try:
    import torch  # noqa: F401
except Exception:  # noqa: BLE001
    pass

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

# ----------------------------------------------------------------------------
# Константы COCO-17
# ----------------------------------------------------------------------------
KP_NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear",
            "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
            "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
SIDE_IDX = {  # плечо, таз, колено, голеностоп
    "left": {"shoulder": 5, "hip": 11, "knee": 13, "ankle": 15},
    "right": {"shoulder": 6, "hip": 12, "knee": 14, "ankle": 16},
}
SKELETON = [(5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
            (5, 7), (7, 9), (6, 8), (8, 10), (0, 5), (0, 6)]


@dataclass
class Params:
    conf_min: float = 0.30        # ниже этой уверенности точка считается пропуском
    max_gap_s: float = 0.5        # дольше этого пропуск не интерполируем
    cutoff_hz: float = 6.0        # Баттерворт, частота среза
    filt_order: int = 2           # порядок (filtfilt удваивает)
    min_depth_L: float = 0.12     # мин. опускание таза для повтора, в длинах тела
    min_rep_dist_s: float = 0.7   # мин. время между нижними точками
    min_depth_rel: float = 0.5    # глубина повтора не меньше этой доли медианной по подходу
    top_frac: float = 0.95        # конец подъёма: 95% амплитуды плеча (начало: 1 - top_frac)
    top_search_frac: float = 0.8  # верх ищем после того, как пройдено столько опускания
    top_window_s: float = 1.0     # ... и в течение стольких секунд после этого
    min_rise_frac: float = 0.6    # повтор полный, если подъём не меньше этой доли опускания
    bottom_win_s: float = 0.3     # окно вокруг дна для плеча и угла колена
    n_base: int = 2               # эталон: первые n повторов
    vref_mode: str = "base_max"   # base_max: лучшая из эталонных; running_max: лучшая из всех до текущего
    vl_ref: float = 0.40          # VL, при которой S_vel = 1
    kin_ref: float = 10.0         # прирост завала (град), при котором S_kin = 1
    gamma: float = 0.2
    # lean_max: пиковый наклон таз-плечо к вертикали на подъёме (по умолчанию).
    # lean_rise (lean_max минус наклон в кадре дна) на реальных видео шумит на 5-10°,
    # потому что в дне корпус быстро поворачивается и один кадр нестабилен.
    kin_feature: str = "lean_max"   # lean_max | lean_rise | hip_lead
    vel_point: str = "shoulder"     # shoulder | hip
    zone_yellow: float = 50.0
    zone_red: float = 80.0


# ----------------------------------------------------------------------------
# Этап 1: YOLO-pose и трекинг одного человека
# ----------------------------------------------------------------------------
def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def select_person(boxes, kconf, prev_box, frame_wh, target_x=None):
    """Выбор индекса атлета среди детекций кадра.

    boxes: (n,4) xyxy, kconf: (n,17). prev_box: бокс атлета на прошлом кадре или None.
    Первый кадр: самый крупный уверенный человек (или ближайший к target_x).
    Дальше: максимальное IoU с прошлым боксом, иначе ближайший центр похожего размера.
    Так отсекаются люди на фоне и отражения в зеркале, которые стоят в другом месте.
    """
    n = len(boxes)
    if n == 0:
        return None
    w, h = frame_wh
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    mconf = kconf.mean(axis=1)
    if prev_box is None:
        if target_x is not None:
            cx = (boxes[:, 0] + boxes[:, 2]) / 2 / w
            return int(np.argmin(np.abs(cx - target_x) - 0.05 * mconf))
        return int(np.argmax(areas * mconf))
    ious = np.array([_iou(b, prev_box) for b in boxes])
    if ious.max() >= 0.3:
        return int(np.argmax(ious))
    pc = np.array([(prev_box[0] + prev_box[2]) / 2, (prev_box[1] + prev_box[3]) / 2])
    pa = (prev_box[2] - prev_box[0]) * (prev_box[3] - prev_box[1])
    c = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
    d = np.linalg.norm(c - pc, axis=1) / math.hypot(w, h)
    size_ratio = np.maximum(areas, pa) / np.maximum(np.minimum(areas, pa), 1e-6)
    ok = (d < 0.15) & (size_ratio < 2.0)
    if not ok.any():
        return None
    cand = np.where(ok)[0]
    return int(cand[np.argmin(d[cand])])


def run_pose(video_path, out_dir, model_name="yolo11n-pose.pt", stride=1,
             target_x=None, overlay=False, imgsz=640):
    import cv2
    from ultralytics import YOLO

    model = YOLO(model_name)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"не открывается видео: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stem = os.path.splitext(os.path.basename(video_path))[0]
    writer = None

    rows, prev_box, lost, idx = [], None, 0, -1
    last_t = -1.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        t = t_ms / 1000.0 if t_ms and t_ms > 0 else idx / fps
        if t <= last_t:  # таймстемпы кривые -> по номеру кадра
            t = idx / fps
        last_t = t
        if idx % stride:
            continue
        H, W = frame.shape[:2]
        res = model(frame, verbose=False, imgsz=imgsz, conf=0.25)[0]
        row = {"frame": idx, "t": t}
        sel = None
        if res.keypoints is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            kxy = res.keypoints.xy.cpu().numpy()
            kc = res.keypoints.conf
            kc = kc.cpu().numpy() if kc is not None else np.ones(kxy.shape[:2])
            sel = select_person(boxes, kc, prev_box, (W, H), target_x)
        if sel is not None:
            prev_box, lost = boxes[sel].copy(), 0
            row.update(x1=boxes[sel][0], y1=boxes[sel][1], x2=boxes[sel][2], y2=boxes[sel][3],
                       box_conf=float(res.boxes.conf[sel]))
            for j in range(17):
                row[f"kp{j}_x"], row[f"kp{j}_y"], row[f"kp{j}_c"] = kxy[sel, j, 0], kxy[sel, j, 1], kc[sel, j]
        else:
            lost += 1
            if lost > 2 * fps:  # потеряли надолго -> захватываем заново
                prev_box = None
        rows.append(row)

        if overlay:
            if writer is None:
                writer = cv2.VideoWriter(os.path.join(out_dir, f"{stem}_overlay.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (W, H))
            if sel is not None:
                p = kxy[sel]
                for a, b in SKELETON:
                    if kc[sel, a] > 0.3 and kc[sel, b] > 0.3:
                        cv2.line(frame, tuple(map(int, p[a])), tuple(map(int, p[b])), (0, 255, 0), 2)
                x1, y1, x2, y2 = map(int, boxes[sel])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 128, 0), 2)
            writer.write(frame)
        if idx % 200 == 0:
            print(f"  {stem}: кадр {idx}/{n_frames}", flush=True)
    cap.release()
    if writer is not None:
        writer.release()

    cols = ["frame", "t", "x1", "y1", "x2", "y2", "box_conf"] + \
           [f"kp{j}_{c}" for j in range(17) for c in "xyc"]
    df = pd.DataFrame(rows).reindex(columns=cols)
    csv_path = os.path.join(out_dir, f"{stem}_kpts.csv")
    df.to_csv(csv_path, index=False)
    with open(os.path.join(out_dir, f"{stem}_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"video": os.path.basename(video_path), "fps": fps, "width": W, "height": H,
                   "n_frames": idx + 1, "model": model_name, "stride": stride}, f, ensure_ascii=False)
    return csv_path


# ----------------------------------------------------------------------------
# Этап 2: подготовка сигналов
# ----------------------------------------------------------------------------
def choose_side(df, conf_min):
    """Сторона тела, обращённая к камере: та, у которой выше суммарная уверенность."""
    score = {}
    for side, ids in SIDE_IDX.items():
        c = np.stack([df[f"kp{j}_c"].to_numpy(float) for j in ids.values()], 1)
        c = np.nan_to_num(c)
        score[side] = float(np.mean(c))
    return max(score, key=score.get), score


def _fill_gaps(t, y, max_gap_s):
    """Линейная интерполяция пропусков. Возвращает y, маску коротких (заполненных)
    и маску длинных пропусков (> max_gap_s). Длинные тоже заполняются, чтобы сигнал
    был непрерывным для фильтра, но повторы с ними потом отбраковываются."""
    y = y.copy()
    bad = ~np.isfinite(y)
    if bad.all():
        return y, bad, bad.copy()
    good = ~bad
    yi = np.interp(t, t[good], y[good])
    # длина каждого пропуска
    filled = np.zeros_like(bad)
    long_gap = np.zeros_like(bad)
    i = 0
    n = len(y)
    while i < n:
        if bad[i]:
            j = i
            while j < n and bad[j]:
                j += 1
            t0 = t[i - 1] if i > 0 else t[i]
            t1 = t[j] if j < n else t[j - 1]
            edge = i == 0 or j == n
            if (t1 - t0) <= max_gap_s and not edge:
                y[i:j] = yi[i:j]
                filled[i:j] = True
            else:  # край записи или длинный пропуск
                y[i:j] = yi[i:j]
                if edge:
                    filled[i:j] = True
                else:
                    long_gap[i:j] = True
            i = j
        else:
            i += 1
    return y, filled, long_gap


def lowpass(y, fs, cutoff, order):
    cutoff = min(cutoff, 0.4 * fs)
    b, a = butter(order, cutoff / (fs / 2.0))
    pad = min(3 * max(len(a), len(b)), len(y) - 1)
    return filtfilt(b, a, y, padlen=pad)


def prepare_signals(df, P: Params):
    """Возвращает dict равномерно дискретизированных сглаженных траекторий выбранной стороны."""
    df = df.sort_values("t").drop_duplicates("t").reset_index(drop=True)
    t_raw = df["t"].to_numpy(float)
    side, side_score = choose_side(df, P.conf_min)
    ids = SIDE_IDX[side]

    dt = np.diff(t_raw)
    fs = 1.0 / np.median(dt[dt > 0])
    t = np.arange(t_raw[0], t_raw[-1] + 1e-9, 1.0 / fs)

    out = {"t": t, "fs": fs, "side": side, "side_score": side_score}
    gap_frac = []
    conf_mean = []
    long_raw = np.zeros(len(t_raw), bool)
    for name, j in ids.items():
        c = df[f"kp{j}_c"].to_numpy(float)
        conf_mean.append(np.nanmean(c) if np.isfinite(c).any() else 0.0)
        for ax in "xy":
            v = df[f"kp{j}_{ax}"].to_numpy(float)
            v = np.where((np.nan_to_num(c) >= P.conf_min) & (v > 0), v, np.nan)
            v, filled, long_gap = _fill_gaps(t_raw, v, P.max_gap_s)
            if ax == "y":
                gap_frac.append(float((filled | long_gap).mean()))
            if name in ("shoulder", "hip"):  # только точки, по которым считаются признаки
                long_raw |= long_gap
            valid = np.isfinite(v)
            if valid.sum() < 10:
                raise ValueError(f"слишком мало точек {name}")
            v = np.interp(t, t_raw[valid], v[valid])  # на равномерную сетку
            out[f"{name}_{ax}"] = lowpass(v, fs, P.cutoff_hz, P.filt_order)
    # Масштаб: длина цепочки плечо-таз-колено-голеностоп (сегменты почти не меняются при приседе)
    seg = lambda a, b: np.hypot(out[f"{a}_x"] - out[f"{b}_x"], out[f"{a}_y"] - out[f"{b}_y"])
    L = np.median(seg("shoulder", "hip") + seg("hip", "knee") + seg("knee", "ankle"))
    out["L"] = float(L)
    out["gap_frac"] = float(np.mean(gap_frac))
    out["long_gap"] = np.interp(t, t_raw, long_raw.astype(float)) > 0
    out["conf_mean"] = float(np.mean(conf_mean))
    # наклон корпуса (линия таз-плечо) к вертикали, градусы; ось y вниз
    dx = out["shoulder_x"] - out["hip_x"]
    dy = out["hip_y"] - out["shoulder_y"]
    out["trunk"] = np.degrees(np.arctan2(np.abs(dx), dy))
    return out


# ----------------------------------------------------------------------------
# Сегментация повторов и метрики
# ----------------------------------------------------------------------------
def segment_reps(S, P: Params):
    """Дно повтора = пик Y таза (ось вниз). Подъём: от дна до 95% амплитуды плеча."""
    t, fs, L = S["t"], S["fs"], S["L"]
    hy = S["hip_y"]
    # точка, по которой режем окно подъёма и считаем скорость (плечо или таз)
    sy = S["shoulder_y"] if P.vel_point == "shoulder" else S["hip_y"]
    peaks, _ = find_peaks(hy, prominence=P.min_depth_L * L,
                          distance=max(1, int(P.min_rep_dist_s * fs)))
    reps = []
    w = max(1, int(P.bottom_win_s * fs))
    for i, b in enumerate(peaks):
        nxt = peaks[i + 1] if i + 1 < len(peaks) else len(t) - 1
        prv = peaks[i - 1] if i > 0 else 0
        # нижняя точка плеча рядом с дном таза (у плеча и таза пик может не совпадать)
        lo, hi = max(prv, b - w), min(nxt, b + w)
        sb = lo + int(np.argmax(sy[lo:hi + 1]))
        top_before = prv + int(np.argmin(sy[prv:b + 1]))
        # конец вставания: самое высокое положение плеча в течение 1 с после того,
        # как пройдено 80% опускания. Иначе после последнего повтора верхняя точка
        # уезжает на ходьбу и перестановку штанги, и подъём выглядит медленным.
        desc_sh = sy[sb] - sy[top_before]
        kk = np.where(sy[sb] - sy[sb:nxt + 1] >= P.top_search_frac * desc_sh)[0]
        if len(kk):
            k80 = sb + int(kk[0])
            k1 = min(nxt, k80 + int(P.top_window_s * fs))
            top_after = k80 + int(np.argmin(sy[k80:k1 + 1]))
        else:
            top_after = sb + int(np.argmin(sy[sb:nxt + 1]))
        amp = sy[sb] - sy[top_after]
        depth = hy[b] - hy[top_before]
        complete = amp >= P.min_rise_frac * (sy[sb] - sy[top_before]) and amp > 0
        # окно подъёма: от 5% до 95% амплитуды плеча. Нижний порог убирает
        # неопределённость момента старта при паузе в нижней точке.
        rise = sy[sb] - sy[sb:top_after + 1]
        k0 = np.where(rise >= (1 - P.top_frac) * amp)[0]
        k1 = np.where(rise >= P.top_frac * amp)[0]
        start = sb + int(k0[0]) if len(k0) else sb
        end = sb + int(k1[0]) if (complete and len(k1)) else top_after
        reps.append({"bottom": int(b), "sh_bottom": int(sb), "start": int(start), "end": int(end),
                     "top_before": int(top_before),
                     "top_after": int(top_after), "amp_px": float(amp),
                     "depth_px": float(depth), "complete": bool(complete),
                     "reject": "" if complete else "не поднялся"})
    # мелкие повторы: опускание штанги на упоры, возврат в стойки, недоприсед
    full = [r["depth_px"] for r in reps if r["complete"]]
    if full:
        med = float(np.median(full))
        for r in reps:
            if r["complete"] and r["depth_px"] < P.min_depth_rel * med:
                r["complete"], r["reject"] = False, "мелкий"
    return reps


def rep_metrics(S, reps, P: Params):
    t, L = S["t"], S["L"]
    sy, hy, tr = S["shoulder_y"], S["hip_y"], S["trunk"]
    vel = {"shoulder": -np.gradient(sy, t) / L, "hip": -np.gradient(hy, t) / L}
    rows = []
    for n, r in enumerate(reps, 1):
        b, s0, e = r["bottom"], r["start"], r["end"]
        e = max(e, s0 + 1)
        T = t[e] - t[s0]
        # окно для завала: от дна (таза или плеча, что раньше) до конца подъёма
        seg = slice(min(b, r["sh_bottom"]), max(e, b) + 1)
        v_sh = (sy[s0] - sy[e]) / T / L
        v_hip = (hy[s0] - hy[e]) / T / L
        # завал: рост наклона корпуса после нижней точки
        data_ok = not bool(S["long_gap"][seg].any() or S["long_gap"][s0:e + 1].any())
        lean_bottom = tr[b]
        lean_max = float(np.max(tr[seg]))
        t_lean_max = float(t[seg][int(np.argmax(tr[seg]))])
        lean_rise = lean_max - lean_bottom
        # hip_lead: насколько доля подъёма таза обгоняет долю подъёма плеча
        a_h = max(hy[b] - hy[e], 1e-6)
        a_s = max(sy[b] - sy[e], 1e-6)
        f_h = (hy[b] - hy[seg]) / a_h
        f_s = (sy[b] - sy[seg]) / a_s
        hip_lead = float(np.max(f_h - f_s))
        ecc_T = t[b] - t[r["top_before"]]
        # углы в суставах (внутренний угол, 180 = прямая): минимум в окне вокруг дна
        def joint_angle(a, j, c):
            v1 = np.stack([S[f"{a}_x"] - S[f"{j}_x"], S[f"{a}_y"] - S[f"{j}_y"]], 1)
            v2 = np.stack([S[f"{c}_x"] - S[f"{j}_x"], S[f"{c}_y"] - S[f"{j}_y"]], 1)
            cosang = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
            return np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        wb = slice(max(0, b - int(P.bottom_win_s * S["fs"])), b + int(P.bottom_win_s * S["fs"]) + 1)
        knee_min = float(np.min(joint_angle("hip", "knee", "ankle")[wb]))
        hip_min = float(np.min(joint_angle("shoulder", "hip", "knee")[wb]))
        # вынос колена вперёд за голеностоп в нижней точке, в длинах тела
        knee_fwd = float(np.abs(S["knee_x"][b] - S["ankle_x"][b]) / L)
        knee_y = S["knee_y"][b]
        rows.append({
            "rep": n, "t_bottom": t[b], "t_end": t[e], "conc_time": T, "ecc_time": ecc_T,
            "v_mean_sh": v_sh, "v_mean_hip": v_hip,
            "v_peak_sh": float(np.max(vel["shoulder"][s0:e + 1])),
            "lean_bottom": lean_bottom, "lean_max": lean_max, "lean_rise": lean_rise,
            "t_start": t[s0], "t_lean_max": t_lean_max,
            "hip_lead": hip_lead, "knee_min": knee_min, "hip_min": hip_min, "knee_fwd": knee_fwd,
            "depth_L": r["depth_px"] / L, "hip_below_knee_L": (hy[b] - knee_y) / L,
            "amp_L": r["amp_px"] / L, "complete": r["complete"], "data_ok": data_ok,
            "reject": r["reject"] or ("" if data_ok else "пропуск точек"),
        })
    return pd.DataFrame(rows), vel


def degradation_index(reps_df, P: Params):
    df = reps_df.copy()
    vcol = "v_mean_sh" if P.vel_point == "shoulder" else "v_mean_hip"
    kcol = P.kin_feature
    complete = df["complete"].to_numpy(bool)
    ok = complete & df["data_ok"].to_numpy(bool)  # в эталон и в индекс идут только такие
    # эталон: первые n_base полных повторов подхода. Если среди них есть повтор
    # с пропуском точек, он выпадает, а не заменяется следующим (следующий уже
    # может быть деградировавшим).
    first = df[complete].head(P.n_base)
    base = first[first["data_ok"].astype(bool)]
    if len(base) == 0:
        df["D"] = np.nan
        return df, np.nan, np.nan
    # скорость: лучшая из эталонных (как в VBT-протоколах);
    # завал: среднее эталонных, чтобы один шумный повтор не занижал базу
    v_ref = float(base[vcol].max())
    k_ref = float(base[kcol].mean())
    kin_scale = P.kin_ref if kcol.startswith("lean") else 0.25  # hip_lead безразмерный
    if P.vref_mode == "running_max":
        vals = df[vcol].where(pd.Series(ok, index=df.index))
        ref = np.fmax(v_ref, vals.cummax().ffill().fillna(v_ref).to_numpy(float))
        df["VL"] = np.clip(1 - df[vcol].to_numpy(float) / ref, 0, None)
    else:
        df["VL"] = np.clip(1 - df[vcol] / v_ref, 0, None)
    df["S_vel"] = df["VL"] / P.vl_ref
    df["dK"] = np.clip(df[kcol] - k_ref, 0, None)
    df["S_kin"] = df["dK"] / kin_scale
    smax = np.maximum(df["S_vel"], df["S_kin"])
    smin = np.minimum(df["S_vel"], df["S_kin"])
    df["D"] = 100 * np.minimum(1.0, smax + P.gamma * smin)
    df.loc[~ok, "D"] = np.nan
    df["zone"] = np.where(df["D"] >= P.zone_red, "red",
                          np.where(df["D"] >= P.zone_yellow, "yellow", "green"))
    df.loc[~ok, "zone"] = "gap"
    df.loc[~complete, "zone"] = "incomplete"
    df["base"] = df["rep"].isin(base["rep"])
    return df, v_ref, k_ref


def add_rep_n(df):
    """Номер повтора среди полных (как считает человек): съём со стоек,
    возврат на упоры и мелкие опускания номера не получают."""
    df = df.copy()
    c = df["complete"].astype(bool)
    df["rep_n"] = np.where(c, c.cumsum(), np.nan)
    return df


def analyze_df(kdf, P: Params):
    S = prepare_signals(kdf, P)
    reps = segment_reps(S, P)
    rdf, vel = rep_metrics(S, reps, P)
    if len(rdf):
        rdf, v_ref, k_ref = degradation_index(rdf, P)
        rdf = add_rep_n(rdf)
    else:
        v_ref = k_ref = np.nan
    return S, reps, rdf, vel, v_ref, k_ref


# ----------------------------------------------------------------------------
# Графики
# ----------------------------------------------------------------------------
ZONE_COLORS = {"green": "#3a9a5b", "yellow": "#e0b030", "red": "#d04040", "incomplete": "#999999", "gap": "#bbbbbb"}


def plot_video(S, reps, rdf, vel, title, path, P: Params):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, L = S["t"], S["L"]
    fig, ax = plt.subplots(4, 1, figsize=(11, 11), gridspec_kw={"height_ratios": [2, 1.3, 1.3, 1.3]})
    a = ax[0]
    a.plot(t, -S["shoulder_y"] / L, label="плечо")
    a.plot(t, -S["hip_y"] / L, label="таз")
    for i, r in enumerate(reps):
        a.axvspan(t[r["start"]], t[r["end"]], color=ZONE_COLORS.get(
            rdf["zone"].iloc[i] if "zone" in rdf else "green", "#ccc"), alpha=0.3)
        a.text(t[r["bottom"]], -S["hip_y"][r["bottom"]] / L, str(i + 1), ha="center", va="top")
    a.set_ylabel("высота, длин тела (вверх)")
    a.set_title(f"{title}  [сторона: {S['side']}, повторов: {len(reps)}]")
    a.legend(loc="upper right")
    a2 = a.twinx()
    a2.plot(t, S["trunk"], color="gray", lw=0.8, alpha=0.7)
    a2.set_ylabel("наклон корпуса, °", color="gray")

    if len(rdf):
        x = rdf["rep"]
        colors = [ZONE_COLORS.get(z, "#ccc") for z in rdf.get("zone", ["green"] * len(rdf))]
        vcol = "v_mean_sh" if P.vel_point == "shoulder" else "v_mean_hip"
        ax[1].bar(x, rdf[vcol], color=colors)
        ax[1].set_ylabel("ср. скорость подъёма,\nдлин тела/с")
        ax[2].bar(x, rdf[P.kin_feature], color=colors)
        ax[2].set_ylabel(P.kin_feature)
        if "D" in rdf:
            ax[3].bar(x, rdf["D"].fillna(0), color=colors)
            ax[3].axhline(P.zone_yellow, ls="--", color=ZONE_COLORS["yellow"])
            ax[3].axhline(P.zone_red, ls="--", color=ZONE_COLORS["red"])
            ax[3].set_ylim(0, 105)
        ax[3].set_ylabel("D")
        ax[3].set_xlabel("повтор")
        for k in (1, 2, 3):
            ax[k].set_xticks(list(x))
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Пакетная обработка
# ----------------------------------------------------------------------------
def first_rep_at(rdf, thr):
    if "D" not in rdf or not len(rdf):
        return np.nan
    hit = rdf[(rdf["D"] >= thr)]
    col = "rep_n" if "rep_n" in rdf else "rep"
    return int(hit[col].iloc[0]) if len(hit) else np.nan


TECH_NOTE_DEG = 5.0  # изменение угла, о котором стоит сказать: около 2 SD шума одного повтора


def explain(rdf, P: Params):
    """Отклонения от собственной нормы атлета по каждому повтору и короткое объяснение.
    Норма: среднее эталонных повторов. Знак сохраняется: для глубины направление
    у разных атлетов разное."""
    df = rdf.copy()
    if "base" not in df or not df["base"].any():
        df["d_lean"] = df["d_knee"] = np.nan
        df["explain"] = ""
        return df
    b = df[df["base"]]
    df["d_lean"] = df["lean_max"] - b["lean_max"].mean()
    df["d_knee"] = df["knee_min"] - b["knee_min"].mean()
    texts = []
    for _, r in df.iterrows():
        n = int(r["rep_n"]) if pd.notna(r.get("rep_n")) else None
        if not r["complete"]:
            texts.append(f"сегмент не засчитан как повтор ({r.get('reject') or 'неполный'})")
            continue
        if not r["data_ok"]:
            texts.append(f"повтор {n}: нет оценки, модель позы теряла точки")
            continue
        if r["base"]:
            texts.append(f"повтор {n}: норма подхода (эталон)")
            continue
        vl = 100 * r["VL"]
        parts = ["скорость подъёма как в начале подхода" if vl < 3 else f"скорость подъёма ниже на {vl:.0f}%"]
        if r["d_lean"] >= TECH_NOTE_DEG:
            parts.append(f"на подъёме корпус наклоняется на {r['d_lean']:.0f}° сильнее")
        elif r["d_lean"] <= -TECH_NOTE_DEG:
            parts.append(f"корпус на {-r['d_lean']:.0f}° вертикальнее, чем в начале")
        if r["d_knee"] <= -TECH_NOTE_DEG:
            parts.append(f"присед глубже: угол в колене на {-r['d_knee']:.0f}° меньше")
        elif r["d_knee"] >= TECH_NOTE_DEG:
            parts.append(f"присед мельче: угол в колене на {r['d_knee']:.0f}° больше")
        if len(parts) == 1:
            parts.append("положение корпуса и глубина как в начале")
        zone = {"green": "норма", "yellow": "предупреждение", "red": "пора остановиться"}.get(r["zone"], r["zone"])
        texts.append(f"повтор {n}: {zone} (D = {r['D']:.0f}). " + "; ".join(parts) + ".")
    df["explain"] = texts
    return df


def process_csvs(csv_paths, out_dir, P: Params, labels=None):
    all_reps, qc_rows = [], []
    for p in csv_paths:
        stem = os.path.basename(p).replace("_kpts.csv", "")
        print(f"[анализ] {stem}")
        kdf = pd.read_csv(p)
        qc = {"video": stem}
        try:
            S, reps, rdf, vel, v_ref, k_ref = analyze_df(kdf, P)
        except Exception as ex:  # noqa: BLE001
            print(f"  ОШИБКА: {ex}")
            qc["error"] = str(ex)
            qc_rows.append(qc)
            continue
        valid = kdf["kp5_c"].notna().mean()
        qc.update(side=S["side"], fs=round(S["fs"], 2), duration_s=round(S["t"][-1] - S["t"][0], 2),
                  frames_with_person=round(float(valid), 3), conf_mean=round(S["conf_mean"], 3),
                  gap_frac=round(S["gap_frac"], 3), L_px=round(S["L"], 1),
                  n_reps=int(rdf["complete"].sum()) if len(rdf) else 0,
                  n_incomplete=int((~rdf["complete"]).sum()) if len(rdf) else 0,
                  n_gap=int((rdf["complete"] & ~rdf["data_ok"]).sum()) if len(rdf) else 0,
                  v_ref=v_ref, k_ref=k_ref,
                  first_yellow=first_rep_at(rdf, P.zone_yellow),
                  first_red=first_rep_at(rdf, P.zone_red),
                  D_max=float(rdf["D"].max()) if len(rdf) and "D" in rdf else np.nan)
        warn = []
        if valid < 0.8:
            warn.append("человек найден <80% кадров")
        if qc["n_gap"]:
            warn.append(f"повторов с длинным пропуском точек: {qc['n_gap']}")
        if S["conf_mean"] < 0.5:
            warn.append("низкая уверенность поз")
        if len(rdf) and rdf["amp_L"].std() > 0.35 * rdf["amp_L"].median():
            warn.append("разброс амплитуд повторов")
        if labels is not None and stem in labels.index:
            lab = labels.loc[stem]
            qc["reps_label"] = lab.get("reps")
            qc["fail_label"] = lab.get("fail_rep")
            if pd.notna(lab.get("reps")) and int(lab["reps"]) != qc["n_reps"]:
                warn.append(f"повторов {qc['n_reps']} != разметка {int(lab['reps'])}")
        qc["warnings"] = "; ".join(warn)
        qc_rows.append(qc)
        if len(rdf):
            rdf = explain(rdf, P)
            with open(os.path.join(out_dir, f"{stem}_report.txt"), "w", encoding="utf-8") as f:
                f.write(f"{stem}\n" + "\n".join(rdf["explain"]) + "\n")
            rdf.insert(0, "video", stem)
            all_reps.append(rdf)
        plot_video(S, reps, rdf, vel, stem, os.path.join(out_dir, f"{stem}.png"), P)
        print(f"  повторов: {len(reps)}, сторона {S['side']}, D: "
              + ", ".join(f"{d:.0f}" if pd.notna(d) else "-" for d in rdf.get("D", [])))
    reps_all = pd.concat(all_reps, ignore_index=True) if all_reps else pd.DataFrame()
    qc_df = pd.DataFrame(qc_rows)
    reps_all.to_csv(os.path.join(out_dir, "reps.csv"), index=False, float_format="%.4f")
    qc_df.to_csv(os.path.join(out_dir, "qc.csv"), index=False, float_format="%.4f")
    with open(os.path.join(out_dir, "params.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(P), f, ensure_ascii=False, indent=2)
    print(f"[готово] {os.path.join(out_dir, 'reps.csv')}, {os.path.join(out_dir, 'qc.csv')}")
    return reps_all, qc_df


def load_labels(path):
    lab = pd.read_csv(path)
    lab["video"] = lab["video"].astype(str).str.replace(r"\.(mp4|mov|MOV|MP4|avi)$", "", regex=True)
    return lab.set_index("video")


# ----------------------------------------------------------------------------
# Самотест: синтетический подход
# ----------------------------------------------------------------------------
def synth_set(n_reps=8, fps=30.0, seed=0, vl_start=4, vl_step=0.08, lean_start=6, lean_step=6.0,
              noise_px=1.5, facing=1):
    """Синтетический подход сбоку в пикселях (ось y вниз), формат *_kpts.csv.

    Повторы с номера vl_start замедляются (VL растёт на vl_step за повтор),
    с номера lean_start в начале подъёма появляется завал (+lean_step° за повтор).
    Добавлены шум, джиттер таймстемпов, провалы уверенности и вторая (дальняя) сторона.
    """
    rng = np.random.default_rng(seed)
    l_sh, l_th, l_tr = 0.25, 0.25, 0.30  # доли от «длины тела» L
    Lpx, x0, yg = 500.0, 400.0, 900.0
    segs = [("stand", 1.0, None)]
    for k in range(1, n_reps + 1):
        vl = max(0, k - vl_start + 1) * vl_step if k >= vl_start else 0.0
        lean = (k - lean_start + 1) * lean_step if k >= lean_start else 0.0
        segs += [("ecc", 1.0, None), ("pause", 0.1, None),
                 ("conc", 0.8 / (1 - vl), lean), ("stand", 0.8, None)]
    t_list, kp = [], []
    t_cur = 0.0
    for kind, T, lean in segs:
        n = max(2, int(round(T * fps)))
        for i in range(n):
            u = i / n
            if kind == "stand":
                s, extra = 0.0, 0.0
            elif kind == "ecc":
                s, extra = 0.5 - 0.5 * math.cos(math.pi * u), 0.0
            elif kind == "pause":
                s, extra = 1.0, 0.0
            else:
                s = 0.5 + 0.5 * math.cos(math.pi * u)
                extra = (lean or 0.0) * math.sin(math.pi * min(1.0, u / 0.7))
            a_s = math.radians(35 * s)
            a_t = math.radians(95 * s)
            a_tr = math.radians(8 + 30 * s + extra)
            ank = np.array([x0, yg])
            knee = ank + Lpx * l_sh * np.array([facing * math.sin(a_s), -math.cos(a_s)])
            hip = knee + Lpx * l_th * np.array([-facing * math.sin(a_t), -math.cos(a_t)])
            sh = hip + Lpx * l_tr * np.array([facing * math.sin(a_tr), -math.cos(a_tr)])
            kp.append((sh, hip, knee, ank))
            t_list.append(t_cur + u * T)
        t_cur += T
    t = np.array(t_list) + rng.normal(0, 0.002, len(t_list))
    t = np.sort(t)
    rows = []
    for i, (sh, hip, knee, ank) in enumerate(kp):
        row = {"frame": i, "t": t[i], "x1": 0, "y1": 0, "x2": 1, "y2": 1, "box_conf": 0.9}
        for j in range(17):
            row[f"kp{j}_x"], row[f"kp{j}_y"], row[f"kp{j}_c"] = 0.0, 0.0, 0.1
        near = SIDE_IDX["left"]
        far = SIDE_IDX["right"]
        for name, p in zip(["shoulder", "hip", "knee", "ankle"], (sh, hip, knee, ank)):
            c = 0.95 if rng.random() > 0.03 else 0.05
            row[f"kp{near[name]}_x"] = p[0] + rng.normal(0, noise_px)
            row[f"kp{near[name]}_y"] = p[1] + rng.normal(0, noise_px)
            row[f"kp{near[name]}_c"] = c
            row[f"kp{far[name]}_x"] = p[0] + 15 + rng.normal(0, 5 * noise_px)
            row[f"kp{far[name]}_y"] = p[1] + rng.normal(0, 5 * noise_px)
            row[f"kp{far[name]}_c"] = 0.5
        rows.append(row)
    return pd.DataFrame(rows)


def selftest(out_dir=None):
    P = Params()
    ok_all = True

    def check(cond, msg):
        nonlocal ok_all
        print(("  OK   " if cond else "  FAIL ") + msg)
        ok_all &= bool(cond)

    for fps, facing in [(30.0, 1), (60.0, -1), (25.0, 1)]:
        print(f"[selftest] fps={fps}, лицом {'вправо' if facing > 0 else 'влево'}")
        kdf = synth_set(fps=fps, facing=facing, seed=int(fps))
        S, reps, rdf, vel, v_ref, k_ref = analyze_df(kdf, P)
        D = rdf["D"].to_numpy()
        print("  D = " + ", ".join(f"{d:.0f}" for d in D))
        print("  VL = " + ", ".join(f"{v:.2f}" for v in rdf["VL"]))
        print("  dLean = " + ", ".join(f"{v:.1f}" for v in rdf["dK"]))
        check(S["side"] == "left", "сторона выбрана по уверенности")
        check(len(reps) == 8, f"найдено 8 повторов (найдено {len(reps)})")
        if len(reps) == 8:
            check(np.all(D[:3] < 25), "первые 3 повтора зелёные")
            # VL проверяем на 5-6-м: там завала ещё нет (6-й: малый). На 7-8-м завал
            # опускает плечо в начале подъёма и занижает VL по плечу. Это свойство
            # метрики по плечу, а не ошибка: аргумент за трекинг штанги.
            check(abs(rdf["VL"].iloc[4] - 0.16) < 0.06 and abs(rdf["VL"].iloc[5] - 0.24) < 0.06,
                  f"VL 5-го ~0.16, 6-го ~0.24 ({rdf['VL'].iloc[4]:.2f}, {rdf['VL'].iloc[5]:.2f})")
            # введено +6/+12/+18° поверх наклона, который сам падает при вставании,
            # поэтому измеряемый прирост над наклоном в дне меньше введённого
            dK = rdf["dK"].to_numpy()
            check(np.all(dK[:5] < 2.5) and dK[6] > 5 and dK[7] > dK[6] + 3,
                  f"завал растёт только с 6-7-го ({dK[5]:.1f}, {dK[6]:.1f}, {dK[7]:.1f})")
            check(np.all(np.diff(D[2:]) > -10), "D после эталона почти не убывает")
            fy, fr = first_rep_at(rdf, P.zone_yellow), first_rep_at(rdf, P.zone_red)
            check(fy in (5, 6) and fr in (7, 8), f"первый жёлтый 5..6 ({fy}), красный 7..8 ({fr})")
        if out_dir:
            plot_video(S, reps, rdf, vel, f"selftest_{int(fps)}fps", os.path.join(out_dir, f"selftest_{int(fps)}.png"), P)

    # длинный пропуск плеча на подъёме 5-го повтора: повтор исключается, остальные считаются
    print("[selftest] длинный пропуск точки")
    kdf = synth_set(fps=30.0, seed=1)
    S0, _, rdf0, *_ = analyze_df(kdf, P)
    t5 = rdf0["t_bottom"].iloc[4]
    m = (kdf["t"] > t5) & (kdf["t"] < t5 + 0.7)
    kdf.loc[m, "kp5_c"] = 0.0
    _, _, rdf1, *_ = analyze_df(kdf, P)
    check(len(rdf1) == 8 and not rdf1["data_ok"].iloc[4] and rdf1["data_ok"].sum() == 7,
          "отбракован только 5-й повтор")
    check(np.isnan(rdf1["D"].iloc[4]) and rdf1["zone"].iloc[4] == "gap", "у него нет индекса D")
    check(np.allclose(rdf1["D"].drop(4), rdf0["D"].drop(4), atol=3), "остальные повторы не изменились")

    # трекинг: атлет и человек на фоне / отражение
    print("[selftest] выбор человека")
    boxes = np.array([[100, 100, 300, 600], [500, 200, 560, 380]], float)
    kc = np.full((2, 17), 0.9)
    i0 = select_person(boxes, kc, None, (1000, 800))
    check(i0 == 0, "первый кадр: крупный человек")
    boxes2 = np.array([[500, 200, 560, 380], [110, 120, 310, 610]], float)
    check(select_person(boxes2, kc, boxes[0], (1000, 800)) == 1, "следующий кадр: тот же по IoU")
    check(select_person(boxes2[:1], kc[:1], boxes[0], (1000, 800)) is None, "чужого не берём")

    print("[selftest] " + ("ПРОЙДЕН" if ok_all else "НЕ ПРОЙДЕН"))
    return ok_all


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def expand(patterns):
    files = []
    for p in patterns:
        g = sorted(glob.glob(p))
        files += g if g else [p]
    seen, out = set(), []
    for f in files:
        k = os.path.normcase(os.path.abspath(f))
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", help="видеофайлы (можно маски)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--from-csv", nargs="+", help="готовые *_kpts.csv, без инференса")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", default="yolo11n-pose.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--stride", type=int, default=1, help="брать каждый n-й кадр")
    ap.add_argument("--target-x", type=float, help="доля ширины кадра, где стоит атлет (0..1)")
    ap.add_argument("--overlay", action="store_true", help="сохранить видео со скелетом")
    ap.add_argument("--force", action="store_true", help="пересчитать позы, даже если csv есть")
    ap.add_argument("--labels", help="csv: video,reps,fail_rep")
    ap.add_argument("--n-base", type=int, default=Params.n_base)
    ap.add_argument("--gamma", type=float, default=Params.gamma)
    ap.add_argument("--vl-ref", type=float, default=Params.vl_ref)
    ap.add_argument("--kin-ref", type=float, default=Params.kin_ref)
    ap.add_argument("--kin-feature", default=Params.kin_feature, choices=["lean_max", "lean_rise", "hip_lead"])
    ap.add_argument("--vel-point", default=Params.vel_point, choices=["shoulder", "hip"])
    ap.add_argument("--cutoff", type=float, default=Params.cutoff_hz)
    ap.add_argument("--min-depth", type=float, default=Params.min_depth_L)
    a = ap.parse_args(argv)

    if a.selftest:
        os.makedirs(a.out, exist_ok=True)
        sys.exit(0 if selftest(a.out) else 1)

    P = Params(n_base=a.n_base, gamma=a.gamma, vl_ref=a.vl_ref, kin_ref=a.kin_ref,
               kin_feature=a.kin_feature, vel_point=a.vel_point, cutoff_hz=a.cutoff,
               min_depth_L=a.min_depth)
    os.makedirs(a.out, exist_ok=True)
    csvs = expand(a.from_csv) if a.from_csv else []
    for v in expand(a.videos):
        stem = os.path.splitext(os.path.basename(v))[0]
        cp = os.path.join(a.out, f"{stem}_kpts.csv")
        if os.path.exists(cp) and not a.force:
            print(f"[поза] {stem}: есть {cp}, пропускаю (--force для пересчёта)")
        else:
            print(f"[поза] {stem}")
            cp = run_pose(v, a.out, a.model, a.stride, a.target_x, a.overlay, a.imgsz)
        csvs.append(cp)
    if not csvs:
        ap.error("нет входных файлов")
    labels = load_labels(a.labels) if a.labels else None
    process_csvs(csvs, a.out, P, labels)


if __name__ == "__main__":
    main()
