from dataclasses import dataclass
import numpy as np
from scipy.signal import find_peaks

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
    vel_point: str = "shoulder"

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
