"""Repeated squat count benchmark from common smoothed trajectories."""
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
from segmentation import Params, segment_reps

ROOT = Path(__file__).resolve().parent


def angle(a, b, c):
    u, v = a - b, c - b
    return np.degrees(np.arctan2(abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]), (u*v).sum(axis=1)))


def count_cycles(up, down, on_return=True):
    """Stand, descend, return. Retain last matched state between thresholds."""
    state = None
    count = 0
    for upright, low in zip(up, down):
        if upright:
            if state == 'low' and on_return:
                count += 1
            state = 'up'
        elif low and state == 'up':
            state = 'low'
            if not on_return:
                count += 1
    return count


def evaluate(s):
    def xy(name):
        return np.column_stack([s[name+'_x'], s[name+'_y']])
    shoulder, hip, knee, ankle = map(xy, ('shoulder','hip','knee','ankle'))
    k = angle(hip, knee, ankle)
    h = angle(shoulder, hip, knee)
    p = Params()
    def complete(params):
        return sum(int(rep['complete']) for rep in segment_reps(s, params))
    counts = {
        'knee_145_90': count_cycles(k > 145, k < 90, False),
        'knee_return': count_cycles(k > 145, k < 90),
        'mdl_example': count_cycles((k > 160) & (h > 160), (k < 100) & (h < 150)),
        'mdl_text': count_cycles((k > 150) & (h > 150), (k < 100) & (h < 100)),
        'peaks': len(segment_reps(s,p)),
        'without_depth': complete(replace(p,min_depth_rel=0)),
        'without_rise': complete(replace(p,min_rise_frac=0)),
        'proposed': complete(p),
    }
    for low in range(70, 141, 5):
        counts[f'knee_{low}'] = count_cycles(k > 145, k < low)
    return counts


def main():
    labels = pd.read_csv(ROOT/'manifest.csv').set_index('id')
    assert list(labels.index) == list(range(1, 32)) and labels.manual_reps.sum() == 239
    with np.load(ROOT/'signals.npz', allow_pickle=False) as data:
        rows = {}
        for i in labels.index:
            s = {name.split('_',1)[1]:data[name] for name in data.files if name.startswith(f'{i}_')}
            rows[i] = evaluate(s)
    results = pd.DataFrame.from_dict(rows, orient='index')
    manual = labels.manual_reps
    assert results.proposed.eq(labels.detected).all()
    grid = [f'knee_{low}' for low in range(70,141,5)]
    losses = results.loc[1:9,grid].sub(manual.loc[1:9],axis=0).abs().sum()
    best = losses.idxmin()
    print('Knee threshold selected on 1-9 (minimum error, lower threshold first):',best)
    results['knee_tuned'] = results[best]
    results.insert(0, 'manual', manual)
    results.to_csv(ROOT/'counts.csv', index_label='id')
    summaries = []
    for group, values in [('all',results), ('10-31',results.loc[10:]), ('1-9',results.loc[:9]), ('16-31',results.loc[16:])]:
        diff = values.drop(columns='manual').sub(values.manual,axis=0)
        summary = pd.DataFrame({'sample':group,'n':len(values),'exact':diff.eq(0).sum(),
                                'within_one':diff.abs().le(1).sum(),'absolute_sum':diff.abs().sum(),
                                'mae':diff.abs().mean(),'bias':diff.mean()})
        summaries.append(summary)
        print(summary.iloc[[0,1,2,3,4,5,6,7,-1]].round(3))
    pd.concat(summaries).to_csv(ROOT/'metrics.csv',index_label='method')
    print(results.loc[results.proposed!=results.manual,['manual','mdl_example','peaks','proposed','knee_tuned']])


if __name__ == '__main__':
    main()
