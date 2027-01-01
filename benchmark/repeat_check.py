import csv,itertools,statistics as st
from pathlib import Path
rows=[(int(r['id']),float(r['VL_shoulder_pct']),float(r['VL_bar_pct'])) for r in csv.DictReader(open(Path(__file__).with_name('velocity.csv'),encoding='utf-8-sig')) if r['main_analysis']=='1']
groups=[(2,4),(8,9),(10,15),(13,14)]
allids=set(itertools.chain(*groups))
def stats(a):
 x,y=zip(*[(u,v) for i,u,v in a]);return len(x),st.correlation(x,y),st.mean(abs(u-v) for u,v in zip(x,y))
assert len(rows)==113 and len(set(i for i,_,_ in rows))==23
print('All repetitions (n, r, MAE):',stats(rows))
t=[stats([r for r in rows if r[0] not in allids-set(k)]) for k in itertools.product(*groups)]
print('Ranges over 16 subsets (n, r, MAE):',[(min(x),max(x)) for x in zip(*t)])
