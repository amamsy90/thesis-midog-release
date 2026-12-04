"""Independent check of Dr. Gilani's C06 (score ties at the matched-sensitivity point).
Own matcher (30 px, one-to-one, highest score first), validated against the reported TP/FP,
then the matched point with the old rule (crossing index) vs the tie-safe rule (whole tied group)."""
import json, pickle, numpy as np, os, collections
R='results_step2'
gt=json.load(open('docs/week9/official_eval/gc_neuroendocrine_tumor/ground_truth/ground_truth.json'))
sp=json.load(open('data/splits/target_neuroendocrine_case_split.json'))
test=[c for c in sp['bins'] for c in []] if False else None
ev=json.load(open(f'{R}/eval/step2_eval_r30.json')); rows=ev['rows']
# test case list from per-case csv
import csv
test=sorted({r['case'] for r in csv.DictReader(open(f'{R}/eval/step2_per_case_r30.csv')) if r['set']=='test'})
PX=4000.0   # ground_truth.json is in mm at the 0.25 um/px convention
def gts(c): return np.array([[a[0]*PX,a[1]*PX] for a in gt[c]['annotations'] if a[2]==0]).reshape(-1,2)
def match(pts,sc,g,r=30.0):
    o=np.argsort(-sc,kind='stable'); used=np.zeros(len(g),bool); tp=np.zeros(len(sc),int)
    for i in o:
        if len(g)==0: break
        d=np.hypot(*(g-pts[i]).T); d[used]=np.inf; j=int(np.argmin(d))
        if d[j]<=r: used[j]=True; tp[i]=1
    return tp
def old(s,t,T):
    c=np.cumsum(t); h=np.nonzero(c>=T)[0]
    if not len(h): return None
    i=h[0]; return int(i+1-c[i]), float(s[i])
def new(s,t,T):
    c=np.cumsum(t); h=np.nonzero(c>=T)[0]
    if not len(h): return None
    thr=float(s[h[0]]); keep=int((s>=thr).sum()); return int(keep-c[keep-1]), thr
dirs={'B2':'b2','B3':'b3','M':'correction'}; pref={'B2':'b2','B3':'b3','M':'m'}
REF=pickle.load(open('outputs/b2/neuroendocrine_tumor/m0_reference_seed0/dets.pkl','rb'))
T=195; nT=len(test)
S0=[];T0=[]
for c in test:
    pts,sc,_=REF[c]; sc=np.asarray(sc,float); S0.append(sc); T0.append(match(np.asarray(pts,float),sc,gts(c)))
s0=np.concatenate(S0); t0=np.concatenate(T0); o=np.argsort(-s0,kind='stable'); s0,t0=s0[o],t0[o]
k0=s0>=ev['reference']['source_threshold']
print('B0 check: TP',int(t0[k0].sum()),'FP',int(k0.sum()-t0[k0].sum()),'(paper 195 / 135); matched old',old(s0,t0,195),'new',new(s0,t0,195)); out=collections.defaultdict(list); diffs=[]; valid=0; checked=0
for m in ('B2','B3','M'):
  for mode in ('fair','control'):
    for K in (2,5,10):
      for dr in range(5):
        p=f'{R}/{dirs[m]}/neuroendocrine_tumor/{pref[m]}_{mode}_K{K}_d{dr}_seed0/dets.pkl'
        if m=='M':
            p=p.replace('dets.pkl','scores.pkl')
            if not os.path.exists(p): continue
            Ms=pickle.load(open(p,'rb')); D={c:(REF[c][0],Ms[c],None) for c in test}
        else:
            if not os.path.exists(p): continue
            D=pickle.load(open(p,'rb'))
        S=[];TT=[]
        for c in test:
            pts,sc,_=D[c]; sc=np.asarray(sc,float); t=match(np.asarray(pts,float),sc,gts(c)); S.append(sc); TT.append(t)
        s=np.concatenate(S); t=np.concatenate(TT); o=np.argsort(-s,kind='stable'); s,t=s[o],t[o]
        for v in ('a','b'):
            row=[r for r in rows if r['method']==f'{m}_{mode}' and r['variant']==v and r['K']==K and r['draw']==dr][0]
            keep=s>=row['threshold']; checked+=1
            if int(t[keep].sum())==row['test_tp'] and int(keep.sum()-t[keep].sum())==row['test_fp']: valid+=1
        a=old(s,t,T); b=new(s,t,T)
        out[(m,mode,K,'old')].append(None if a is None else a[0]/nT); out[(m,mode,K,'new')].append(None if b is None else b[0]/nT)
        if a!=b: diffs.append((m,mode,K,dr,a,b))
print(f'matcher reproduces reported TP/FP in {valid}/{checked} run-thresholds')
print('runs where the tie rule changes the matched point:',len(diffs))
for x in diffs: print('  ',x)
S={(s['method'],s['variant'],s['K']):s for s in ev['summary']}
print('mean matched FP/case (fair runs): old vs new vs paper')
for m in ('B2','B3','M'):
  for K in (2,5,10):
    o=[x for x in out[(m,'fair',K,'old')] if x is not None]; n=[x for x in out[(m,'fair',K,'new')] if x is not None]
    print(f'  {m} K={K}: old {np.mean(o):.2f}  new {np.mean(n):.2f}  paper {S[(m+"_fair","b",K)]["matched_fp_per_case_mean"]:.2f}  unreachable {sum(x is None for x in out[(m,"fair",K,"new")])}')
