"""Mission-level objective (3), E[T + w x total channel uses] (rescue: survivors not saved),
for all schemes (also compares whole trade-off curves).  Added after the
final comparison.  Each scheme uses its best swept point for every weight w, on the evaluation
seeds; the bootstrap repeats that choice.  Four weights per task were fixed before the first run.

    python -m gosc_ext.analyze_objective   -> figures/numbers_obj.tex
"""
import json
import os

import numpy as np

from experiments.plot_revision import load as jl, table
from gosc_ext.run import HEADLINE, OUT
from gosc_ext.run_decouple import load
rows=load()+[json.loads(x) for x in open(OUT+"/delay_sweep.jsonl")]+[json.loads(x) for x in open(OUT+"/v_learned_sweep.jsonl")]+[json.loads(x) for x in open(OUT+"/v_sweep.jsonl")]
FZ=json.load(open(OUT+"/v_frozen.json"))
per=[table(jl(n)) for n in ("rate_aware","filtered_periodic","suppress_periodic","rescue")]
rng=np.random.default_rng(5); W=np.vstack([np.full(100,.01),rng.multinomial(100,np.full(100,.01),size=1000)/100])
S=("gosc_goodrate","gosc","gosc_convrate","periodic_uep","aoi_uep","whittle","aoii","periodic","learned")
PUB=("whittle","aoii","periodic")          # competitors may use either message set in the rescue task
tot={s:[0,0,0] for s in S[1:]}
for st in HEADLINE:
    res=st.startswith("rescue"); D={}
    for r in rows:
        n=r["scheme"]                          # swept scheme -> column of the comparison
        if res: n=n[:-2] if n.endswith("_v") else n if n in PUB else n[:-3] if n[:-3] in PUB else "periodic" if r.get("family")=="periodic" and n.endswith("_nc") else None
        if r["scheme"]==FZ[st+"/learned"][0]: n="learned"
        if r["setting"]==st and n in S:
            y=8*(1-r["saved_fraction"]) if res else r["completion_time"]
            D.setdefault(n,{}).setdefault(r["scheme"]+r["point"],{})[r["seed"]]=(y,r["symbols"])
    A={s:np.array([[v[i] for i in range(100)] for v in P.values() if len(v)==100],float) for s,P in D.items()}
    key=st.replace("search-",""); L=[]
    for t in per:
        for (sch,p),v in t.items():
            if (t is not per[3] and p.startswith(key+"/") and sch in("sem_ra","sem_raf","sem_ras")) or (res and t is per[3] and sch=="sem_ra" and p.startswith(st[7:]+"/")):
                q=sorted(v,key=lambda r:r["seed"])
                if len(q)==100: L.append([(8*(1-r["saved_fraction"]) if res else r["completion_time"],r["symbols"]) for r in q])
    A["periodic"]=np.vstack([np.array(L,float)]+([A["periodic"]] if "periodic" in A else []))
    ws=(3e-5,1e-4,3e-4,1e-3) if res else (3e-4,1e-3,3e-3,1e-2)
    print(st,"(survivors lost" if res else "(slots","per channel use:",ws,")")
    f={s:{w:((a[:,:,0]+w*a[:,:,1])@W.T).min(0) for w in ws} for s,a in A.items()}
    print("   GOSC objective",[round(float(f["gosc_goodrate"][w][0]),2) for w in ws])
    for s in S[1:]:
        o=[]
        for w in ws:
            d=f[s][w]-f["gosc_goodrate"][w]; lo,hi=np.percentile(d[1:],[2.5,97.5]); k=0 if lo>0 else 2 if hi<0 else 1; tot[s][k]+=1
            o.append(f"{100*d[0]/f['gosc_goodrate'][w][0]:+.0f}%{'*' if k!=1 else ''}")
        print(f"   {s:14s}",o)
print("GOSC better / undecided / worse over 24 (setting, weight) cells, 95% bootstrap, uncorrected:",tot)
M = {"ObCells": 24}
for s, n in (("periodic", "Per"), ("whittle", "Whi"), ("aoii", "Aoi"), ("periodic_uep", "Ptr"), ("aoi_uep", "Atr"),
             ("gosc_convrate", "Conv"), ("gosc", "Joint")):
    M["Ob" + n] = tot[s][0]
M["ObLearnW"], M["ObLearnL"] = tot["learned"][0], tot["learned"][2]
M["ObJointL"] = tot["gosc"][2]
assert sum(t[2] for k, t in tot.items() if k != "gosc") == 0       # "never significantly higher" (every scheme but the joint rule)
with open(os.path.join(OUT, "..", "figures", "numbers_obj.tex"), "w") as fh:
    fh.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items())
