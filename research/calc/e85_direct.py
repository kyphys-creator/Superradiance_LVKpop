"""E85: 同じ節を元の解き方(wm_origlong)・QSS なし(wm_noqss)・tight(wmprod8)・もとの表で解いた履歴の総当たりの差(max|dchi|)と時間。
実行(research/calc から): ~/miniforge3/bin/python3 e85_direct.py"""
import itertools, os
import numpy as np
import e83_scaling as S, e84_compare as C, reftab8 as R, wmtab
z0=np.load(C.TAB); z={k:z0[k] for k in ("LT_p1","RZ_p1","status_p1","tau_valid_p1")}
t=C.load("wmprod8"); keys=set()
for d in ("wm_origlong","wm_noqss"):
    for n in os.listdir("out/work/"+d):
        if os.path.isfile("out/work/%s/%s/done.txt"%(d,n)):
            a=n.split("_"); keys.add((int(a[0][1:]),)+tuple(int(x[1:]) for x in a[1:]))
def one(d,k):
    r=wmtab.read_run("out/work/%s/%s"%(d,wmtab.node_tag(k)))
    return r if r is not None and r["success"] else None
def on(r,k):
    a,sig,f,M,cs,chi0=R.node_params(*k); lq=np.log10(r["t"]*a/(wmtab.GNEW*M)); return np.interp(S.LQ,lq,r["chi"]),(S.LQ>=lq[0])&(S.LQ<=lq[-1])
rat=[]
for k in sorted(keys):
    H={}
    for n,d in (("orig+","wm_origlong"),("noqss","wm_noqss"),("truth","wm_truth")):
        r=one(d,k)
        if r: H[n]=on(r,k)
    if k in t and t[k]["status"]==0: H["tight"]=(C.hist(t[k],k),S.LQ>-99)
    if z["status_p1"][k[1:]]==0: H["table"]=(C.hist(C.tabrec(z,k),k),S.LQ>-99)
    f="out/work/wm_noqss/%s/done.txt"%wmtab.node_tag(k)
    tn=float(open(f).read().split()[1]) if os.path.isfile(f) else np.nan
    tt=t[k]["secs"] if k in t else np.nan
    if "noqss" in H and np.isfinite(tt): rat.append((k,tn,tt))
    print(k,"noqss %.0fs tight %.0fs |"%(tn,tt),"  ".join("%s-%s %.4f"%(a,b,np.abs(H[a][0]-H[b][0])[H[a][1]&H[b][1]].max()) for a,b in itertools.combinations(H,2)))
x=np.array([a[1]/a[2] for a in rat]); print("time noqss(Mac)/tight(Hoffman2): n %d median %.2f max %.2f sum ratio %.2f"%(len(x),np.median(x),x.max(),sum(a[1] for a in rat)/sum(a[2] for a in rat)))
print("solved / capped / core-h by alpha idx")
for ia in range(25,47):
    a=[r for q,r in t.items() if q[1]==ia]
    if a: print(ia,sum(r["status"]==0 for r in a),sum(r["status"]!=0 for r in a),"%.0f"%(sum(r["secs"] for r in a if r["status"]==0)/3600))
