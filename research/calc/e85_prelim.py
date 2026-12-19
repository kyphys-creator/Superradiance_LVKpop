"""E85 の下調べ: 解き直し(ジョブ 5135330、out/work/wmprod8)の途中結果を、もとの表・縮尺則・計算記録と比べる。
表は変えない。実行(research/calc から): ~/miniforge3/bin/python3 e85_prelim.py
"""
import sys, collections
import numpy as np
import e84_compare as C, e83_scaling as S, reftab8 as R
z0=np.load(C.TAB)
z={k:z0[k] for k in ('LT_p1','RZ_p1','status_p1','tau_valid_p1')}
t=C.load('wmprod8'); ok={k for k,r in t.items() if r['status']==0}; wall={k for k in t if k not in ok}
print('solved',len(ok),'wall',len(wall), collections.Counter(t[k]['reason'] for k in wall))
def st(n,d):
    d=np.array(d); print('%-34s n %5d med %.5f q99 %.4f max %.4f >.005 %d (%.1f%%) >.01 %d >.02 %d'%(n,len(d),np.median(d),np.quantile(d,.99),d.max(),(d>.005).sum(),100*(d>.005).mean(),(d>.01).sum(),(d>.02).sum()))
D={k:C.dmax(t[k],C.tabrec(z,k),k) for k in ok}
st('re-solved vs table',list(D.values()))
for k in sorted(D,key=D.get)[-8:]: print('  ',k,round(D[k],4))
# scaling pairs; donor either re-solved or unmodified table node
mod=S.modified()
def rec(k): return t[k] if k in ok else C.tabrec(z,k)
def kind(k):
    if k in ok: return 'tight'
    if k in wall: return 'oldcap'
    if k in mod: return 'oldmod'
    return 'unmod' if z['status_p1'][k[1],k[2],k[3],k[4]]==0 else None
def pred(kd,n,s=0.):
    p,ia,j,k,il=kd; _,sig,_,_,cs,_=R.node_params(*kd); r=rec(kd)
    return S.chi_of(S.b_of(r['LT'],r['RZ'],S.LQ-.5*n+s),p,sig,cs)
def err(k,n):
    kd=k[:3]+(k[3]+n,k[4]); c=C.hist(rec(k),k)
    sh=np.array([pred(kd,n,s) for s in np.linspace(-S.TOL,S.TOL,9)])
    return float(np.abs(sh-c).min(0).max())
G=collections.defaultdict(list); big=[]
for k in sorted(ok|wall):
    for n in (1,2,3,4):
        if k[3]+n>21: continue
        kd=k[:3]+(k[3]+n,k[4]); a,b=kind(k),kind(kd)
        if b is None: continue
        e=err(k,n); G[(n,a,b)].append(e)
        if a==b=='tight' and e>.005: big.append((round(e,4),k,n))
for g in sorted(G): st(str(g),G[g])
print('tight-tight >0.005:',len(big)); print(sorted(big)[-15:])
def errr(ra,ka,rb,kb,n):
    p,ia,j,_,il=ka; _,sig,_,_,cs,_=R.node_params(*ka)
    c=S.chi_of(S.b_of(ra['LT'],ra['RZ'],S.LQ),1,sig,cs)
    sh=np.array([S.chi_of(S.b_of(rb['LT'],rb['RZ'],S.LQ-.5*n+s),1,sig,cs) for s in np.linspace(-S.TOL,S.TOL,9)])
    return float(np.abs(sh-c).min(0).max())
# node-by-node: best agreement with any neighbour within +-2 (excluding capped), old and new
res=[]
for k in sorted(ok):
    eo=[];en=[]
    for n in (-2,-1,1,2):
        kd=k[:3]+(k[3]+n,k[4])
        if not 13<=kd[3]<=21 or kind(kd) not in('tight','unmod'): continue
        lo,hi,m=(k,kd,n) if n>0 else (kd,k,-n)
        en.append(errr(rec(lo),lo,rec(hi),hi,m))
        eo.append(errr(C.tabrec(z,lo),lo,C.tabrec(z,hi),hi,m))
    if len(en)>=2: res.append((k,np.median(eo),np.median(en),D[k],min(en)))
print('=========== logs')
import re,os
R4={r[0]:r for r in res}
L={}
for k in ok:
    fn='out/work/wmprod8/logs/p1_a%d_s%d_f%d_m%d.log'%k[1:]
    if not os.path.exists(fn): continue
    s=open(fn,errors='replace').read()
    M0=float(re.search(r'MassBH\s+=\s+([\d.e+-]+)',s).group(1)); c0=float(re.search(r'SpinBH\s+=\s+([\d.e+-]+)',s).group(1))
    m=re.search(r'Final:\s+t=\S+\s+spin=(\S+)\s+massB=(\S+)',s)
    if not m: continue
    # largest leap in time between consecutive events following an 'avg jump'
    ev=[(x.start(),x.group(1),float(x.group(2))) for x in re.finditer(r'^(avg: not stalled after the jump,|avg: no jump at|qss: no balance point at|qss start \d+:) t = ([\d.e+-]+)',s,re.M)]
    leap=0
    for x in re.finditer(r'^avg jump \d+: t (\S+) -> (\S+) ',s,re.M):
        t1=float(x.group(2)); nx=[e[2] for e in ev if e[0]>x.start()][:1]
        if nx: leap=max(leap,nx[0]/t1)
    L[k]=(float(m.group(2))/M0-1,float(m.group(1))-c0,leap,len(re.findall(r'^avg jump',s,re.M)))
print('logs parsed',len(L))
a=np.array([L[k][0] for k in L]); b=np.array([L[k][1] for k in L]); lp=np.array([L[k][2] for k in L])
for th in (0,1e-6,1e-4,1e-3,1e-2): print('final mass above start by >%g: %d ; spin above start by >%g: %d'%(th,(a>th).sum(),th,(b>th).sum()))
up=[k for k in L if L[k][0]>1e-6 or L[k][1]>1e-6]
for k in sorted(up,key=lambda k:-L[k][0])[:20]: print('  ',k,'dM/M %.4f dchi %.4f leap x%.0f'%L[k][:3],'judged new %.4f'%R4[k][2] if k in R4 else '', 'vs table %.4f'%D[k])
bad=[k for k in R4 if R4[k][2]>.005]; good=[k for k in R4 if R4[k][2]<=.005]
for nm,S_ in (('agree',good),('disagree',bad)):
    q=np.array([L[k][2] for k in S_ if k in L]); print(nm,len(q),'leap quantiles .5/.9/.99/1',np.round(np.quantile(q,[.5,.9,.99,1]),1),'leap>10:',(q>10).sum(),'leap>100:',(q>100).sum())
