"""E82(続き): 見本の 51 節で、元の解き方(本番の解き直し、上限 7,200 秒)がすでに届いていた範囲のうち、新しい解き方の最初の切り替え
(平均の跳びか、つり合いの区間の始まり)より後の部分だけで、準位を越える時刻 LT(log10 tau)と包絡からの落ち込み RZ を比べる
(2026-12-09、ユーザー「すでに元の解き方のものを計算したやろ?」)。切り替えの時刻は節の記録(logs)から読む。
実行: research/calc から `python3 e82_overlap.py`。画面に出すだけ(json にはまだ入れていない)。公開コードの値は写さない。
"""
import sys,re,os,numpy as np
sys.path.insert(0,'.')
import e82_qss_wall as E, reftab8 as R
a=E.load('out/work/wm_qss_wall');b=E.load('out/work/wmprod3')
print('TAU_MAX',R.TAU_MAX,'grid',R.TAU_GRID[0],R.TAU_GRID[-1],len(R.TAU_GRID),'G_LT',R.G_LT[0],R.G_LT[-1])
tag={-1:'m1',0:'p0',1:'p1',-2:'m2'}
rows=[]
for k in sorted(a):
    lg=f'out/work/wm_qss_wall/logs/{tag[k[0]]}_a{k[1]}_s{k[2]}_f{k[3]}_m{k[4]}.log'
    txt=open(lg,errors='replace').read()
    m=re.search(r't_end = ([\d.e+-]+) of ([\d.e+-]+)',txt); Y=float(m.group(2))
    ts=[float(x) for x in re.findall(r'avg jump \d+: t ([\d.e+-]+)',txt)]+[float(x) for x in re.findall(r'qss start \d+: t = ([\d.e+-]+)',txt)]
    t1=min(ts) if ts else None
    tsw=None if t1 is None else t1/Y*R.TAU_GRID[-1]
    x,y=np.asarray(a[k]['LT'],float),np.asarray(b[k]['LT'],float)
    c=np.isfinite(x)&np.isfinite(y)
    d=np.abs(x-y)[c]
    after=c&(y>np.log10(tsw)) if tsw else np.zeros_like(c)
    rx,ry=np.asarray(a[k]['RZ'],float),np.asarray(b[k]['RZ'],float)
    cr=np.isfinite(rx)&np.isfinite(ry)
    ar=cr&(R.G_LT>np.log10(tsw)) if tsw else np.zeros_like(cr)
    rows.append((k,b[k]['tau'],tsw,int(c.sum()),d.max() if c.any() else np.nan,int(after.sum()),np.abs(x-y)[after].max() if after.any() else np.nan,int(ar.sum()),np.abs(rx-ry)[ar].max() if ar.any() else np.nan, int(np.isfinite(y).sum()), int(np.isfinite(x).sum())))
print('key | tau_old | tau_switch | LT common, max|dLT| | LT after switch: n, max | RZ after switch: n, max | LT levels old/new')
for r in rows:
    print(r[0],'%.3g'%r[1],'-' if r[2] is None else '%.3g'%r[2],r[3],'%.2g'%r[4],'|',r[5],'%.2g'%r[6],'|',r[7],'%.2g'%r[8],'|',r[9],r[10])
ov=[r for r in rows if r[2] is not None and r[1]>r[2]]
print('nodes where old reached beyond the first switch:',len(ov))
print(' with LT crossings after switch:',sum(r[5]>0 for r in ov),' max dLT after switch:',np.nanmax([r[6] for r in ov]),' max dRZ after switch:',np.nanmax([r[8] for r in ov]))


def spin_diff():
    """同じ時刻でのスピンの差: 元の解き方が準位 P8 を越えた時刻(切り替えより後)で、新しい解き方の包絡のスピンを LT から補間して比べる。"""
    out = []
    for r in rows:
        k, tsw = r[0], r[2]
        if tsw is None:
            continue
        x, y = np.asarray(a[k]['LT'], float), np.asarray(b[k]['LT'], float)
        fx = np.isfinite(x)
        sel = np.isfinite(y) & (y > np.log10(tsw)) & (y <= x[fx].max() if fx.any() else False)
        if not sel.any():
            continue
        al, sig, f, M, cs, chi0 = R.node_params(*k)
        bn = np.interp(y[sel], x[fx], R.P8[fx])            # 新しい解き方の b を、元の解き方の時刻で
        bo = R.P8[sel]
        cn = R.chi_of_w(R.w_of_b(bn, k[0], sig), cs)
        co = R.chi_of_w(R.w_of_b(bo, k[0], sig), cs)
        moved = chi0 - co.min()
        out.append((k, al, np.log10(f), chi0, int(sel.sum()), float(np.abs(cn - co).max()), float(moved)))
    print('key | alpha | log10 f | chi0 | n | max|dchi| at the same time | spin moved by the old run up to there')
    for o in out:
        print(o[0], '%.3f' % o[1], '%.2f' % o[2], '%.3f' % o[3], o[4], '%.2g' % o[5], '%.3g' % o[6])
    print('nodes', len(out), 'max |dchi|', max(o[5] for o in out))


spin_diff()
