"""E82(続き): 外れの 2 節を、生の出力を残して 4 通り(orig・new・avg・tfac、out/work/wm_qss_outlier/run.sh)で流し直し、スピンの曲線を元の解き方と重ねる
(2026-12-09、ユーザー「外れた 2 節の原因を先に調べる」)。実行: research/calc から `python3 e82_outlier.py`。画面に出すだけ。公開コードの値は写さない。
"""
import sys,os,glob,numpy as np
sys.path.insert(0,'.')
import wmtab
D='out/work/wm_qss_outlier'
for n in ['p1_a40_s12_f20_m1','p1_a42_s4_f19_m0']:
    print('=====',n)
    runs={}
    for v in ['orig','new','avg','tfac']:
        d=os.path.join(D,v,n)
        w=wmtab.read_run(d)
        done=open(os.path.join(d,'done.txt')).read().split() if os.path.exists(os.path.join(d,'done.txt')) else ['?','0']
        runs[v]=w
        print(v,done[:2],'points',len(w['t']),'t_end %.4g'%w['t'][-1],'chi_end %.6f'%w['chi'][-1],'chi0 %.4f'%w['chi'][0])
    o=runs['orig']
    tt=np.geomspace(max(o['t'][0],1e3),o['t'][-1],4000)
    co=np.interp(np.log(tt),np.log(o['t']),o['chi'])
    for v in ['new','avg','tfac']:
        w=runs[v]; m=tt<=w['t'][-1]
        c=np.interp(np.log(tt[m]),np.log(w['t']),w['chi'])
        d=np.abs(c-co[m]); i=d.argmax()
        first=np.argmax(d>1e-4) if (d>1e-4).any() else None
        print(' ',v,'max|dchi| %.3g at t=%.4g (orig %.5f, this %.5f)'%(d[i],tt[m][i],co[m][i],c[i]),'| first >1e-4 at t=%s'%('%.4g (orig chi %.5f)'%(tt[m][first],co[m][first]) if first is not None else '-'))
    # orig curve landmarks
    for q in [0.99,0.9,0.5,0.1,0.01]:
        tot=o['chi'][0]-o['chi'][-1]; j=np.argmax(o['chi']<=o['chi'][0]-(1-q)*tot)
        print('   orig spin at %.0f%% remaining: t=%.4g chi=%.5f'%(100*q,o['t'][j],o['chi'][j]))
