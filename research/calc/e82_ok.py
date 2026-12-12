"""E82(続き): 元の解き方(本番の解き直し wmprod3)で終わりまで解けた 57 節を、つり合いと平均の解き方(out/work/wm_qss_ok)で解き、
同じ時刻でのスピンの差を出す。節の記録から、平均の跳びとつり合いの歩の中身(回数、時刻を進めた倍率、跳びの限りの種類、跳びが動かしたスピン)も並べる。
出力は out/e82_ok.json。実行: research/calc から `python3 e82_ok.py`。公開コードの値は写さない。
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e82_qss_wall as E  # noqa: E402
import e82_spot as S  # noqa: E402
import reftab8 as R  # noqa: E402

NUM = r"([-+0-9.eE]+)"


def logstats(lg):
    txt = open(lg, errors="replace").read()
    jumps = re.findall(r"avg jump \d+: t " + NUM + " -> " + NUM + r"\s+window " + NUM + r" yr\s+spin " + NUM + " -> " + NUM + r"\s+M " + NUM + " -> " + NUM + r"\s+limit (\S+)", txt)
    fac = [float(j[1]) / float(j[0]) for j in jumps]
    dsp = [abs(float(j[4]) - float(j[3])) for j in jumps]
    nwin = [(float(j[1]) - float(j[0])) / float(j[2]) for j in jumps]
    m = re.search(r"qss: (\d+) stretches, (\d+) steps", txt)
    qs = re.findall(r"qss step \d+: t = " + NUM + r"\s+dt " + NUM, txt)
    ends = re.findall(r"qss end \d+: t = " + NUM + r"\s+after (\d+) steps \((.*?)\)\s+spin " + NUM, txt)
    starts = re.findall(r"qss start \d+: t = " + NUM + r".*?spin " + NUM, txt)
    qd = sum(abs(float(e[3]) - float(s[1])) for s, e in zip(starts, ends))
    ret = re.search(r"solver retcode: (\w+)\s+t_end = (\S+) of (\S+)\s+\[setup (\S+) s, integration (\S+) s, (\d+) steps", txt)
    return dict(jumps=len(jumps), jump_fac_max=max(fac) if fac else 1.0, jump_limit_t=sum(j[7] == "t" for j in jumps), jump_dspin=float(sum(dsp)), jump_dspin_max=max(dsp) if dsp else 0.0,
                jump_windows_max=max(nwin) if nwin else 0.0, qss_stretches=int(m.group(1)) if m else 0, qss_steps=int(m.group(2)) if m else 0, qss_dspin=float(qd),
                retcode=ret.group(1) if ret else None, radau_steps=int(ret.group(6)) if ret else None)


def main(new="out/work/wm_qss_ok", old="out/work/wmprod3"):
    a, b = E.load(new), E.load(old)
    rows = []
    for k in sorted(a):
        al, sig, f, M, cs, chi0 = R.node_params(*k)
        d, moved, n = S.spin_diff(k, a[k], b[k])
        x, y = np.asarray(a[k]["LT"], float), np.asarray(b[k]["LT"], float)
        c = np.isfinite(x) & np.isfinite(y) & (R.P8 > 0)
        r = dict(key=list(k), alpha=al, log10f=float(np.log10(f)), M=M, chi0=chi0, status=a[k]["status"], reason=a[k]["reason"], tau=a[k]["tau"], secs=a[k]["secs"], secs_old=b[k]["secs"],
                 dchi=d, moved=moved, n_lt=n, n_lt_new=int((np.isfinite(x) & (R.P8 > 0)).sum()), n_lt_old=int((np.isfinite(y) & (R.P8 > 0)).sum()),
                 dlt_max=float(np.abs(x - y)[c].max()) if c.any() else None)
        r.update(logstats(os.path.join(new, "logs", "p%d_a%d_s%d_f%d_m%d.log" % tuple(k))))
        rows.append(r)
    done = [r for r in rows if r["status"] == 0]
    cmp_ = [r for r in done if r["dchi"] is not None]
    still = [r for r in done if r["n_lt_new"] == 0 and r["n_lt_old"] == 0]
    mism = [r for r in done if r["dchi"] is None and not (r["n_lt_new"] == 0 and r["n_lt_old"] == 0)]
    dc = np.array([r["dchi"] for r in cmp_])
    res = dict(n=len(rows), solved=len(done), not_solved=[(r["key"], r["retcode"], r["tau"]) for r in rows if r["status"] != 0], comparable=len(cmp_), spin_still_in_both=len(still), mismatch=len(mism),
               dchi_bins={"<=1e-4": int((dc <= 1e-4).sum()), "1e-4..1e-3": int(((dc > 1e-4) & (dc <= 1e-3)).sum()), "1e-3..1e-2": int(((dc > 1e-3) & (dc <= 1e-2)).sum()),
                          "1e-2..2e-2": int(((dc > 1e-2) & (dc <= 2e-2)).sum()), ">2e-2": int((dc > 2e-2).sum())}, dchi_max=float(dc.max()), rows=rows)
    json.dump(res, open(os.path.join(HERE, "out", "e82_ok.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    print("key alpha log10f | reason secs(old) | dchi moved dLT | jumps facmax limit_t dspin(max) winmax | qss st/steps dspin | radau steps")
    for r in sorted(rows, key=lambda r: -(r["dchi"] or 0)):
        print(r["key"], "%.3f %.2f" % (r["alpha"], r["log10f"]), "|", r["reason"], "%.0f(%.0f)" % (r["secs"], r["secs_old"]), "|",
              "%.2g" % r["dchi"] if r["dchi"] is not None else "-", "%.3g" % r["moved"] if r["moved"] is not None else "-", "%.2g" % r["dlt_max"] if r["dlt_max"] is not None else "-", "|",
              r["jumps"], "%.3g" % r["jump_fac_max"], r["jump_limit_t"], "%.2g(%.2g)" % (r["jump_dspin"], r["jump_dspin_max"]), "%.0f" % r["jump_windows_max"], "|",
              "%d/%d %.2g" % (r["qss_stretches"], r["qss_steps"], r["qss_dspin"]), "|", r["radau_steps"], r["retcode"])


if __name__ == "__main__":
    main(*sys.argv[1:])
