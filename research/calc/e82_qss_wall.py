"""E82: 本番の解き直し(上限 7,200 秒)でも時間切れだった節の見本を、つり合いの解法と振動の平均で流す(2026-12-09、ユーザー「つりあいと+振動を平均する解き方を試して欲しい」)。

  pick <解き直しの結果> <出力の場所> [f の節ごとの数=3] : 時間切れ(status 1)の節から、f の節ごとに同じ数を無作為に選び(種は固定)、<出力の場所>/build8_nodes.npy に置く
  pickok <解き直しの結果> <出力の場所> [f の節ごとの数=3] [秒の下限=1000] : 元の解き方で終わりまで解けた節(status 0)のうち、かかった時間が下限より長い節から同じやり方で選ぶ(元の解き方の答えと比べるため。ユーザー「すでに解き直したものがあるので、それと比べたい」)
  all <出力の場所> <解き直しの結果> [...]                : 渡した結果の時間切れ(status 1)の節を全部、<出力の場所>/build8_nodes.npy に置く(ユーザー「さっき解けなかったやつも全部やる」)
  count <見本の結果> <解き直しの結果>                  : 見本の終わり方と届いた時刻を、元の解き方の結果と並べる
  curve <見本の結果> <解き直しの結果>                  : 元の解き方が届いた範囲で、スピンの座標ごとの時刻(RZ)を比べる
実行の場所は out/work(git に入れない)。写し Refs/code/wm_qss/src、NL_AVG=1 と NL_QSS=1。出力は out/e82.json。実行: research/calc から。
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def load(d):
    r = {}
    for f in sorted(glob.glob(os.path.join(d, "build8_0*.npz"))):
        z = np.load(f, allow_pickle=True)
        for i, k in enumerate(z["key"]):
            r[tuple(int(x) for x in k)] = dict(status=int(z["status"][i]), tau=float(z["tau_valid"][i]), secs=float(z["secs"][i]),
                                               reason=str(z["reason"][i]), RZ=z["RZ"][i], LT=z["LT"][i])
    return r


def _save(name, res):
    p = os.path.join(OUT, "e82.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    d[name] = res
    json.dump(d, open(p, "w"), indent=1, ensure_ascii=False)


def pick(src, dst, per_f=3, seed=82, ok_min_secs=None):
    r = load(src)
    if ok_min_secs is None:
        wall = sorted(k for k, v in r.items() if v["status"] == 1)
    else:
        wall = sorted(k for k, v in r.items() if v["status"] == 0 and v["secs"] >= ok_min_secs)
    rng = np.random.default_rng(seed)
    sel = []
    for fi in sorted({k[3] for k in wall}):
        c = [k for k in wall if k[3] == fi]
        idx = rng.choice(len(c), size=min(per_f, len(c)), replace=False)
        sel += [c[i] for i in sorted(idx)]
    os.makedirs(dst, exist_ok=True)
    np.save(os.path.join(dst, "build8_nodes.npy"), np.array(sel, dtype=np.int64))
    res = dict(source=src, n_wall=len(wall), n_pick=len(sel), per_f=per_f, seed=seed, ok_min_secs=ok_min_secs, keys=[list(k) for k in sel],
               tau_old=[r[k]["tau"] for k in sel], secs_old=[r[k]["secs"] for k in sel])
    _save("pick" if ok_min_secs is None else "pickok", res)
    print(json.dumps({k: v for k, v in res.items() if k not in ("keys", "tau_old")}))
    for k in sel:
        print(k, "tau_old %.3g" % r[k]["tau"], "%.0f s" % r[k]["secs"])


def count(new, old):
    a, b = load(new), load(old)
    rows = []
    for k in sorted(a):
        rows.append(dict(key=list(k), status=a[k]["status"], reason=a[k]["reason"], tau=a[k]["tau"], secs=a[k]["secs"], tau_old=b[k]["tau"]))
    res = dict(new=new, old=old, n=len(rows), solved=sum(r["status"] == 0 for r in rows),
               further=sum(r["status"] != 0 and r["tau"] > r["tau_old"] for r in rows),
               not_further=sum(r["status"] != 0 and r["tau"] <= r["tau_old"] for r in rows),
               reasons={x: sum(r["reason"] == x for r in rows) for x in sorted({r["reason"] for r in rows})}, rows=rows)
    _save("count", res)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False))
    for r in rows:
        print(r["key"], r["status"], r["reason"], "tau %.3g (old %.3g)" % (r["tau"], r["tau_old"]), "%.0f s" % r["secs"])


def curve(new, old):
    """元の解き方が届いた範囲(両方で有限の RZ)で、スピンの座標ごとの時刻の差 |Δ log10 τ| の最大と、その数。"""
    a, b = load(new), load(old)
    rows = []
    for k in sorted(a):
        x, y = np.asarray(a[k]["RZ"], float), np.asarray(b[k]["RZ"], float)
        m = np.isfinite(x) & np.isfinite(y)
        d = np.abs(x[m] - y[m])
        rows.append(dict(key=list(k), n_common=int(m.sum()), n_old=int(np.isfinite(y).sum()), n_new=int(np.isfinite(x).sum()),
                         max_abs_diff=float(d.max()) if m.any() else None))
    _save("curve", dict(new=new, old=old, rows=rows))
    for r in rows:
        print(r)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "pick":
        pick(a[1], a[2], int(a[3]) if len(a) > 3 else 3)
    elif a[0] == "pickok":
        pick(a[1], a[2], int(a[3]) if len(a) > 3 else 3, seed=83, ok_min_secs=float(a[4]) if len(a) > 4 else 1000.0)
    elif a[0] == "all":
        sel = []
        for d in a[2:]:
            sel += sorted(k for k, v in load(d).items() if v["status"] == 1)
        assert len(sel) == len(set(sel))
        np.random.default_rng(84).shuffle(sel)           # 本ごとの時間をならす
        os.makedirs(a[1], exist_ok=True)
        np.save(os.path.join(a[1], "build8_nodes.npy"), np.array(sel, dtype=np.int64))
        _save("all", dict(sources=a[2:], n=len(sel), seed=84))
        print(len(sel), "nodes ->", a[1])
    elif a[0] == "count":
        count(a[1], a[2])
    elif a[0] == "curve":
        curve(a[1], a[2])
