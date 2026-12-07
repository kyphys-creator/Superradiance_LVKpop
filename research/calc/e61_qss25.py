"""E61: つり合いの条件で進める解法を、E57・E58 と同じ 25 節の見本で試す(2026-12-06、ユーザー「25 節で試す」)。

実行は out/work/wm_qss25(写し Refs/code/wm_qss/src、NL_AVG=1 と NL_QSS=1、上限 1800 秒、Mac で 8 並列。git に入れない)。
  avg <つり合いの結果> <比べる相手の結果>  : e58_avg_trial.part_avg と同じ比べ(終わり方・時間・届いた mu T・スピンの曲線の差)に、つり合いの区間と歩の数を足す
  conv <結果 A> <結果 B>                  : e58_avg_trial.part_conv と同じ(arXiv:2611.15865 の式 (26) の判定)
出力は out/e61.json。実行: research/calc から。公開コードの値は写さない。
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import e58_avg_trial as E58  # noqa: E402


def _save(name, res):
    p = os.path.join(OUT, "e61.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    if name.startswith("avg_"):                      # つり合いの区間と歩の数を、節の記録から足す
        dq = os.path.join(OUT, "work", res["folder"], "logs")
        for r in res["rows"]:
            lg = os.path.join(dq, E58.tag(tuple(r["key"])) + ".log")
            txt = open(lg, errors="replace").read() if os.path.exists(lg) else ""
            m = re.search(r"qss: (\d+) stretches, (\d+) steps", txt)
            r["qss_stretches"], r["qss_steps"] = (int(m.group(1)), int(m.group(2))) if m else (None, None)
            r["qss_no_balance"] = txt.count("qss: no balance point at")
        name = name + "_vs_" + res["ref"]
    d[name] = res
    json.dump(d, open(p, "w"), indent=1, ensure_ascii=False)


E58._save = _save

if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "avg":
        E58.part_avg(a[1], a[2])
    elif a and a[0] == "conv":
        E58.part_conv(a[1], a[2])
    else:
        print(__doc__)
