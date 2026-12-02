"""E45: 重力波の Teukolsky の表を全部の対にそろえて(E44 の本番の表)、照合の 60 点を公開コードで解き直す。
  freeze            : 表のフォルダ Refs/code/gw_kerr_all を作る(E41 の gw_kerr_n8 の表 + E44 の本番の表。同じ対は gw_kerr_n8 の側を残す)
  run [並列] [秒] [pid,...] : 60 点を解く(設定・超放射の表の直しは E42 の N8kerr_zfix と同じ。表のフォルダだけ違う。結果は wm_runs_pts/pid<番号>/N8kerr_all)
  eval              : 新しい表の解(N8kerr_all)を、前の解(N8kerr_zfix)と、このノートの運動論の解と比べる(比べ方は E42 の eval と同じ)
実行: research/calc から。出力: out/e45.json
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import e40_kerr_tables as E40  # noqa: E402
import e41_kerr_resolve as E41  # noqa: E402
import e42_zero_fix as E42  # noqa: E402

CODE = os.path.abspath(os.path.join(HERE, "..", "..", "Refs", "code"))
KDIR0, PROD, KDIR = E41.KDIR, os.path.join(CODE, "gw_kerr_prod", "tables"), os.path.join(CODE, "gw_kerr_all")
KIND = "N8kerr_all"


def save_part(key, val):
    path = os.path.join(OUT, "e45.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1, default=float)


def part_freeze():
    os.makedirs(KDIR, exist_ok=True)
    T0, T1 = E40.tables(KDIR0), E40.tables(PROD)
    pair = lambda k: ("tr" if k[0] == "tr" else "ann", frozenset((k[1], k[2])))
    have = {pair(k) for k in T0}
    for p in T0.values():
        shutil.copy2(p, os.path.join(KDIR, os.path.basename(p)))
    dup, add = [], 0
    for k, p in T1.items():
        if pair(k) in have:
            dup.append(os.path.basename(p)); continue
        shutil.copy2(p, os.path.join(KDIR, os.path.basename(p))); add += 1
    T = E40.tables(KDIR)
    out = dict(from_n8=len(T0), from_prod=add, prod_skipped_same_pair=sorted(dup), files=len(T), tr=sum(k[0] == "tr" for k in T), ann=sum(k[0] != "tr" for k in T))
    save_part("freeze", out)
    print(json.dumps(out, indent=1))


def part_run(nproc=6, wall=1500, only=None):
    assert os.path.isdir(KDIR), "run freeze first"
    E41.KDIR, E42.KIND = KDIR, KIND                    # E42 の run を、表のフォルダと結果の名前だけ変えて使う
    E42.part_run(nproc, wall, only)


def part_eval():
    import e35_wm_points as E35
    E42.KIND0, E42.KIND, E42.save_part = "N8kerr_zfix", KIND, save_part   # E42 の eval を、比べる二つの解の名前と出力だけ変えて使う(「before」= N8kerr_zfix、「fixed」= N8kerr_all)
    E42.part_eval()
    part_channels()


def part_channels():
    """表がついた過程の数(実行の記録から)。前の解(N8kerr_zfix)と新しい解(N8kerr_all)。"""
    import numpy as np
    import e35_wm_points as E35
    out = {}
    for nm in ("N8kerr_zfix", KIND):
        c = np.array([E41.kerr_channels(E35.run_dir(pt, nm)) for pt in E35.points()])
        out[nm] = dict(points=len(c), ann_tabled=int(c[:, 0].sum()), ann=int(c[:, 1].sum()), tr_tabled=int(c[:, 2].sum()), tr=int(c[:, 3].sum()),
                       tr_all_tabled_points=int((c[:, 2] == c[:, 3]).sum()), tr_min=int(c[:, 3].min()), tr_max=int(c[:, 3].max()), ann_min=int(c[:, 1].min()), ann_max=int(c[:, 1].max()),
                       per_point={str(pt["pid"]): [int(x) for x in r] for pt, r in zip(E35.points(), c)})
    save_part("kerr_channels", out)
    print(json.dumps({k: {a: b for a, b in v.items() if a != "per_point"} for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "freeze":
        part_freeze()
    elif part == "run":
        only = {int(x) for x in sys.argv[4].split(",")} if len(sys.argv) > 4 else None
        part_run(int(sys.argv[2]) if len(sys.argv) > 2 else 6, int(sys.argv[3]) if len(sys.argv) > 3 else 1500, only)
    elif part == "eval":
        part_eval()
    elif part == "channels":
        part_channels()
