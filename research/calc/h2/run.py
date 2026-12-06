"""Hoffman2 のジョブ配列の中身。 python h2/run.py <task> <番号(1 から)> <本数> <out_dir>
task:
  corrgrid  kinn.corr_grid の 55 例(kinn._corr_job、補正のあり・なしを evolveN_checked で)。数秒で終わる例が多いので、
            本数を 11 ほどにして 1 本に 5 例ずつまとめる(1 分以下の本をたくさん流さない、Hoffman2 の作法)。
            Mac の kinn.py corrcheck の cases と同じ形の結果を出すので、Mac と照らせる。
  cost8     新しい表(reftab8)の費用の見積もり: 全節から無作為に 2000 節を解く(reftab8.cost_task。本数 100 なら 1 本 20 節)。
            結果は <out_dir>/cost8_<番号>.npz(準位・時間・呼び出しの回数・有効な年齢)。
  build8    新しい表の本番(reftab8.build_task): 先に reftab8.py plan で <out_dir>/build8_nodes.npy を作っておく。1 本が
            SLURM_CPUS_PER_TASK 並列で受け持ちを解き、<out_dir>/build8_<番号>.npz に節ごとに保存し直す(投げ直せば続きから)。
            上限は環境変数 SRLVK_CAP(呼び出しの回数、既定 2e7)。束ねるのは reftab8.py merge。
  buildwm   表の節を公開コード(Axion_SR)で解く本番(wmtab.build_task、D23 の設定)。先に wmtab.py plan で <out_dir>/build8_nodes.npy を作る。
            結果は build8 と同じ形の <out_dir>/build8_<番号>.npz。投げるのは h2/wm_submit.sh(julia のモジュールも読み込む)。
  merge     python h2/run.py merge <task> <out_dir>: <task>_*.json を一つにまとめて <out_dir>/<task>_all.json に。
出力: <out_dir>/<task>_<番号>.json(すでにあれば飛ばす。途中で切れても投げ直せば続きから)。"""
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def cases(task):
    import kinn
    if task == "corrgrid":
        return kinn.corr_grid(), kinn._corr_job
    raise ValueError(f"unknown task {task}")


def main():
    if sys.argv[1] == "merge":
        task, out = sys.argv[2], sys.argv[3]
        rows = []
        for p in sorted(glob.glob(os.path.join(out, f"{task}_[0-9]*.json"))):
            rows.extend(json.load(open(p)))
        json.dump(rows, open(os.path.join(out, f"{task}_all.json"), "w"))
        print(f"{len(rows)} rows -> {task}_all.json")
        return
    task, tid, ntask, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    if task == "cost8":                             # 新しい表の費用の見積もり(reftab8、結果は npz)
        import reftab8
        reftab8.cost_task(tid, ntask, out)
        return
    if task == "build8":                            # 新しい表の本番(reftab8.build_task。上限は環境変数 SRLVK_CAP)
        import reftab8
        reftab8.build_task(tid, ntask, out, cap=int(os.environ.get("SRLVK_CAP", "20000000")),
                           nproc=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
                           levels=int(os.environ.get("SRLVK_LEVELS", "8")))   # 10 は 311・522 を加えた運動論(2026-11-21)
        return
    if task == "buildwm":                           # 表の節を公開コードで解く本番(wmtab.build_task。場所と上限は環境変数 WMTAB_*。h2/wm_array.sh)
        import wmtab
        wmtab.build_task(tid, ntask, out)
        return
    path = os.path.join(out, f"{task}_{tid:05d}.json")
    if os.path.exists(path):
        print("already done:", path)
        return
    allc, fn = cases(task)
    mine = allc[tid - 1::ntask]                     # 番号 tid の受け持ち(本数で割った余り)
    rows = []
    for c in mine:
        t0 = time.time()
        r = fn(c)
        r["host_secs"] = time.time() - t0
        rows.append(r)
    tmp = path + ".tmp"
    json.dump(rows, open(tmp, "w"), default=float)
    os.replace(tmp, path)
    print(f"{len(rows)} cases -> {path}")


if __name__ == "__main__":
    main()
