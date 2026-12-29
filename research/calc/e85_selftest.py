"""E85: 単体版の候補(out/work/e85_cand)の自己診断のデータ selftest.npz を書き、README に書く数を出す。
  1. selftest.npz: 入力 5000 個(広い範囲 2500、集団らしい範囲 1500、速く回る 20--45 Msun の窓のあたり 1000)と、この計算機での出力。
     selftest.py は share/chi_sr8/selftest.py の写し(中身は表によらない)。書いたあとで走らせ、OK を確かめる。
  2. 印の割合の表(質量の帯ごと。年齢は 1e7--1e10 年の対数一様)。
  3. 速さ(集団らしい入力 1e6 個を 1e5 個ずつ)。
実行(research/calc から): ~/miniforge3/bin/python3 e85_selftest.py  → out/work/e85_cand/selftest.npz・selftest.py、out/e85_cand_readme.json
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

import export_chisr8 as X

CAND = "out/work/e85_cand"
MBINS = ((5, 10), (10, 20), (20, 40), (40, 80), (80, 150))
ROWS = ((0.71, 11.25, 13, "1g"), (0.71, 11.25, 13, "fast"), (0.71, 13, 16, "1g"), (0.71, 13, 16, "fast"), (0.71, 16, 19, "1g"), (0.71, 16, 19, "fast"),
        (0.3, 11.25, 13, "1g"), (0.4, 11.25, 13, "fast"), (1.5, 11.25, 13, "1g"), (1.5, 11.25, 13, "fast"))


def main(cand=CAND, report="out/e85_cand_readme.json"):
    CAND = cand
    spec = importlib.util.spec_from_file_location("chi_sr8_cand", os.path.join(CAND, "chi_sr8.py")); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    model = mod.ChiSR8(os.path.join(CAND, "chi_sr8_tables.npz")); rep = {}
    rng = np.random.default_rng(86)
    parts = [X.sample_broad(rng, 2500), X.sample_pop(rng, 1500),
             (rng.uniform(15, 45, 1000), rng.uniform(0.6, 0.95, 1000), 10 ** rng.uniform(6, 10, 1000), rng.uniform(0.3e-12, 0.9e-12, 1000), 10 ** rng.uniform(11, 14.5, 1000))]
    M, c0, T, mu, f = (np.concatenate([p[k] for p in parts]) for k in range(5))
    chi, reg = X.strict(model)(M, c0, T, mu, f); lo, hi, _ = X.strict(model.bounds)(M, c0, T, mu, f)
    np.savez_compressed(os.path.join(CAND, "selftest.npz"), M=M, chi0=c0, T=T, mu=mu, f=f, chi=chi, regime=reg, lo=lo, hi=hi)
    shutil.copyfile("../../share/chi_sr8/selftest.py", os.path.join(CAND, "selftest.py"))
    r = subprocess.run([sys.executable, os.path.join(CAND, "selftest.py")], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip().endswith("OK"), r.stdout + r.stderr
    rep["selftest"] = dict(n=len(M), regime_share=X.shares(reg), output=r.stdout.strip().split("\n"))
    tab = []
    rng = np.random.default_rng(87); n = 20000
    for mu12, l0, l1, spin in ROWS:
        row = dict(mu_1e12=mu12, log10f=[l0, l1], spin=spin, cells=[])
        for m0, m1 in MBINS:
            Mm = rng.uniform(m0, m1, n); cc = np.minimum(rng.beta(0.69, 2.28, n), 0.99) if spin == "1g" else rng.uniform(0.6, 0.9, n)
            _, rr = model(Mm, cc, 10 ** rng.uniform(7, 10, n), np.full(n, mu12 * 1e-12), 10 ** rng.uniform(l0, l1, n))
            row["cells"].append([round(100 * float(np.mean(rr == k)), 1) for k in (3, 5)])
        tab.append(row)
    rep["share_3_5_percent"] = tab
    args = X.sample_pop(np.random.default_rng(88), 1000000); t0 = time.time()
    for i in range(0, 1000000, 100000):
        model(*[x[i:i + 100000] for x in args])
    rep["sec_per_1e6_population"] = round(time.time() - t0, 1)
    json.dump(rep, open(report, "w"), indent=1); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
