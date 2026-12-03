"""E49: 配られている n = 8 の表と食い違う 3 点で、公開コードの固有値の計算(実部だけ手がかり、e49_sr_guided.jl)がどちらの値を出すかを見る。
入力: out/work/e49/disc_811.log(角度の打ち切り 4)、disc_855.log(8)。点は out/work/e49/disc_pts.py で用意した。
比べる相手: 配られている表と、連分数法で作り直した確かめ用の表(out/work/e49/tab_check。alpha の小さい側から順に進めた値)。
実行: research/calc から python3 e49_sr_disc.py。出力: out/e49_disc.json(比だけ)
"""
import json
import os
import re

import numpy as np

import e49_sr_tables as E

out = []
for f in ("out/work/e49/disc_811.log", "out/work/e49/disc_855.log"):
    for ln in open(f, errors="replace"):
        m = re.match(r"GUIDED (\d+) (\d+) (\d+) (\S+) (\S+) (\S+) (\S+) (\S+)", ln)
        if not m:
            continue
        lv = tuple(int(m.group(i)) for i in (1, 2, 3))
        al, a, wR, wI, t = (float(m.group(i)) for i in (4, 5, 6, 7, 8))
        nm = E.name(lv)
        Sp = np.load(os.path.join(E.SVE, "Imag_ergC_pos_%s.npz" % nm))
        S = E.signed(Sp, np.load(os.path.join(E.SVE, "Imag_ergC_neg_%s.npz" % nm)))
        O = E.signed(np.load(os.path.join(E.DIRS["check"], "Imag_ergC_pos_%s.npz" % nm)), np.load(os.path.join(E.DIRS["check"], "Imag_ergC_neg_%s.npz" % nm)))
        i, j = np.argmin(abs(Sp[:, 0, 0] - al)), np.argmin(abs(Sp[0, :, 1] - a))
        out.append(dict(level=nm, alpha=al, a=a, cheby_over_ours_minus_1=wI / float(O[i, j]) - 1, shipped_over_ours=float(S[i, j] / O[i, j]), shipped_over_cheby=float(S[i, j] / wI), secs=t))
        print(nm, "alpha %.4f a %.4f | cheby/ours-1 %.1e | shipped/ours %.4f | shipped/cheby %.4f" % (al, a, wI / O[i, j] - 1, S[i, j] / O[i, j], S[i, j] / wI))
json.dump(out, open("out/e49_disc.json", "w"), indent=1)
