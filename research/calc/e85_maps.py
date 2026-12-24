"""E85: 新しい表(reftab8_wm_20261218.npz)でヒートマップを描き直す(2026-12-21、ユーザー「ヒートマップを描こう」)。
絵の作りは e82_maps.py と同じ(横 log10 f、縦 alpha、区分 4 つ)。変えた所は 2 つ:
  map3_provenance : 行を 3 つにした(手を入れた解き手で解いた節、未確定の印の節、解けていない節)。
  map5_final_spin : 印の規則を渡す版(share/chi_sr8)と同じにした(LF_MIN、未確定の節、印 5 を早める規則 EARLY5)。
表を読むだけで、新しい計算はしない。
実行: research/calc から `python3 e85_maps.py`。出力 out/e85_maps/*.pdf と *.png、数 out/e85_maps.json。
"""
import json
import os

import numpy as np

import chisr8
import e82_maps as E
import e85_export as X

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "out", "work", "reftab8_wm_20261218.npz")
E.OUTD = os.path.join(HERE, "out", "e85_maps")
ROWS = [("modified solver", "share solved with the modified solver", "Blues"),
        ("undetermined", "share flagged undetermined", "Purples"),
        ("not solved", "share not solved", "Oranges")]


def map3(T):
    z = np.load(TAB, allow_pickle=True)
    fmap = -np.ones(len(T["keep"]), int)
    fmap[T["keep"]] = np.arange(T["keep"].sum())
    mod = {t: np.zeros(T[t]["st"].shape, bool) for t, _ in E.TAGS}
    for d in ("wmprod5_full", "wmprod6_full", "wmprod7_full"):
        p = os.path.join(HERE, "out", "work", d, "solved_keys.npy")
        for k in np.load(p):
            t = [x for x, v in E.PIECE.items() if v == k[0]][0]
            if fmap[k[3]] >= 0:
                mod[t][k[1], k[2], fmap[k[3]], k[4]] = True
    und = {t: (z["und_" + t][:, :, T["keep"]].astype(bool) if "und_" + t in z.files else np.zeros(T[t]["st"].shape, bool)) for t, _ in E.TAGS}
    fig, axs = E.grid(T, 3, "Where the nodes come from: share of the 50 nodes (25 initial spins, 2 masses) at each point", [r[0] for r in ROWS])
    tot = dict(nodes=0, modified=0, undetermined=0, not_solved=0)
    ms = [None] * 3
    for j, (t, _) in enumerate(E.TAGS):
        st = T[t]["st"]
        have = (st >= 0).sum(axis=(1, 3))
        ok = np.where(have > 0, 0, -1)
        parts = [mod[t] & (st == 0), und[t] & (st >= 0), st == 1]
        for i, part in enumerate(parts):
            with np.errstate(invalid="ignore", divide="ignore"):
                fr = np.where(have > 0, part.sum(axis=(1, 3)) / have, np.nan)
            ms[i] = E.panel(axs[i, j], T, fr, ok, cmap=ROWS[i][2], vmin=0, vmax=1)
        tot["nodes"] += int((st >= 0).sum())
        tot["modified"] += int(parts[0].sum()); tot["undetermined"] += int(parts[1].sum()); tot["not_solved"] += int(parts[2].sum())
    for i, m in enumerate(ms):
        p = axs[i, -1].get_position()
        c = fig.colorbar(m, cax=fig.add_axes([0.89, p.y0, 0.013, p.y1 - p.y0]))
        c.set_label(ROWS[i][1], fontsize=7)
        c.ax.tick_params(length=2, width=0.5)
    E.save(fig, "map3_provenance")
    print("map3:", tot)
    return tot


if __name__ == "__main__":
    T = E.load(TAB)
    E.map1(T); E.map2(T)
    tot = map3(T)
    E.map4(T)
    pack0 = chisr8.pack
    chisr8.pack = lambda p: pack0(p, lf_min=X.LF_MIN, early5=X.EARLY5)   # 渡す版と同じ印の規則
    E.map5(TAB)
    json.dump(dict(table=os.path.relpath(TAB, HERE), map3=tot, LF_MIN=X.LF_MIN, EARLY5=list(X.EARLY5)), open(os.path.join(HERE, "out", "e85_maps.json"), "w"), indent=1)
