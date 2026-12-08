#!/usr/bin/env python3
"""MC: where the neutrino interactions with a true vertex outside the FV (SIGNAL_FV_INSET) that pass the preselection
(cuts.PRESELECTION, or --chain) happen. Top row: their true vertex in z-x, z-y and x-y (2D histograms per 1e20 POT,
the active volume and the FV drawn); bottom row: where the same candidates are reconstructed. Plus the true vertex's
distance outside the active volume. Writes <chain>_oov_vertices.png.

  python analysis_village/SinglePhotonWC/plot_oov_vertices.py -i $MCDIR --uboone-bdt <xml dir> --cache <dir> -o <dir>
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis_village.SinglePhotonWC import cuts  # noqa: E402
from analysis_village.SinglePhotonWC.plot_selection import load_cached  # noqa: E402

VIEWS = [("z", "x", (-600, 800), (-600, 600)), ("z", "y", (-600, 800), (-600, 600)), ("x", "y", (-600, 600), (-600, 600))]
STEP = 20.0   # cm


def boxes(ax, a, b):
    av = cuts.ACTIVE_VOLUME; f = cuts.SIGNAL_FV_INSET
    for inset, col, lab in ((0, "#1f1f1e", "active volume"), (f, "#eb6834", "FV (%g cm)" % f)):
        x0, x1 = av[a][0] + inset, av[a][1] - inset; y0, y1 = av[b][0] + inset, av[b][1] - inset
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=col, lw=1.4, label=lab))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--inputs", nargs="+", required=True)
    ap.add_argument("--uboone-bdt", required=True)
    ap.add_argument("--cache")
    ap.add_argument("--chain", default="presel", choices=list(cuts.CHAINS))
    ap.add_argument("-o", "--outdir", default=".")
    ap.add_argument("-j", "--nproc", type=int)
    args = ap.parse_args()
    w, m, pot = load_cached(args.inputs, args.uboone_bdt, args.cache, args.nproc)
    sc = 1e20 / pot
    p = w[cuts.passes(w, cuts.CHAINS[args.chain])]
    o = p[~cuts.is_cosmic(p).fillna(False) & ~cuts.true_in_fv(p)]
    inav = cuts.true_in_active(o).to_numpy()
    print("%s: %d candidates, %d (%.1f%%) with a true vertex outside the FV: %.1f%% of them outside the active volume"
          % (args.chain, len(p), len(o), 100 * len(o) / len(p), 100 * (~inav).mean()))

    fig = plt.figure(figsize=(21, 13.5))
    g = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.7], hspace=0.32, wspace=0.35)
    for col, (a, b, ra, rb) in enumerate(VIEWS):
        for row, (pre, title) in enumerate((("true_vtx_", "true vertex"), ("nu_", "reco vertex of the same candidates"))):
            ax = fig.add_subplot(g[row, col])
            ea, eb = np.arange(ra[0], ra[1] + 1, STEP), np.arange(rb[0], rb[1] + 1, STEP)
            h, _, _ = np.histogram2d(o[pre + a], o[pre + b], [ea, eb])
            im = ax.pcolormesh(ea, eb, (h * sc).T, cmap="viridis", vmin=0)
            h[h > 0] = np.nan
            boxes(ax, a, b)
            ax.set_xlabel("%s %s [cm]" % (title.split()[0], a)); ax.set_ylabel("%s %s [cm]" % (title.split()[0], b))
            ax.set_aspect("equal"); ax.set_title("%s, %s-%s" % (title, a, b), loc="left", fontsize=11)
            cb = fig.colorbar(im, ax=ax, shrink=0.85); cb.set_label("per 1e20 POT, %g cm bins" % STEP, fontsize=10)
            if row == 0 and col == 0:
                ax.legend(fontsize=9, loc="upper left")
    ax = fig.add_subplot(g[2, :])
    d = -cuts._true_vtx_dist(o)   # positive outside the active volume
    e = np.arange(-cuts.SIGNAL_FV_INSET, 601, 10.0)
    ax.hist(d.clip(e[0], e[-1] - 1e-3), e, weights=np.full(len(d), sc), color="#2a78d6", edgecolor="white")
    ax.axvline(0, color="k", lw=1); ax.text(2, ax.get_ylim()[1] * 0.9, " active-volume wall", fontsize=10)
    ax.set_xlabel("true vertex distance outside the active volume [cm] (negative: inside, in the %g cm shell; last bin: overflow)"
                  % cuts.SIGNAL_FV_INSET)
    ax.set_ylabel("candidates / 1e20 POT / 10 cm")
    for q in (50, 75):
        v = np.percentile(d, q); ax.axvline(v, color="#eb6834", ls="--", lw=1); ax.text(v, ax.get_ylim()[1] * 0.75, " %d%%: %.0f cm" % (q, v), color="#eb6834")
    fig.suptitle("MC, %s: candidates with a true neutrino vertex outside the %g cm FV (%.0f / 1e20 POT, %.1f%% of the selection; "
                 "%.0f%% outside the active volume)" % (args.chain, cuts.SIGNAL_FV_INSET, len(o) * sc, 100 * len(o) / len(p), 100 * (~inav).mean()),
                 x=0.01, ha="left", fontsize=13)
    out = os.path.join(args.outdir, "%s_oov_vertices.png" % args.chain.replace("+", "_"))
    fig.savefig(out, dpi=110, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
