#!/usr/bin/env python3
"""The numu CC score as a function of the reco vertex z, data vs prediction (MC scaled to the on-beam POT + off-beam),
at the preselection (cuts.PRESELECTION; --fv-margin for a box FV instead): per z bin the mean numu_score (data - prediction below) and
the fraction of candidates with numu_score > HIGH (data / prediction below). Rows: the front (FRONT_BINS) and the full z range.
Statistical errors: data from its own spread / binomial, the prediction from the weighted MC and off-beam entries.

  python analysis_village/SinglePhotonWC/numu_score_vs_z.py --mc $MCDIR --onbeam $ONBEAMDIR --offbeam $OFFBEAMDIR -o numu_vs_z/
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis_village.SinglePhotonWC import cuts, plot_data_mc as P  # noqa: E402

HIGH = 0.9
SCORE = "numu_score"   # as stored (on Nov30 = numu_score_3af_nocorr); the coworker's cut variable
FRONT_BINS = np.arange(10.0, 60.1, 2.5)
FULL_BINS = np.arange(10.0, 490.1, 20.0)
DATA, PRED = "#1f1f1e", "#2a78d6"


def profile(z, s, w, bins):
    """Per bin: weighted mean score and its error, weighted fraction above HIGH and its error (effective entries)."""
    i = np.digitize(z, bins) - 1
    out = np.full((4, len(bins) - 1), np.nan)
    for b in range(len(bins) - 1):
        k = i == b
        if not k.any():
            continue
        ww, ss = w[k], s[k]
        W, W2 = ww.sum(), (ww ** 2).sum()
        neff = W ** 2 / W2
        mu = (ww * ss).sum() / W
        var = (ww * (ss - mu) ** 2).sum() / W
        f = (ww * (ss > HIGH)).sum() / W
        out[:, b] = mu, np.sqrt(var / neff), f, np.sqrt(max(f * (1 - f), 1e-12) / neff)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", nargs="+", required=True)
    ap.add_argument("--onbeam", nargs="+", required=True)
    ap.add_argument("--offbeam", nargs="+", required=True)
    ap.add_argument("-o", "--outdir", default="numu_vs_z")
    ap.add_argument("-j", "--nproc", type=int)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    mc, _, pot_mc = P.load_mc(args.mc, None, nproc=args.nproc)
    on, pot_on, _ = P.load_data(args.onbeam, args.nproc, uboone_bdt=False)
    off, _, gates = P.load_data(args.offbeam, args.nproc, uboone_bdt=False)
    sc_mc, sc_off, line = P.normalisation(mc, on, off, pot_mc, pot_on, gates)
    print(line)
    mc, on, off = (d[cuts.passes(d, cuts.PRESELECTION)] for d in (mc, on, off))
    zp = np.r_[mc.nu_z.to_numpy(float), off.nu_z.to_numpy(float)]
    sp = np.r_[mc[SCORE].to_numpy(float), off[SCORE].to_numpy(float)]
    wp = np.r_[np.full(len(mc), sc_mc), np.full(len(off), sc_off)]
    zd, sd = on.nu_z.to_numpy(float), on[SCORE].to_numpy(float)
    okp, okd = np.isfinite(zp) & np.isfinite(sp), np.isfinite(zd) & np.isfinite(sd)

    fig, ax = plt.subplots(4, 2, figsize=(16, 14), sharex="col", gridspec_kw=dict(height_ratios=[3, 1.2, 3, 1.2], hspace=0.08, wspace=0.22))
    for col, bins in enumerate((FRONT_BINS, FULL_BINS)):
        c = 0.5 * (bins[1:] + bins[:-1]); xe = np.diff(bins) / 2
        p = profile(zp[okp], sp[okp], wp[okp], bins)
        d = profile(zd[okd], sd[okd], np.ones(okd.sum()), bins)
        for r, (j, lab) in enumerate(((0, "mean %s" % SCORE), (2, "fraction > %g" % HIGH))):
            a, rr = ax[2 * r, col], ax[2 * r + 1, col]
            a.fill_between(bins, np.r_[p[j] - p[j + 1], (p[j] - p[j + 1])[-1]], np.r_[p[j] + p[j + 1], (p[j] + p[j + 1])[-1]],
                           step="post", color=PRED, alpha=0.3, lw=0)
            a.stairs(p[j], bins, color=PRED, lw=2, label="prediction (MC + off-beam)")
            a.errorbar(c, d[j], d[j + 1], xerr=xe, fmt="o", color=DATA, ms=4.5, label="on-beam data")
            a.set_ylabel(lab); a.grid(alpha=0.3, ls=":")
            e = np.hypot(d[j + 1], p[j + 1])
            if r == 1:   # fraction: data / prediction
                a.set_ylim(0, 1)
                rr.errorbar(c, d[j] / p[j], e / p[j], xerr=xe, fmt="o", color=DATA, ms=4)
                rr.axhline(1, color="k", lw=0.8); rr.set_ylabel("data / pred."); rr.set_ylim(0.7, 1.3)
            else:        # mean score: data - prediction (a ratio is undefined near a zero mean)
                rr.errorbar(c, d[j] - p[j], e, xerr=xe, fmt="o", color=DATA, ms=4)
                rr.axhline(0, color="k", lw=0.8); rr.set_ylabel("data - pred.")
            rr.grid(alpha=0.3, ls=":")
        ax[0, col].set_title("%s (reco vertex z %g-%g cm)" % ("front" if col == 0 else "full range", bins[0], bins[-1]), loc="left")
        ax[-1, col].set_xlabel("reco vertex z [cm]")
    ax[0, 0].legend(frameon=False)
    fig.suptitle("Preselection: %s vs reco vertex z (statistical errors; the prediction band: MC + off-beam statistics)" % SCORE,
                 x=0.01, ha="left")
    out = os.path.join(args.outdir, "numu_score_vs_z.png")
    fig.savefig(out, dpi=110, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
