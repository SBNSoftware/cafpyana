#!/usr/bin/env python3
"""Does a cut on the Wire-Cell matched flash PE improve the data / MC agreement at the front of the detector?

For each cut value (flash_pe > c, on top of cuts.PRESELECTION): the reco vertex z in the front 50 cm of the FV
(20 bins of 2.5 cm), its chi2 / ndf against the prediction (POT normalisation, and shape only), data / prediction
in z 10-25, 25-40, 40-60 cm and in the reference z 60-250 cm, the double ratio R = (data/pred)_10-25 /
(data/pred)_60-250, and the share of the dirt (outside FV) group that the cut keeps. Uncertainties: statistics of
the data, the MC and the off-beam (no flux / xsec covariance: it is mostly a normalisation, which the shape-only
chi2 and R remove).

Writes nu_z_front_by_pecut.png and nu_z_by_pecut.png (the vertex z distributions, data against the prediction
with the dirt drawn on its own, and data / prediction, one column per cut), frontz_pecut.png (the summary
numbers against the cut) and frontz_pecut.json (binned counts only).

usage: python frontz_pecut.py --mc $MCDIR --onbeam $ONBEAMDIR --offbeam $OFFBEAMDIR [--cuts 0 1000 2000 ...] [-o DIR]
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis_village.SinglePhotonWC import cuts, dfio  # noqa: E402
from analysis_village.SinglePhotonWC.cutflow import load as load_mc  # noqa: E402
from analysis_village.SinglePhotonWC.plot_data_mc import load_data, normalisation  # noqa: E402
from analysis_village.SinglePhotonWC.plot_selection import fs  # noqa: E402

plt.style.use(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dune.mplstyle"))

FRONT = np.linspace(cuts.FV_INSET, cuts.FV_INSET + 50, 21)
RANGES = [(10, 25), (25, 40), (40, 60), (60, 250)]
DIRT = [8, 11, 12]
FULL = np.linspace(0, 500, 21)   # the full vertex z (preselection starts at FV_INSET)


def z_grid(mc, on, off, sc_mc, sc_off, cut_values, edges, title, path):
    """vertex z data vs prediction (dirt / other MC / off-beam stacked) and data / prediction, one column per cut"""
    nc = len(cut_values)
    fig, axs = plt.subplots(2, nc, figsize=(4.2 * nc, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[2.6, 1], hspace=0.05),
                            squeeze=False)
    cc = 0.5 * (edges[1:] + edges[:-1]); wd = np.diff(edges)
    for j, c in enumerate(cut_values):
        m, o, d = (x[x.flash_pe > c] for x in (mc, off, on))
        dm = m.cat.isin(DIRT).to_numpy()
        hd = np.histogram(m.nu_z[dm], edges)[0] * sc_mc; hr = np.histogram(m.nu_z[~dm], edges)[0] * sc_mc
        ho = np.histogram(o.nu_z, edges)[0] * sc_off; n = np.histogram(d.nu_z, edges)[0].astype(float)
        hm_raw = np.histogram(m.nu_z, edges)[0]; ho_raw = np.histogram(o.nu_z, edges)[0]
        p = hd + hr + ho; v = n + hm_raw * sc_mc ** 2 + ho_raw * sc_off ** 2
        a, r = axs[0, j], axs[1, j]
        a.bar(edges[:-1], hr, width=wd, align="edge", color="#eda100", edgecolor="white", lw=0.3, label="MC, not dirt")
        a.bar(edges[:-1], hd, width=wd, bottom=hr, align="edge", color="#e87ba4", edgecolor="#8a1d4f", lw=0.6, hatch="//", label="dirt (outside FV)")
        a.bar(edges[:-1], ho, width=wd, bottom=hr + hd, align="edge", color="#a3a29d", edgecolor="white", lw=0.3, label="off-beam data")
        a.errorbar(cc, n, yerr=np.sqrt(n), xerr=wd / 2, fmt="o", color="k", ms=3, label="on-beam data")
        a.set_ylim(0, 1.25 * max(p.max(), (n + np.sqrt(n)).max(), 1))
        c2, nd = chi2(n, p, v)
        a.set_title("PE > %g: data/pred %.3f\nχ²/ndf %.0f/%d, dirt %.0f%% of pred." % (c, n.sum() / max(p.sum(), 1e-9), c2, nd,
                    100 * hd.sum() / max(p.sum(), 1e-9)), fontsize=fs(10), loc="left")
        ok = p > 0
        r.errorbar(cc[ok], n[ok] / p[ok], yerr=np.sqrt(v[ok]) / p[ok], fmt="o", color="k", ms=3)
        r.axhline(1, color="k", lw=1); r.set_ylim(0.6, 1.4); r.set_xlabel("reco vertex z [cm]")
        if j == 0:
            a.set_ylabel("candidates / bin"); r.set_ylabel("data / pred.")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=4, frameon=False, fontsize=fs(11), bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(title, fontsize=fs(13))
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def hists(mc, on, off, sc_mc, sc_off, c):
    """front z: data, prediction, variance, dirt part; and the range counts (data, prediction, variance)"""
    m, o, d = (x[x.flash_pe > c] for x in (mc, off, on))
    zm, zo, zd = m.nu_z.to_numpy(), o.nu_z.to_numpy(), d.nu_z.to_numpy()
    hm = np.histogram(zm, FRONT)[0]; ho = np.histogram(zo, FRONT)[0]; n = np.histogram(zd, FRONT)[0].astype(float)
    p = hm * sc_mc + ho * sc_off; v = n + hm * sc_mc ** 2 + ho * sc_off ** 2
    dirt = np.histogram(zm[m.cat.isin(DIRT).to_numpy()], FRONT)[0] * sc_mc
    rng = {}
    for a, b in RANGES:
        km = ((zm >= a) & (zm < b)).sum(); ko = ((zo >= a) & (zo < b)).sum(); kd = ((zd >= a) & (zd < b)).sum()
        rng["%d-%d" % (a, b)] = (float(kd), km * sc_mc + ko * sc_off, kd + km * sc_mc ** 2 + ko * sc_off ** 2)
    return n, p, v, dirt, rng, m.cat.isin(DIRT).sum()


def chi2(n, p, v, shape=False):
    if shape:
        k = n.sum() / max(p.sum(), 1e-9); p = p * k; v = n + (v - n) * k ** 2
    ok = p > 0
    return float(np.sum(((n - p) ** 2 / np.maximum(v, 1e-9))[ok])), int(ok.sum()) - (1 if shape else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", nargs="+", required=True)
    ap.add_argument("--onbeam", nargs="+", required=True)
    ap.add_argument("--offbeam", nargs="+", required=True)
    ap.add_argument("--cuts", nargs="+", type=float, default=[0, 500, 1000, 2000, 3000, 5000, 7000, 10000, 15000])
    ap.add_argument("--grid-cuts", nargs="+", type=float, help="the cuts drawn in the vertex z grids (default: --cuts)")
    ap.add_argument("-o", "--outdir", default="frontz_pecut")
    ap.add_argument("-j", "--nproc", type=int)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    mc, _, pot_mc = load_mc(dfio.expand_inputs(args.mc), None, nproc=args.nproc)
    on, pot_on, _ = load_data(args.onbeam, args.nproc, uboone_bdt=False)
    off, _, gates_off = load_data(args.offbeam, args.nproc, uboone_bdt=False)
    sc_mc, sc_off, norm = normalisation(mc, on, off, pot_mc, pot_on, gates_off)
    mc, on, off = (x[cuts.passes(x, cuts.PRESELECTION)] for x in (mc, on, off))
    rows, out = [], dict(norm=norm, sc_mc=sc_mc, sc_off=sc_off, front_edges=FRONT.tolist(), cuts={})
    ndirt0 = None
    for c in args.cuts:
        n, p, v, dirt, rng, ndirt = hists(mc, on, off, sc_mc, sc_off, c)
        ndirt0 = ndirt if ndirt0 is None else ndirt0
        c2, nd = chi2(n, p, v); c2s, nds = chi2(n, p, v, shape=True)
        r = {k: (a / b, np.sqrt(vv) / b) for k, (a, b, vv) in rng.items()}
        R = r["10-25"][0] / r["60-250"][0]; Re = R * np.hypot(r["10-25"][1] / r["10-25"][0], r["60-250"][1] / r["60-250"][0])
        rows.append(dict(cut=c, chi2=c2, ndf=nd, p=stats.chi2.sf(c2, nd), chi2_shape=c2s, ndf_shape=nds,
                         p_shape=stats.chi2.sf(c2s, nds), ratios=r, R=R, R_err=Re, dirt_kept=ndirt / max(ndirt0, 1),
                         n_front=float(n.sum()), dirt_share_front=float(dirt.sum() / max(p.sum(), 1e-9))))
        out["cuts"][str(c)] = dict(data=n.tolist(), pred=p.tolist(), var=v.tolist(), dirt=dirt.tolist(),
                                   ranges={k: list(map(float, x)) for k, x in rng.items()})
    json.dump(dict(out, summary=rows), open(os.path.join(args.outdir, "frontz_pecut.json"), "w"), default=float)

    cs = np.array([r["cut"] for r in rows]); xs = np.where(cs > 0, cs, 200.0)   # the no-cut point drawn at 200 PE
    fig, axs = plt.subplots(1, 3, figsize=(25, 7))
    a = axs[0]
    a.plot(xs, [r["chi2"] / r["ndf"] for r in rows], "o-", color="#2a78d6", label="POT normalisation")
    a.plot(xs, [r["chi2_shape"] / r["ndf_shape"] for r in rows], "s--", color="#eb6834", label="shape only")
    a.axhline(1, color="k", lw=1); a.set_xscale("log"); a.set_xlabel("cut: matched flash PE > (no cut at 200)")
    a.set_ylabel("front z: χ² / ndf"); a.legend(fontsize=fs(11)); a.set_title("front 50 cm of the FV, 20 bins", loc="left", fontsize=fs(12))
    a = axs[1]
    for (k, col), off_ in zip((("10-25", "#d0021b"), ("25-40", "#eda100"), ("40-60", "#1baf7a"), ("60-250", "#6b6a66")), (0.94, 0.98, 1.02, 1.06)):
        a.errorbar(xs * off_, [r["ratios"][k][0] for r in rows], yerr=[r["ratios"][k][1] for r in rows], fmt="o-", color=col,
                   label="z %s cm" % k, ms=5)
    a.axhline(1, color="k", lw=1); a.set_xscale("log"); a.set_xlabel("cut: matched flash PE > (no cut at 200)")
    a.set_ylabel("data / prediction"); a.legend(fontsize=fs(11))
    a2 = a.twinx(); a2.plot(xs, [100 * r["dirt_kept"] for r in rows], ":", color="#8a1d4f"); a2.set_ylabel("dirt kept [%] (dotted)", color="#8a1d4f")
    a.set_title("data / prediction by z range (R in the printout)", loc="left", fontsize=fs(12))
    a = axs[2]
    cc = 0.5 * (FRONT[1:] + FRONT[:-1])
    for i, (r, col) in enumerate(zip([rows[0], rows[len(rows) // 2], rows[-1]], ("#6b6a66", "#2a78d6", "#d0021b"))):
        h = out["cuts"][str(r["cut"])]; n, p, v = (np.array(h[k]) for k in ("data", "pred", "var"))
        a.errorbar(cc + (i - 1) * 0.5, n / p, yerr=np.sqrt(v) / p, fmt="o", color=col, ms=4,
                   label="PE > %g: χ²/ndf %.0f/%d" % (r["cut"], r["chi2"], r["ndf"]))
    a.axhline(1, color="k", lw=1); a.set_ylim(0.5, 1.5); a.set_xlabel("reco vertex z [cm]"); a.set_ylabel("data / prediction")
    a.legend(fontsize=fs(11)); a.set_title("front z, data / prediction", loc="left", fontsize=fs(12))
    fig.suptitle("Preselection + flash PE cut: front-of-detector agreement (%s)" % norm, fontsize=fs(11))
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "frontz_pecut.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)
    grid = args.grid_cuts or args.cuts
    z_grid(mc, on, off, sc_mc, sc_off, grid, FRONT, "Preselection + flash PE cut: reco vertex z, front 50 cm of the FV",
           os.path.join(args.outdir, "nu_z_front_by_pecut.png"))
    z_grid(mc, on, off, sc_mc, sc_off, grid, FULL, "Preselection + flash PE cut: reco vertex z",
           os.path.join(args.outdir, "nu_z_by_pecut.png"))

    print(norm)
    print("%8s %7s %16s %16s %8s %8s %8s %8s %14s %6s" % ("PE cut", "front N", "chi2/ndf (p)", "shape (p)", "10-25", "25-40",
                                                         "40-60", "60-250", "R", "dirt"))
    for r in rows:
        q = r["ratios"]
        print("%8g %7d %8.1f/%d (%.2g) %7.1f/%d (%.2g) %8.3f %8.3f %8.3f %8.3f %7.3f±%.3f %5.0f%%" % (
            r["cut"], r["n_front"], r["chi2"], r["ndf"], r["p"], r["chi2_shape"], r["ndf_shape"], r["p_shape"], q["10-25"][0],
            q["25-40"][0], q["40-60"][0], q["60-250"][0], r["R"], r["R_err"], 100 * r["dirt_kept"]))
    print("wrote frontz_pecut.png and frontz_pecut.json (binned counts only) to %s" % args.outdir)


if __name__ == "__main__":
    main()
