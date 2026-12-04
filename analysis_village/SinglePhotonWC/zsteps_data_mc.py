#!/usr/bin/env python3
"""The reco vertex z, data against the prediction, at each step towards the preselection (and one beyond):

  1 all Wire-Cell candidates
  2 + a reconstructed vertex (has_vertex)
  3 + the vertex inside the FV in x and y (walls and cathode inset), no z cut
  4 + the vertex inside the FV in z as well: the preselection
  5 preselection + Wire-Cell's cosmic tag passed (cosmict_flag == 0: its generic neutrino selection; not in our
    preselection)
  6 preselection + the selection's back-traced cut (shw1_back_dist > BACK_DIST_MIN; no shower axis fails)
  7 the same, keeping the candidates without a shower axis

zsteps_full.png: the whole z range (-50 to 550 cm, 25 cm bins); zsteps_front.png: the front, z 0-60 cm (3 cm bins,
so the FV edge at FV_INSET is visible). Each column is one step: the prediction stacked (dirt = outside FV, the
cosmic / unmatched MC, the rest of the MC, off-beam data) against the on-beam data, and data / prediction below; the
title gives data / prediction, chi2 / ndf (statistical uncertainties) and the dirt and off-beam shares.
zsteps.json: the binned counts (shareable).

usage: python zsteps_data_mc.py --mc $MCDIR --onbeam $ONBEAMDIR --offbeam $OFFBEAMDIR [-o zsteps]
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis_village.SinglePhotonWC import cuts, dfio  # noqa: E402
from analysis_village.SinglePhotonWC.cutflow import load as load_mc  # noqa: E402
from analysis_village.SinglePhotonWC.plot_data_mc import load_data, normalisation  # noqa: E402
from analysis_village.SinglePhotonWC.plot_selection import fs  # noqa: E402

plt.style.use(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dune.mplstyle"))

DIRT = [8, 11, 12]
COSMIC = [9]
FULL = np.arange(-50, 551, 25)
FRONT = np.arange(0, 60.1, 3)


def xy_in_fv(d):
    """vertex at least FV_INSET from the x and y walls and CATHODE_INSET from the cathode (z not tested)"""
    b = cuts.ACTIVE_VOLUME
    dx = np.minimum(d.nu_x - b["x"][0], b["x"][1] - d.nu_x); dy = np.minimum(d.nu_y - b["y"][0], b["y"][1] - d.nu_y)
    return (np.minimum(dx, dy) >= cuts.FV_INSET) & (d.nu_x.abs() >= cuts.CATHODE_INSET)


STEPS = [
    ("1 all candidates", lambda d: d.wc_valid == 1),
    ("2 + a vertex", lambda d: (d.wc_valid == 1) & (d.has_vertex == 1)),
    ("3 + x, y in the FV", lambda d: (d.wc_valid == 1) & (d.has_vertex == 1) & xy_in_fv(d)),
    ("4 + z in the FV = presel.", lambda d: cuts.passes(d, cuts.PRESELECTION)),
    ("5 presel. + WC cosmic tag", lambda d: cuts.passes(d, cuts.PRESELECTION) & (d.cosmict_flag == 0)),
    # the selection's back-traced cut moved up: as in the selection (no shower axis: fails), and keeping the
    # candidates without a shower axis
    ("6 presel. + back-traced", lambda d: cuts.passes(d, cuts.PRESELECTION) & (d.shw1_back_dist > cuts.BACK_DIST_MIN)),
    ("7 presel. + back-traced\n(no shower kept)", lambda d: cuts.passes(d, cuts.PRESELECTION)
     & ~(d.shw1_back_dist <= cuts.BACK_DIST_MIN)),
]


def counts(mc, on, off, sc_mc, sc_off, edges, clip):
    """clip: vertices outside the range go into the end bins (else they are not counted)"""
    z = lambda d: np.clip(d.nu_z.to_numpy(float), edges[0], edges[-1] - 1e-6) if clip else d.nu_z.to_numpy(float)
    zm = z(mc)
    dirt = mc.cat.isin(DIRT).to_numpy(); cos = mc.cat.isin(COSMIC).to_numpy()
    h = dict(dirt=np.histogram(zm[dirt], edges)[0] * sc_mc, cosmic=np.histogram(zm[cos], edges)[0] * sc_mc,
             rest=np.histogram(zm[~dirt & ~cos], edges)[0] * sc_mc, off=np.histogram(z(off), edges)[0] * sc_off,
             data=np.histogram(z(on), edges)[0].astype(float))
    h["pred"] = h["dirt"] + h["cosmic"] + h["rest"] + h["off"]
    h["var"] = h["data"] + np.histogram(zm, edges)[0] * sc_mc ** 2 + np.histogram(z(off), edges)[0] * sc_off ** 2
    return h


def grid(H, edges, title, path):
    nc = len(H)
    fig, axs = plt.subplots(2, nc, figsize=(4.6 * nc, 7.8), sharex=True, gridspec_kw=dict(height_ratios=[2.6, 1], hspace=0.05),
                            squeeze=False)
    cc = 0.5 * (edges[1:] + edges[:-1]); wd = np.diff(edges)
    for j, (name, h) in enumerate(H.items()):
        a, r = axs[0, j], axs[1, j]
        base = np.zeros(len(cc))
        for k, col, lab, hatch in (("rest", "#eda100", "MC: not dirt, not cosmic", None), ("cosmic", "#7f5bd5", "MC: cosmic / unmatched", None),
                                   ("dirt", "#e87ba4", "MC: dirt (outside FV)", "//"), ("off", "#a3a29d", "off-beam data", None)):
            a.bar(edges[:-1], h[k], width=wd, bottom=base, align="edge", color=col, edgecolor="#8a1d4f" if hatch else "white",
                  lw=0.5, hatch=hatch, label=lab)
            base = base + h[k]
        n, p, v = h["data"], h["pred"], h["var"]
        a.errorbar(cc, n, yerr=np.sqrt(n), xerr=wd / 2, fmt="o", color="k", ms=3, label="on-beam data")
        a.set_ylim(0, 1.2 * max(p.max(), (n + np.sqrt(n)).max(), 1))
        ok = p > 0
        c2 = float(np.sum(((n - p) ** 2 / np.maximum(v, 1e-9))[ok]))
        a.set_title("%s\ndata/pred %.3f, χ²/ndf %.0f/%d\ndirt %.0f%%, off-beam %.0f%% of pred." % (
            name, n.sum() / max(p.sum(), 1e-9), c2, ok.sum(), 100 * h["dirt"].sum() / max(p.sum(), 1e-9),
            100 * h["off"].sum() / max(p.sum(), 1e-9)), loc="left", fontsize=fs(10))
        r.errorbar(cc[ok], n[ok] / p[ok], yerr=np.sqrt(v[ok]) / p[ok], fmt="o", color="k", ms=3)
        r.axhline(1, color="k", lw=1); r.set_ylim(0.5, 1.5); r.set_xlabel("reco vertex z [cm]")
        for x in (cuts.FV_INSET, cuts.ACTIVE_VOLUME["z"][1] - cuts.FV_INSET):
            if edges[0] < x < edges[-1]:
                for ax in (a, r):
                    ax.axvline(x, color="#d0021b", ls=":", lw=1)
        if j == 0:
            a.set_ylabel("candidates / bin"); r.set_ylabel("data / pred.")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=5, frameon=False, fontsize=fs(11), bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(title, fontsize=fs(13), y=1.07)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", nargs="+", required=True)
    ap.add_argument("--onbeam", nargs="+", required=True)
    ap.add_argument("--offbeam", nargs="+", required=True)
    ap.add_argument("-o", "--outdir", default="zsteps")
    ap.add_argument("-j", "--nproc", type=int)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    mc, _, pot_mc = load_mc(dfio.expand_inputs(args.mc), None, nproc=args.nproc)
    on, pot_on, _ = load_data(args.onbeam, args.nproc, uboone_bdt=False)
    off, _, gates_off = load_data(args.offbeam, args.nproc, uboone_bdt=False)
    sc_mc, sc_off, norm = normalisation(mc, on, off, pot_mc, pot_on, gates_off)
    out = dict(norm=norm, sc_mc=sc_mc, sc_off=sc_off)
    for tag, edges, lab, clip in (("full", FULL, "whole z range (outside it: the end bins)", True), ("front", FRONT, "front, z 0-60 cm", False)):
        H = {name: counts(mc[f(mc).to_numpy()], on[f(on).to_numpy()], off[f(off).to_numpy()], sc_mc, sc_off, edges, clip)
             for name, f in STEPS}
        grid(H, edges, "Reco vertex z at each step to the preselection, %s; dotted: the FV in z" % lab,
             os.path.join(args.outdir, "zsteps_%s.png" % tag))
        out[tag] = dict(edges=edges.tolist(), steps={k: {kk: vv.tolist() for kk, vv in h.items()} for k, h in H.items()})
        print("\n== %s" % lab)
        for name, h in H.items():
            n, p = h["data"], h["pred"]
            print("  %-40s data %7d pred %9.1f data/pred %.3f  dirt %4.1f%%  cosmic MC %4.1f%%  off-beam %4.1f%%" % (
                name.replace("\n", " "), n.sum(), p.sum(), n.sum() / max(p.sum(), 1e-9), 100 * h["dirt"].sum() / p.sum(),
                100 * h["cosmic"].sum() / p.sum(), 100 * h["off"].sum() / p.sum()))
    json.dump(out, open(os.path.join(args.outdir, "zsteps.json"), "w"))
    print(norm)
    print("wrote zsteps_full.png, zsteps_front.png and zsteps.json (binned counts only) to %s" % args.outdir)


if __name__ == "__main__":
    main()
