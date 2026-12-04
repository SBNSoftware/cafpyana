#!/usr/bin/env python3
"""Data / MC comparisons of the Wire-Cell matched flash (flash_pe, flash_time_us of the candidate's flash, and
nu_n_flashes_in_window), with the MC PE scale and flash-time offset that best match the data, before a flash cut.

For each stage (cuts.PRESELECTION, or the full --chain):
  flash_pe.png    the log10(PE) distribution: nominal, MC PE x the fitted scale s, data / prediction of both
  flash_time.png  the flash time: nominal, MC times + the fitted offset dt
  flash_scan.png  chi2 against s and dt; data / prediction of N(PE > c) against the cut c, nominal and scaled
The prediction is the MC (by truth group, scaled to the on-beam POT) plus the off-beam data (scaled to the on-beam
spills, as plot_data_mc.py); the off-beam PE and times are data and are not scaled. The fits use the statistical
uncertainty of the data, the MC and the off-beam (POT normalisation; --shape: the prediction scaled to the data in
the fitted range, for the shape alone). flash_hists.json: the counts in fine bins of log10(PE) and of the time, per
sample and MC group (binned counts only, so it can be shared).

usage: python plot_flash_data_mc.py --mc <dir> --onbeam <dir> --offbeam <dir> [--stages presel final] [--shape]
       [-o flash_plots/]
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
from analysis_village.SinglePhotonWC.plot_data_mc import (load_data, normalisation, ENERGY_GROUPS, OTHER_COLOR,  # noqa: E402
                                                          OFFBEAM_COLOR)
from analysis_village.SinglePhotonWC.plot_selection import fs  # noqa: E402

plt.style.use(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dune.mplstyle"))

LOGPE_FINE = np.arange(1.0, 6.0001, 0.01)      # log10(PE), fine bins for the scans and the json
T_FINE = np.arange(-2.0, 6.0001, 0.01)         # us
LOGPE_FIT = (3.0, 5.0)                          # log10(PE) range of the scale fit (1000 to 100000 PE)
LOGPE_BINS = np.arange(2.0, 5.61, 0.2)          # the plots: 18 bins
T_BINS = np.arange(-0.5, 4.51, 0.25)            # 20 bins
SCALES = np.round(np.arange(0.40, 1.301, 0.01), 3)
OFFSETS = np.round(np.arange(-1.0, 2.001, 0.02), 3)
CUTS = [500, 1000, 2000, 3000, 5000, 7000, 10000, 15000]


def groups_of(m):
    """[(label, colour, mask)] of the MC candidates by the slide groups."""
    out = []
    for lab, cats, col in ENERGY_GROUPS:
        out.append((lab, OTHER_COLOR if col == OFFBEAM_COLOR else col, m.cat.isin(cats).to_numpy()))
    return out


def chi2(n, p, var):
    ok = (p > 0) | (n > 0)
    return float(np.sum(((n - p) ** 2 / np.maximum(var, 1e-9))[ok])), int(ok.sum())


class Sample:
    """The flash variables of one stage: MC (with groups), off-beam, on-beam, and the weights."""

    def __init__(self, m, o, d, sc_mc, sc_off):
        self.m, self.o, self.d, self.sc_mc, self.sc_off = m, o, d, sc_mc, sc_off
        self.g = groups_of(m)
        self.lpe = {k: np.log10(np.clip(x.flash_pe.to_numpy(float), 1e-3, None)) for k, x in (("mc", m), ("off", o), ("on", d))}
        self.t = {k: x.flash_time_us.to_numpy(float) for k, x in (("mc", m), ("off", o), ("on", d))}

    def pe_hists(self, bins, s=1.0):
        """data, prediction, its variance and the MC group counts in bins of log10(PE), MC PE x s"""
        x = self.lpe["mc"] + np.log10(s)
        mcg = [(lab, col, np.histogram(x[k], bins)[0] * self.sc_mc) for lab, col, k in self.g]
        hm = np.histogram(x, bins)[0]; ho = np.histogram(self.lpe["off"], bins)[0]; n = np.histogram(self.lpe["on"], bins)[0]
        p = sum(h for _, _, h in mcg) + ho * self.sc_off
        return n.astype(float), p, n + hm * self.sc_mc ** 2 + ho * self.sc_off ** 2, mcg, ho * self.sc_off

    def t_hists(self, bins, dt=0.0):
        x = self.t["mc"] + dt
        mcg = [(lab, col, np.histogram(x[k], bins)[0] * self.sc_mc) for lab, col, k in self.g]
        hm = np.histogram(x, bins)[0]; ho = np.histogram(self.t["off"], bins)[0]; n = np.histogram(self.t["on"], bins)[0]
        p = sum(h for _, _, h in mcg) + ho * self.sc_off
        return n.astype(float), p, n + hm * self.sc_mc ** 2 + ho * self.sc_off ** 2, mcg, ho * self.sc_off

    def above(self, c, s=1.0):
        """data, prediction, variance of N(PE > c), MC PE x s"""
        lc = np.log10(c)
        nm = (self.lpe["mc"] + np.log10(s) > lc).sum(); no = (self.lpe["off"] > lc).sum(); n = (self.lpe["on"] > lc).sum()
        return n, nm * self.sc_mc + no * self.sc_off, n + nm * self.sc_mc ** 2 + no * self.sc_off ** 2


def scan(S, shape):
    fit = (LOGPE_BINS[:-1] >= LOGPE_FIT[0]) & (LOGPE_BINS[1:] <= LOGPE_FIT[1])
    cs = []
    for s in SCALES:
        n, p, v, _, _ = S.pe_hists(LOGPE_BINS, s)
        n, p, v = n[fit], p[fit], v[fit]
        if shape:
            k = n.sum() / max(p.sum(), 1e-9); p, v = p * k, n + (v - n) * k ** 2
        cs.append(chi2(n, p, v)[0])
    cs = np.array(cs)
    ct = []
    tfit = (T_BINS[:-1] >= -0.5) & (T_BINS[1:] <= 4.5)
    for dt in OFFSETS:
        n, p, v, _, _ = S.t_hists(T_BINS, dt)
        n, p, v = n[tfit], p[tfit], v[tfit]
        if shape:
            k = n.sum() / max(p.sum(), 1e-9); p, v = p * k, n + (v - n) * k ** 2
        ct.append(chi2(n, p, v)[0])
    ct = np.array(ct)

    def best(x, c):
        i = int(np.argmin(c)); inside = x[c <= c[i] + 1]
        return x[i], c[i], inside.min(), inside.max()
    return cs, ct, best(SCALES, cs), best(OFFSETS, ct)


def stack_panel(a, edges, mcg, off, n, title, xlabel=None):
    base = np.zeros(len(edges) - 1)
    for lab, col, h in mcg:
        a.bar(edges[:-1], h, width=np.diff(edges), bottom=base, align="edge", color=col, edgecolor="white", lw=0.4, label=lab)
        base = base + h
    a.bar(edges[:-1], off, width=np.diff(edges), bottom=base, align="edge", color=OFFBEAM_COLOR, edgecolor="white", lw=0.4,
          label="off-beam data")
    c = 0.5 * (edges[1:] + edges[:-1])
    a.errorbar(c, n, yerr=np.sqrt(n), xerr=np.diff(edges) / 2, fmt="o", color="k", ms=4, label="on-beam data")
    a.set_ylim(0, 1.2 * max((base + off).max(), (n + np.sqrt(n)).max(), 1))
    a.set_ylabel("candidates / bin")
    a.set_title(title, loc="left", fontsize=fs(12))
    if xlabel:
        a.set_xlabel(xlabel)


def three_panel(edges, nom, alt, alt_label, xlabel, title, path):
    fig, axs = plt.subplots(3, 1, figsize=(13, 12), sharex=True, gridspec_kw=dict(height_ratios=[3, 3, 1.5], hspace=0.08))
    for a, (n, p, v, mcg, off), lab in zip(axs[:2], (nom, alt), ("nominal", alt_label)):
        c2, nb = chi2(n, p, v)
        stack_panel(a, edges, mcg, off, n, "%s: data / pred. %.3f, χ²/ndf %.0f / %d" % (lab, n.sum() / max(p.sum(), 1e-9), c2, nb))
    h, l = axs[0].get_legend_handles_labels()
    axs[0].legend(h[::-1], l[::-1], fontsize=fs(10), loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    c = 0.5 * (edges[1:] + edges[:-1])
    for (n, p, v, _, _), col, lab, off in ((nom, "#6b6a66", "nominal", -0.12), (alt, "#2a78d6", alt_label, 0.12)):
        ok = p > 0
        axs[2].errorbar(c[ok] + off * np.diff(edges)[ok], n[ok] / p[ok], yerr=np.sqrt(v[ok]) / p[ok], fmt="o", ms=4, color=col, label=lab)
    axs[2].axhline(1, color="k", lw=1); axs[2].set_ylim(0, 2); axs[2].set_ylabel("data / pred."); axs[2].legend(fontsize=fs(9))
    axs[2].set_xlabel(xlabel)
    fig.suptitle(title, fontsize=fs(13))
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def stage_plots(S, stage, title, out, shape):
    cs, ct, (s, c2s, slo, shi), (dt, c2t, tlo, thi) = scan(S, shape)
    three_panel(LOGPE_BINS, S.pe_hists(LOGPE_BINS), S.pe_hists(LOGPE_BINS, s), "MC PE × %.2f" % s,
                "log10(PE) of the matched flash", "%s — Wire-Cell matched flash PE (fit of s over %g–%g PE%s)"
                % (title, 10 ** LOGPE_FIT[0], 10 ** LOGPE_FIT[1], ", shape only" if shape else ""),
                os.path.join(out, "%s_flash_pe.png" % stage))
    three_panel(T_BINS, S.t_hists(T_BINS), S.t_hists(T_BINS, dt), "MC time %+.2f µs" % dt, "matched flash time [µs]",
                "%s — Wire-Cell matched flash time" % title, os.path.join(out, "%s_flash_time.png" % stage))
    fig, axs = plt.subplots(1, 3, figsize=(24, 6.5))
    axs[0].plot(SCALES, cs - cs.min(), color="#2a78d6"); axs[0].axvline(s, ls="--", color="#2a78d6")
    axs[0].axvline(0.66, ls=":", color="#6b6a66", label="GUMP's Pandora-flash value 0.66 (for reference)")
    axs[0].set_xlabel("MC PE scale s"); axs[0].set_ylabel("Δχ²"); axs[0].set_ylim(0, max(25, 0))
    axs[0].set_title("s = %.2f (%.2f–%.2f), χ² %.0f" % (s, slo, shi, c2s), loc="left", fontsize=fs(12)); axs[0].legend(fontsize=fs(9))
    axs[1].plot(OFFSETS, ct - ct.min(), color="#eb6834"); axs[1].axvline(dt, ls="--", color="#eb6834")
    axs[1].set_xlabel("MC flash-time offset [µs]"); axs[1].set_ylabel("Δχ²"); axs[1].set_ylim(0, 25)
    axs[1].set_title("dt = %+.2f µs (%+.2f to %+.2f), χ² %.0f" % (dt, tlo, thi, c2t), loc="left", fontsize=fs(12))
    for sc, col, lab, off in ((1.0, "#6b6a66", "nominal", 0.97), (s, "#2a78d6", "MC PE × %.2f" % s, 1.03)):
        r, e = [], []
        for c in CUTS:
            n, p, v = S.above(c, sc); r.append(n / max(p, 1e-9)); e.append(np.sqrt(v) / max(p, 1e-9))
        axs[2].errorbar(np.array(CUTS) * off, r, yerr=e, fmt="o-", color=col, label=lab, ms=5)
    axs[2].set_xscale("log"); axs[2].axhline(1, color="k", lw=1)
    axs[2].set_xlabel("cut: matched flash PE >"); axs[2].set_ylabel("data / pred. of the candidates kept")
    axs[2].set_title("candidates above a PE cut", loc="left", fontsize=fs(12)); axs[2].legend(fontsize=fs(10))
    fig.suptitle("%s — flash scans%s" % (title, " (shape only)" if shape else ""), fontsize=fs(13))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "%s_flash_scan.png" % stage), dpi=110, bbox_inches="tight")
    plt.close(fig)
    rows = []
    for c in CUTS:
        n0, p0, v0 = S.above(c); n1, p1, v1 = S.above(c, s)
        rows.append((c, n0, p0, n0 / max(p0, 1e-9), np.sqrt(v0) / max(p0, 1e-9), p1, n1 / max(p1, 1e-9)))
    return dict(scale=s, scale_range=[slo, shi], chi2_scale=c2s, chi2_nominal_pe=float(cs[np.argmin(abs(SCALES - 1))]),
                offset=dt, offset_range=[tlo, thi], chi2_offset=c2t, chi2_nominal_t=float(ct[np.argmin(abs(OFFSETS))]), cuts=rows)


def fine(S):
    def h(x, b, w=1.0):
        return (np.histogram(x, b)[0] * w).tolist()
    return dict(
        logpe_edges=LOGPE_FINE.tolist(), t_edges=T_FINE.tolist(), sc_mc=S.sc_mc, sc_off=S.sc_off,
        logpe=dict(on=h(S.lpe["on"], LOGPE_FINE), off_raw=h(S.lpe["off"], LOGPE_FINE),
                   mc_raw={lab: h(S.lpe["mc"][k], LOGPE_FINE) for lab, _, k in S.g}),
        t=dict(on=h(S.t["on"], T_FINE), off_raw=h(S.t["off"], T_FINE), mc_raw={lab: h(S.t["mc"][k], T_FINE) for lab, _, k in S.g}),
        n_flashes_in_window={k: np.bincount(np.clip(x.nu_n_flashes_in_window.fillna(-1).astype(int) + 1, 0, 11), minlength=12).tolist()
                             for k, x in (("mc_raw", S.m), ("off_raw", S.o), ("on", S.d))})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", nargs="+", required=True)
    ap.add_argument("--onbeam", nargs="+", required=True)
    ap.add_argument("--offbeam", nargs="+", required=True)
    ap.add_argument("--stages", nargs="+", default=["presel"], choices=["presel", "final"])
    ap.add_argument("--chain", default=cuts.DEFAULT_CHAIN, choices=list(cuts.CHAINS))
    ap.add_argument("--shape", action="store_true", help="fit the shapes only (prediction scaled to the data)")
    ap.add_argument("-o", "--outdir", default="flash_plots")
    ap.add_argument("-j", "--nproc", type=int)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    mc, _, pot_mc = load_mc(dfio.expand_inputs(args.mc), None, nproc=args.nproc)
    on, pot_on, _ = load_data(args.onbeam, args.nproc, uboone_bdt=False)
    off, _, gates_off = load_data(args.offbeam, args.nproc, uboone_bdt=False)
    sc_mc, sc_off, norm = normalisation(mc, on, off, pot_mc, pot_on, gates_off)
    stages = {"presel": (cuts.PRESELECTION, "Preselection"), "final": (cuts.CHAINS[args.chain], "Full selection")}
    res, js = {}, dict(norm=norm)
    for st in args.stages:
        chain, title = stages[st]
        S = Sample(*(x[cuts.passes(x, chain)] for x in (mc, off, on)), sc_mc, sc_off)
        res[st] = stage_plots(S, st, title, args.outdir, args.shape)
        js[st] = dict(fit=res[st], **fine(S))
    json.dump(js, open(os.path.join(args.outdir, "flash_hists.json"), "w"), default=float)
    print(norm)
    for st, r in res.items():
        print("\n== %s: MC PE scale s = %.2f (Δχ² = 1: %.2f-%.2f), χ² %.1f (nominal %.1f); MC time offset %+.2f us (%+.2f to %+.2f), χ² %.1f (nominal %.1f)"
              % (st, r["scale"], *r["scale_range"], r["chi2_scale"], r["chi2_nominal_pe"], r["offset"], *r["offset_range"],
                 r["chi2_offset"], r["chi2_nominal_t"]))
        print("   %8s %8s %9s %12s %10s %10s" % ("PE cut", "data", "pred.", "data/pred.", "pred.(s)", "d/p (s)"))
        for c, n0, p0, r0, e0, p1, r1 in r["cuts"]:
            print("   %8d %8d %9.1f %6.3f±%.3f %10.1f %10.3f" % (c, n0, p0, r0, e0, p1, r1))
    print("wrote the plots and flash_hists.json (binned counts only) to %s" % args.outdir)


if __name__ == "__main__":
    main()
