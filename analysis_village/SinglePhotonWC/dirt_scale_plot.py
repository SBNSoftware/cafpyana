#!/usr/bin/env python3
"""The dirt ("outside FV": interactions with the true vertex outside the AV, mostly upstream) contribution to
data / MC plots, and the agreement when it is scaled. Reads chi2_bins.json from plot_data_mc.py.

For each chosen plot: the nominal stack with the dirt group drawn on its own, the stack with dirt x k and
everything else x N, and the data / prediction ratios of both. k and N are fitted to that plot (chi2 with the
covariance of plot_data_mc at the nominal prediction), or fixed with --k / --norm. The titles
give chi2 / ndf and p for: nominal, N only, k (and N).

usage: python dirt_scale_plot.py data_mc_plots/chi2_bins.json [--plots presel:nu_z_front presel:nu_z ...]
       [--k K] [--norm N] [--stat-only] [-o dirt_scale/]
--plots default: every presel nu_z* plot. --k / --norm fix the values instead of fitting (e.g. one k for all).
"""

import argparse
import json
import os

import numpy as np
from scipy import optimize, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIRT = "outside FV"


def model(e, k, N):
    """per-bin prediction with dirt x k, the rest x N; the nominal prediction; the dirt part"""
    g = {x["label"]: np.array(x["counts"]) for x in e["groups"]}
    dirt = g.get(DIRT, 0 * next(iter(g.values())))
    nom = sum(g.values())
    return N * (nom - dirt) + k * dirt, nom, dirt


def chi2(e, k, N, stat_only=False):
    # the covariance stays at the nominal prediction: scaling it with the fitted one lets the fit lower the chi2
    # by inflating the prediction and so its own uncertainty (Peelle's pertinent puzzle)
    n = np.array(e["data"]); p, nom, _ = model(e, k, N)
    C = np.diag(np.array(e["mcstat"]))
    if not stat_only:
        C = C + np.array(e["cov_fx"]) + np.array(e["cov_det"])
    C = C + np.diag(np.maximum(n, 0))
    ok = p > 0
    d = (n - p)[ok]
    return float(d @ np.linalg.pinv(C[np.ix_(ok, ok)]) @ d), int(ok.sum())


def fit(e, stat_only, fix_k=None, fix_n=None):
    free = [i for i, v in enumerate((fix_k, fix_n)) if v is None]
    start = np.array([0.6, 1.0])

    def f(v):
        x = start.copy(); x[free] = v
        k = fix_k if fix_k is not None else x[0]; N = fix_n if fix_n is not None else x[1]
        return chi2(e, k, N, stat_only)[0]
    if not free:
        return fix_k, fix_n, f([])
    res = optimize.minimize(f, start[free], method="Nelder-Mead")
    x = start.copy(); x[free] = res.x
    return (fix_k if fix_k is not None else x[0]), (fix_n if fix_n is not None else x[1]), res.fun


def p_of(c2, ndf):
    return stats.chi2.sf(c2, ndf) if ndf > 0 else np.nan


def plot(e, args, out):
    c0, nb = chi2(e, 1, 1, args.stat_only)
    _, Nn, cn = fit(e, args.stat_only, fix_k=1.0)
    k, N, ck = fit(e, args.stat_only, fix_k=args.k, fix_n=args.norm)
    nfree = (args.k is None) + (args.norm is None)
    edges = np.array(e["edges"]); c = 0.5 * (edges[1:] + edges[:-1]); w = np.diff(edges) / 2
    n = np.array(e["data"])
    fig, axs = plt.subplots(3, 1, figsize=(13, 12), sharex=True, gridspec_kw=dict(height_ratios=[3, 3, 1.6], hspace=0.06))
    for a, (kk, NN, lab) in zip(axs[:2], [(1, 1, "nominal"), (k, N, "dirt × %.2f, rest × %.3f" % (k, N))]):
        p, nom, dirt = model(e, kk, NN)
        base = np.zeros_like(p)
        for gr in e["groups"]:
            v = np.array(gr["counts"]) * (kk if gr["label"] == DIRT else NN)
            if gr["label"] == DIRT:
                continue
            a.bar(edges[:-1], v, width=np.diff(edges), bottom=base, align="edge", color=gr["color"], edgecolor="white", lw=0.4,
                  label=gr["label"]); base = base + v
        v = dirt * kk
        a.bar(edges[:-1], v, width=np.diff(edges), bottom=base, align="edge", color="#e87ba4", edgecolor="#8a1d4f", lw=1.2,
              hatch="//", label="dirt (outside FV)%s" % ("" if kk == 1 else " × %.2f" % kk))
        a.errorbar(c, n, yerr=np.sqrt(n), xerr=w, fmt="o", color="k", ms=4, label="on-beam data")
        a.set_ylim(0, 1.25 * max((base + v).max(), (n + np.sqrt(n)).max()))
        a.set_ylabel("candidates / bin")
        c2, nd = chi2(e, kk, NN, args.stat_only)
        a.text(0.01, 0.97, "%s: χ²/ndf %.1f / %d, p = %.2g" % (lab, c2, nd - (0 if kk == 1 and NN == 1 else nfree), p_of(c2, nd - (0 if kk == 1 and NN == 1 else nfree))),
               transform=a.transAxes, va="top", fontsize=12)
        frac = np.where(p > 0, v / np.maximum(p, 1e-12), 0)
        for xi, fi, yi in zip(c, frac, base + v):
            if fi > 0.03:
                a.text(xi, yi, "%.0f%%" % (100 * fi), ha="center", va="bottom", fontsize=8, color="#8a1d4f")
    h, l = axs[0].get_legend_handles_labels()
    axs[0].legend(h[::-1], l[::-1], fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    r = axs[2]
    for kk, NN, col, lab, off in [(1, 1, "#6b6a66", "nominal", -0.15), (k, N, "#2a78d6", "dirt scaled", 0.15)]:
        p = model(e, kk, NN)[0]; ok = p > 0
        r.errorbar(c[ok] + off * w[ok], n[ok] / p[ok], yerr=np.sqrt(n[ok]) / p[ok], fmt="o", color=col, ms=4, label=lab)
    r.axhline(1, color="k", lw=1); r.set_ylim(0.6, 1.4); r.set_ylabel("data / pred."); r.legend(fontsize=9, loc="upper right")
    r.set_xlabel(e["label"])
    fig.suptitle("%s · %s — nominal χ²/ndf %.1f/%d (p %.2g); norm only (N %.3f) %.1f/%d (p %.2g); dirt k %.2f, N %.3f: %.1f/%d (p %.2g)%s"
                 % (e["stage"], e["name"], c0, nb, p_of(c0, nb), Nn, cn, nb - 1, p_of(cn, nb - 1), k, N, ck, nb - nfree,
                    p_of(ck, nb - nfree), "; stat. only" if args.stat_only else ""), fontsize=11)
    fig.savefig(os.path.join(out, "dirt_%s_%s.png" % (e["stage"], e["name"])), dpi=110, bbox_inches="tight")
    plt.close(fig)
    return dict(plot="%s:%s" % (e["stage"], e["name"]), bins=nb, chi2_nominal=c0, N_only=Nn, chi2_N=cn, k=k, N=N, chi2_kN=ck)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json")
    ap.add_argument("--plots", nargs="+", help="stage:name (default: every presel nu_z* plot)")
    ap.add_argument("--k", type=float, help="fixed dirt scale (default: fitted per plot)")
    ap.add_argument("--norm", type=float, help="fixed scale of the rest (default: fitted per plot)")
    ap.add_argument("--stat-only", action="store_true", help="statistical covariance only")
    ap.add_argument("-o", "--outdir", default="dirt_scale")
    args = ap.parse_args()
    E = json.load(open(args.json))
    want = args.plots or ["presel:" + e["name"] for e in E if e["stage"] == "presel" and e["name"].startswith("nu_z")]
    os.makedirs(args.outdir, exist_ok=True)
    rows = [plot(e, args, args.outdir) for e in E if "%s:%s" % (e["stage"], e["name"]) in want]
    print("%-32s %4s %10s %18s %26s" % ("plot", "bins", "nominal", "N only", "dirt k, N"))
    for r in rows:
        print("%-32s %4d %10.1f %10.1f (N %.3f) %10.1f (k %.2f, N %.3f)" % (r["plot"], r["bins"], r["chi2_nominal"], r["chi2_N"], r["N_only"],
                                                                         r["chi2_kN"], r["k"], r["N"]))
    print("wrote %d plots to %s" % (len(rows), args.outdir))


if __name__ == "__main__":
    main()
