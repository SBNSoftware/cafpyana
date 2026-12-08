#!/usr/bin/env python3
"""The numu CC selection of SignalBackground_Distributions_MC_InputCAFFiles.ipynb, on our dataframes, for a data / MC
comparison with that notebook's binning. Its final stage (APPLY_CONTAINMENT and APPLY_BOX_CUT off):
  valid          wc.valid == 1
  beam window    the candidate's flash inside the beam window (all our candidates are: Wire-Cell makes them only
                 from beam-window bundles; the notebook's in_scope / is_main crediting is not in the dataframes)
  FV             reco vertex FV_MARGIN cm inside x +-200, y +-200, z 0-500, |x| > CATHODE cm; (0, 0, 0) fails
  numu_score     stored numu_score > NUMU_MIN
One entry per candidate. Prints the counts after each cut (MC raw and per the on-beam POT, off-beam scaled, on-beam)
to check against the notebook's selection_flow_counts.txt, and draws each variable with plot_data_mc's prediction,
band and chi2 (coworker_<variable>.png), and nu_z in the notebook's own figure style (mimic_nu_z.png).

  python analysis_village/SinglePhotonWC/coworker_numucc.py --mc $MCDIR --onbeam $ONBEAMDIR --offbeam $OFFBEAMDIR -o coworker/
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis_village.SinglePhotonWC import cuts, cutflow, plot_data_mc as P  # noqa: E402

DIRT = True   # --no-dirt: no dirt uncertainty (as the coworker's figure)
CONTAINED = False   # --contained: + match_isFC == 1 before the score cut (the notebook's APPLY_CONTAINMENT)
FV_MARGIN, CATHODE, NUMU_MIN = 2.0, 4.0, 0.9   # 2 cm: the coworker's figure (the notebook has used 7 cm since 2026-10-23)
BEAM_WINDOW_US = (0.2, 2.2)   # Wire-Cell's beam_pref window; set to the notebook's BEAM_WINDOW_MIN/MAX_US if they differ
VARIABLES = [   # the notebook's CANDIDATE_EXTRA_VARIABLES binning
    ("nu_z", "nu_z", np.arange(0.0, 510.0, 10.0), "Reco Neutrino Vertex z (cm)"),
    ("nu_z_front", "nu_z", np.arange(0.0, 60.1, 2.5), "Reco Neutrino Vertex z, front (cm)"),
    ("nu_x", "nu_x", np.arange(-200.0, 210.0, 10.0), "Reco Neutrino Vertex x (cm)"),
    ("nu_y", "nu_y", np.arange(-200.0, 210.0, 10.0), "Reco Neutrino Vertex y (cm)"),
    ("numu_score", "numu_score", np.arange(-10.0, 5.5, 0.5), "numu_score (BDT)"),
]


def in_fv(x, y, z):
    return ((x.abs() <= 200 - FV_MARGIN) & (x.abs() > CATHODE) & (y.abs() <= 200 - FV_MARGIN)
            & (z >= FV_MARGIN) & (z <= 500 - FV_MARGIN) & ~((x == 0) & (y == 0) & (z == 0))).fillna(False)


# the notebook's truth categories, in its stack order (bottom first): true vertex in the same FV as the reco cut
CATS = [("Candidate $\\nu_\\mu$ CC in-volume, Signal", "#1f77b4"), ("Candidate NC in-volume, Signal", "#2ca02c"),
        ("Candidate $\\nu_e$ CC in-volume, Signal", "#ff7f0e"), ("Cosmic MC", "#a6a6a6"), ("Out-of-volume neutrinos", "#9467bd")]


def category(df):
    cosmic = df.true_pdg.isna()
    inv = in_fv(df.true_vtx_x, df.true_vtx_y, df.true_vtx_z) & ~cosmic
    c = pd.Series(4, index=df.index)   # out of volume
    c[cosmic] = 3
    c[inv & (df.true_isnc == 1)] = 1
    c[inv & (df.true_iscc == 1) & (df.true_pdg.abs() == 12)] = 2
    c[inv & (df.true_iscc == 1) & (df.true_pdg.abs() == 14)] = 0
    return c


def mimic(name, var, bins, label, m, o, d, sc_mc, sc_off, pot_on, pot_mc, pot_off, gates, W, out, pdf=None, title=None, cov=None):
    """The coworker's figure: truth stack + off-beam, on-beam points, MC-stat and stat + flux + GENIE bands,
    chi2 with statistics only and with the full flux + GENIE covariance. Saved as out/mimic_<name>.png, or as a page
    of pdf (title on top). Returns (chi2 stat only, chi2 full covariance, ndf, data, prediction)."""
    xm, xo, xd = (P.values(df, var) for df in (m, o, d))
    cat = category(m).to_numpy()
    hs = [np.histogram(xm[cat == k], bins)[0] * sc_mc for k in range(len(CATS))]
    ho = np.histogram(xo, bins)[0] * sc_off
    hd = np.histogram(xd, bins)[0].astype(float)
    pred = sum(hs) + ho
    v_mc = np.histogram(xm, bins)[0] * sc_mc ** 2 + np.histogram(xo, bins)[0] * sc_off ** 2
    if cov is None:   # else: the flux + GENIE covariance given (numu_cut_scan.py computes it without copying the weights)
        cov = (sc_mc ** 2 * cutflow.syst_cov(W[0], W[1], np.where(np.isfinite(xm), np.searchsorted(bins, np.nan_to_num(xm), "right") - 1, -1),
                                         len(bins) - 1) if W is not None else np.zeros((len(bins) - 1,) * 2))
    if DIRT:   # 100% normalisation of the dirt (true vertex outside the active volume); --no-dirt: the coworker's plot
        cov = cov + cutflow.dirt_cov(xm, cutflow.is_dirt(m), bins, sc_mc)
    ok = pred > 0; r = (hd - pred)[ok]
    chi_stat = float(np.sum(r ** 2 / np.maximum(hd[ok] + v_mc[ok], 1e-9)))
    C = np.diag(np.maximum(hd + v_mc, 1e-9)) + cov
    chi_full = float(r @ np.linalg.pinv(C[np.ix_(ok, ok)]) @ r); ndf = int(ok.sum())
    e_tot = np.sqrt(v_mc + np.diag(cov)); e_mc = np.sqrt(v_mc)
    fig, (a, rr) = plt.subplots(2, 1, figsize=(9, 9.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.2], hspace=0.04))
    bottom = np.zeros(len(bins) - 1)
    for (lab, col), h in zip(CATS + [("Off-beam Data (gate norm.)", "#d9d9d9")], hs + [ho]):
        a.stairs(bottom + h, bins, baseline=bottom, fill=True, color=col, label="%s (%.1f)" % (lab, h.sum()))
        bottom = bottom + h
    a.stairs(pred, bins, color="k", lw=1)
    step = lambda y: np.r_[y, y[-1]]
    a.fill_between(bins, step(pred - e_mc), step(pred + e_mc), step="post", facecolor="none", edgecolor="#555555", hatch="////", lw=0)
    a.fill_between(bins, step(pred - e_tot), step(pred + e_tot), step="post", facecolor="none", edgecolor="#e8706a", hatch="\\\\\\\\", lw=0)
    c = 0.5 * (bins[1:] + bins[:-1])
    a.errorbar(c, hd, np.sqrt(hd), fmt="o", color="k", ms=4.5, capsize=2)
    h, l = a.get_legend_handles_labels()
    h = [Line2D([], [], marker="o", color="k", ls="")] + h[::-1] + [Patch(facecolor="none", edgecolor="#555555", hatch="////"),
                                                                     Patch(facecolor="none", edgecolor="#e8706a", hatch="\\\\\\\\")]
    l = ["On-beam data (%d, POT=%.3e)" % (hd.sum(), pot_on)] + l[::-1] + ["MC stat. unc.", "Pred. unc.: stat. $\\oplus$ Flux + GENIE%s syst." % (" + dirt" if DIRT else "")]
    a.legend(h, l, fontsize=9.5, loc="upper right", framealpha=0.9)
    a.text(0.98, 0.56, "stat. only: $\\chi^2$/ndof = %.1f/%d = %.2f\nstat. $\\oplus$ Flux + GENIE%s syst. (full cov.): $\\chi^2$/ndof = %.1f/%d = %.2f (p = %.2g)\n"
           "On-beam data: %.3e POT\nOff-beam data: %.3e POT-equiv. (%d gates)\nMC CV: %.3e POT\ndata / pred. = %.3f"
           % (chi_stat, ndf, chi_stat / ndf, " + dirt" if DIRT else "", chi_full, ndf, chi_full / ndf, stats.chi2.sf(chi_full, ndf), pot_on, pot_off, gates, pot_mc,
              hd.sum() / pred.sum()), transform=a.transAxes, ha="right", va="top", fontsize=9.5,
           bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.9))
    a.set_ylabel("Number of Candidates", weight="bold"); a.set_ylim(0, 2.3 * max(pred.max(), hd.max())); a.grid(alpha=0.3, ls=":")
    q = np.where(pred > 0, pred, np.nan)
    rr.fill_between(bins, step(1 - e_tot / q), step(1 + e_tot / q), step="post", color="#f4b6b3", alpha=0.8, lw=0)
    rr.fill_between(bins, step(1 - e_mc / q), step(1 + e_mc / q), step="post", facecolor="none", edgecolor="#555555", hatch="////", lw=0)
    rr.errorbar(c, hd / q, np.sqrt(hd) / q, fmt="o", color="k", ms=4, capsize=2)
    rr.axhline(1, color="k", lw=0.8); rr.set_ylim(0.75, 1.25); rr.grid(alpha=0.3, ls=":")
    rr.set_ylabel("Data / Pred."); rr.set_xlabel(label, weight="bold"); rr.set_xlim(bins[0], bins[-1])
    if title:
        a.set_title(title, loc="left", fontsize=11)
    if pdf is not None:
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        return chi_stat, chi_full, ndf, hd.sum(), pred.sum()
    fig.savefig(os.path.join(out, "mimic_%s.png" % name), dpi=120, bbox_inches="tight"); plt.close(fig)
    print("mimic_%s: data %.0f, prediction %.1f (%s), off-beam %.1f; chi2 stat %.1f/%d, full cov %.1f/%d"
          % (name, hd.sum(), pred.sum(), ", ".join("%.1f" % h_.sum() for h_ in hs), ho.sum(), chi_stat, ndf, chi_full, ndf))
    return chi_stat, chi_full, ndf, hd.sum(), pred.sum()


def stages(df):
    """[(name, mask)], cumulative."""
    x, y, z = df.nu_x, df.nu_y, df.nu_z
    m = (df.wc_valid == 1) if "wc_valid" in df else pd.Series(True, index=df.index)
    out = [("valid", m.copy())]
    m &= df.flash_time_us.between(*BEAM_WINDOW_US)
    out.append(("+ beam window", m.copy()))
    m &= in_fv(x, y, z)
    out.append(("+ reco vertex in FV (%g cm, |x| > %g cm)" % (FV_MARGIN, CATHODE), m.copy()))
    if CONTAINED:   # the notebook's APPLY_CONTAINMENT: T_tagger match_isFC == 1
        m &= df.match_isFC == 1
        out.append(("+ Wire-Cell fully contained (match_isFC)", m.copy()))
    m &= df.numu_score > NUMU_MIN
    out.append(("+ numu_score > %g" % NUMU_MIN, m.copy()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", nargs="+", required=True)
    ap.add_argument("--onbeam", nargs="+", required=True)
    ap.add_argument("--offbeam", nargs="+", required=True)
    ap.add_argument("-o", "--outdir", default="coworker")
    ap.add_argument("--pot-per-gate", type=float, help="off-beam POT-equivalent per gate (default ours: N_GATES_ON_PER_5E12POT x 5e12 "
                    "= %.4g; the coworker's figure uses 5.602e18 / 1163817 = 4.814e12)" % (P.N_GATES_ON_PER_5E12POT * 5e12))
    ap.add_argument("--fv-margin", type=float, default=FV_MARGIN, help="FV margin from the walls [cm], reco and truth (default %g: "
                    "the coworker's figure; the notebook now uses 7)" % FV_MARGIN)
    ap.add_argument("--contained", action="store_true", help="+ Wire-Cell fully contained (match_isFC == 1) before the score cut")
    ap.add_argument("--no-dirt", action="store_true", help="no 100%% dirt normalisation uncertainty (the coworker's figure)")
    ap.add_argument("--no-syst", action="store_true", help="MC statistics only in the band and the chi2")
    ap.add_argument("-j", "--nproc", type=int)
    args = ap.parse_args()
    globals()["FV_MARGIN"] = args.fv_margin   # in_fv reads it
    globals()["CONTAINED"] = args.contained
    globals()["DIRT"] = not (args.no_dirt or args.no_syst)
    os.makedirs(args.outdir, exist_ok=True)

    mc, _, pot_mc = P.load_mc(args.mc, None, nproc=args.nproc)
    on, pot_on, _ = P.load_data(args.onbeam, args.nproc, uboone_bdt=False)
    off, _, gates_off = P.load_data(args.offbeam, args.nproc, uboone_bdt=False)
    sc_mc, sc_off, line = P.normalisation(mc, on, off, pot_mc, pot_on, gates_off)
    pot_off = gates_off * (args.pot_per_gate or P.N_GATES_ON_PER_5E12POT * 5e12)
    sc_off = pot_on / pot_off
    print(line + ("; off-beam %.4g POT per gate -> %.4g POT-equivalent" % (args.pot_per_gate, pot_off) if args.pot_per_gate else ""))
    S = {k: stages(d) for k, d in (("mc", mc), ("on", on), ("off", off))}
    print("\n%-42s %10s %12s %12s %10s %10s" % ("cut", "MC raw", "MC scaled", "off-beam sc.", "on-beam", "data/pred"))
    for i, (name, _) in enumerate(S["mc"]):
        nm, no, nd = S["mc"][i][1].sum(), S["off"][i][1].sum(), S["on"][i][1].sum()
        pred = nm * sc_mc + no * sc_off
        print("%-42s %10d %12.1f %12.1f %10d %10.3f" % (name, nm, nm * sc_mc, no * sc_off, nd, nd / max(pred, 1e-9)))
    km, ko, kd = (S[k][-1][1].to_numpy() for k in ("mc", "off", "on"))
    m, o, d = mc[km], off[ko], on[kd]
    W = None
    if not args.no_syst:
        wgt = cutflow.load_weights(args.mc, keep=pd.MultiIndex.from_frame(m.reset_index()[cutflow.NU_KEY].fillna(-1).astype(int)),
                                   nproc=args.nproc, groups=P.SYST)
        if wgt is not None:
            a = cutflow.align_weights(m, wgt); W = (a.to_numpy(np.float32), a.columns); del wgt, a
    for name, var, bins, label in VARIABLES[:2]:
        mimic(name, var, bins, label, m, o, d, sc_mc, sc_off, pot_on, pot_mc, pot_off, gates_off, W, args.outdir)
    title = "numu CC (FV %g cm, numu_score > %g)" % (FV_MARGIN, NUMU_MIN)
    for name, var, bins, label in VARIABLES:
        n_out, _ = P.plot_one(name, var, bins, label, "coworker", title, m, o, d, sc_mc, sc_off, args.outdir, False, W=W)
        if n_out:
            print("%s: %d entries outside the range" % (name, n_out))
    print("wrote the plots to %s" % args.outdir)


if __name__ == "__main__":
    main()
