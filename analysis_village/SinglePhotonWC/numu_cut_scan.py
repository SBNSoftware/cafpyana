#!/usr/bin/env python3
"""The coworker's numu CC selection (coworker_numucc.py: FV 2 cm, cathode 4 cm) with the numu_score cut loosened in
steps: data / MC of the reco vertex z for each cut, and the data / MC p-value as a function of the cut.
  numu_cut_scan_nu_z.pdf        one coworker-style page (mimic) per cut, z 0-500 cm in 10 cm bins
  numu_cut_scan_nu_z_front.pdf  the same, z 0-60 cm in 2.5 cm bins
  numu_cut_scan_pvalues.png     p-value (statistics only and full flux + GENIE covariance) and data / prediction vs the cut
  numu_cut_scan.csv             the numbers
"No cut" (the last point) is the selection without any numu_score requirement.

  python analysis_village/SinglePhotonWC/numu_cut_scan.py --mc $MCDIR --onbeam $ONBEAMDIR --offbeam $OFFBEAMDIR \\
      -o numu_cut_scan/ [--pot-per-gate 4.814e12] [--cut-max 0.9 --cut-min -6.0 --step 0.2]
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
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis_village.SinglePhotonWC import cutflow, plot_data_mc as P  # noqa: E402
from analysis_village.SinglePhotonWC import coworker_numucc as CW  # noqa: E402

VARS = [("nu_z", "nu_z", np.arange(0.0, 510.0, 10.0), "Reco Neutrino Vertex z (cm)"),
        ("nu_z_front", "nu_z", np.arange(0.0, 60.1, 2.5), "Reco Neutrino Vertex z, front (cm)")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", nargs="+", required=True)
    ap.add_argument("--onbeam", nargs="+", required=True)
    ap.add_argument("--offbeam", nargs="+", required=True)
    ap.add_argument("-o", "--outdir", default="numu_cut_scan")
    ap.add_argument("--cut-max", type=float, default=0.9)
    ap.add_argument("--cut-min", type=float, default=-6.0)   # the scores reach about -6
    ap.add_argument("--step", type=float, default=0.2)
    ap.add_argument("--fv-margin", type=float, default=CW.FV_MARGIN)
    ap.add_argument("--pot-per-gate", type=float, help="off-beam POT-equivalent per gate (coworker_numucc.py)")
    ap.add_argument("--no-syst", action="store_true")
    ap.add_argument("-j", "--nproc", type=int)
    args = ap.parse_args()
    CW.FV_MARGIN = args.fv_margin
    os.makedirs(args.outdir, exist_ok=True)
    cuts = list(np.round(np.arange(args.cut_max, args.cut_min - 1e-9, -args.step), 3)) + [None]

    mc, _, pot_mc = P.load_mc(args.mc, None, nproc=args.nproc)
    on, pot_on, _ = P.load_data(args.onbeam, args.nproc, uboone_bdt=False)
    off, _, gates = P.load_data(args.offbeam, args.nproc, uboone_bdt=False)
    sc_mc, _, line = P.normalisation(mc, on, off, pot_mc, pot_on, gates)
    pot_off = gates * (args.pot_per_gate or P.N_GATES_ON_PER_5E12POT * 5e12)
    sc_off = pot_on / pot_off
    print(line)
    # the selection without the score cut (the last CW stage is the score cut)
    base = {k: CW.stages(d)[-2][1].to_numpy() for k, d in (("mc", mc), ("on", on), ("off", off))}
    mc, on, off = mc[base["mc"]], on[base["on"]], off[base["off"]]
    W = None
    if not args.no_syst:
        wgt = cutflow.load_weights(args.mc, keep=pd.MultiIndex.from_frame(mc.reset_index()[cutflow.NU_KEY].fillna(-1).astype(int)),
                                   nproc=args.nproc, groups=P.SYST)
        if wgt is not None:
            a = cutflow.align_weights(mc, wgt); W = (a.to_numpy(np.float32), a.columns); del wgt, a

    # each candidate's bin per variable (-1: outside); a cut only sets its failing candidates to -1, so the covariance is
    # computed from the full weight matrix every time -- no per-cut copy of it (~3 GB with the full MC)
    bin_of = {}
    for name, var, bins, _ in VARS:
        x = P.values(mc, var)
        b = np.where(np.isfinite(x), np.searchsorted(bins, np.nan_to_num(x), "right") - 1, -1)
        bin_of[name] = np.where((b >= 0) & (b < len(bins) - 1), b, -1)
        rows = []
    pdfs = {name: PdfPages(os.path.join(args.outdir, "numu_cut_scan_%s.pdf" % name)) for name, *_ in VARS}
    for c in cuts:
        km, ko, kd = ((d.numu_score > c).to_numpy() if c is not None else np.ones(len(d), bool) for d in (mc, off, on))
        lab = "numu_score > %g" % c if c is not None else "no numu_score cut"
        r = dict(cut=c if c is not None else np.nan, label=lab)
        for name, var, bins, xlabel in VARS:
            nb = len(bins) - 1
            cov = (sc_mc ** 2 * cutflow.syst_cov(W[0], W[1], np.where(km, bin_of[name], -1), nb) if W is not None
                   else np.zeros((nb, nb)))
            cs, cf, ndf, nd, npred = CW.mimic(name, var, bins, xlabel, mc[km], off[ko], on[kd], sc_mc, sc_off, pot_on, pot_mc,
                                              pot_off, gates, None, args.outdir, pdf=pdfs[name],
                                              title="FV %g cm, %s" % (CW.FV_MARGIN, lab), cov=cov)
            r.update({"%s_chi2_stat" % name: cs, "%s_chi2_full" % name: cf, "%s_ndf" % name: ndf,
                      "%s_p_stat" % name: stats.chi2.sf(cs, ndf), "%s_p_full" % name: stats.chi2.sf(cf, ndf),
                      "%s_data" % name: nd, "%s_pred" % name: npred, "%s_ratio" % name: nd / max(npred, 1e-9)})
        rows.append(r)
        print("%-22s full z: p %.3g (stat %.3g), data/pred %.3f | front: p %.3g (stat %.3g), data/pred %.3f" % (
            lab, r["nu_z_p_full"], r["nu_z_p_stat"], r["nu_z_ratio"], r["nu_z_front_p_full"], r["nu_z_front_p_stat"], r["nu_z_front_ratio"]))
    for p in pdfs.values():
        p.close()
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(args.outdir, "numu_cut_scan.csv"), index=False)

    # p-value and data / prediction vs the cut; "no cut" drawn one step below the loosest cut
    x = t.cut.to_numpy(float).copy()
    x[np.isnan(x)] = args.cut_min - args.step
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 9), sharex=True, gridspec_kw=dict(height_ratios=[2, 1], hspace=0.06))
    for name, col, lab in (("nu_z", "#2a78d6", "z 0-500 cm, 10 cm bins"), ("nu_z_front", "#eb6834", "z 0-60 cm, 2.5 cm bins")):
        a.plot(x, t["%s_p_full" % name], "o-", color=col, label="%s: stat. + flux + GENIE (full cov.)" % lab)
        a.plot(x, t["%s_p_stat" % name], "o--", color=col, mfc="none", label="%s: stat. only" % lab)
        b.plot(x, t["%s_ratio" % name], "o-", color=col, label=lab)
    a.set_yscale("log")   # p-values span orders of magnitude
    a.axhline(0.05, color="#7a7974", lw=1, ls=":"); a.text(args.cut_max, 0.05, " p = 0.05", va="bottom", ha="right", color="#7a7974")
    a.set_ylabel("data / MC p-value"); a.legend(fontsize=9.5, frameon=False); a.grid(alpha=0.3, ls=":")
    a.set_title("Coworker selection (FV %g cm, cathode %g cm): p-value vs the numu_score cut" % (CW.FV_MARGIN, CW.CATHODE), loc="left", fontsize=12)
    b.axhline(1, color="k", lw=0.8); b.set_ylabel("data / pred. (total)"); b.grid(alpha=0.3, ls=":"); b.legend(fontsize=9.5, frameon=False)
    b.set_xlabel("numu_score > cut  (loosening to the right; rightmost point: no cut)")
    b.invert_xaxis()   # loosening to the right
    out = os.path.join(args.outdir, "numu_cut_scan_pvalues.png")
    fig.savefig(out, dpi=120, bbox_inches="tight"); plt.close(fig)
    print("wrote", out, "and the PDFs / CSV in", args.outdir)


if __name__ == "__main__":
    main()
