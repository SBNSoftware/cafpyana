#!/usr/bin/env python3
"""Data / MC at the preselection for several reco FV wall insets, side by side (one column per inset;
plot_data_mc's prediction, band and chi2). The cathode inset and the signal definition are unchanged.
Default: the front of the detector (vertex z 0-50 cm, 2.5 cm bins) with the full z range below it; --variables adds
plot_data_mc.VARIABLES (not the uB BDT ones: no BDT scoring here). Writes fv_compare_<variable>.png.

  python analysis_village/SinglePhotonWC/fv_compare.py --mc $MCDIR --onbeam $ONBEAMDIR --offbeam $OFFBEAMDIR \\
      -o fv_compare/ [--insets 10 5 2] [--variables nu_z nu_x]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis_village.SinglePhotonWC import cuts, cutflow, plot_data_mc as P  # noqa: E402
from analysis_village.SinglePhotonWC.plot_selection import fs  # noqa: E402

FRONT = ("nu_z_front", "nu_z", np.arange(0, 50.1, 2.5), "reco vertex z, front of the detector [cm]")


def presel(df, inset):
    cuts.FV_INSET = inset   # reco_in_fv reads it at the call
    return cuts.passes(df, cuts.PRESELECTION).to_numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", nargs="+", required=True)
    ap.add_argument("--onbeam", nargs="+", required=True)
    ap.add_argument("--offbeam", nargs="+", required=True)
    ap.add_argument("-o", "--outdir", default="fv_compare")
    ap.add_argument("--insets", type=float, nargs="+", default=[10.0, 5.0, 2.0], help="reco FV wall insets [cm]")
    ap.add_argument("--variables", nargs="+", default=[], help="plot_data_mc.VARIABLES names besides the front z")
    ap.add_argument("--no-syst", action="store_true", help="MC statistics only in the band and the chi2")
    ap.add_argument("-j", "--nproc", type=int)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    variables = [FRONT] + [v for v in P.VARIABLES if v[0] in args.variables]

    mc, _, pot_mc = P.load_mc(args.mc, None, nproc=args.nproc)
    on, pot_on, _ = P.load_data(args.onbeam, args.nproc, uboone_bdt=False)
    off, _, gates_off = P.load_data(args.offbeam, args.nproc, uboone_bdt=False)
    loose = min(args.insets)
    mc, on, off = (d[presel(d, loose)] for d in (mc, on, off))   # every inset's preselection is inside the loosest
    W = None
    if not args.no_syst:
        wgt = cutflow.load_weights(args.mc, keep=pd.MultiIndex.from_frame(mc.reset_index()[cutflow.NU_KEY].fillna(-1).astype(int)),
                                   nproc=args.nproc, groups=P.SYST)
        if wgt is not None:
            a = cutflow.align_weights(mc, wgt); W = (a.to_numpy(np.float32), a.columns); del wgt, a
    sc_mc, sc_off, line = P.normalisation(mc, on, off, pot_mc, pot_on, gates_off)
    print(line)
    keep = {i: (presel(mc, i), presel(on, i), presel(off, i)) for i in args.insets}

    nuz = [v for v in P.VARIABLES if v[0] == "nu_z"]
    groups = [[FRONT] + nuz] + [[v] for v in variables[1:] if v[0] != "nu_z"]   # front z with the full z range below it
    n = len(args.insets)
    for rows in groups:
        fig = plt.figure(figsize=(7.5 * n + 4, 8.5 * len(rows)))
        sub = fig.subfigures(len(rows), 1, hspace=0.04, squeeze=False)[:, 0]
        for sf, (name, var, bins, label) in zip(sub, rows):
            ax = sf.subplots(2, n, sharex="col", squeeze=False, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.05, wspace=0.18))
            for j, i in enumerate(args.insets):
                km, kd, ko = keep[i]
                Wm = None if W is None else (W[0][km], W[1])
                P.plot_one(name, var, bins, label, "presel", "FV %g cm" % i, mc[km], off[ko], on[kd], sc_mc, sc_off,
                           None, False, W=Wm, axes=(ax[0, j], ax[1, j]))
            top = max(a_.get_ylim()[1] for a_ in ax[0])
            for a_ in ax[0]:
                a_.set_ylim(0, top)   # same y scale: the insets differ only near the walls
            for a_ in ax[:, 1:].ravel():
                a_.set_ylabel("")
            if sf is sub[0]:
                h, l = ax[0, 0].get_legend_handles_labels()
                # the truth category is fixed at the signal FV, not the column's reco FV
                l = ["true vertex outside\nthe %g cm FV" % cuts.SIGNAL_FV_INSET if x == "outside FV" else x for x in l]
                ax[0, -1].legend(h[::-1], l[::-1], fontsize=fs(12), loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
        for i in args.insets:
            km, kd, ko = keep[i]
            print("FV %4g cm: MC %8.1f  off-beam %8.1f  on-beam %d" % (i, km.sum() * sc_mc, ko.sum() * sc_off, kd.sum()))
        out = os.path.join(args.outdir, "fv_compare_%s.png" % rows[0][0])
        fig.savefig(out, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()
