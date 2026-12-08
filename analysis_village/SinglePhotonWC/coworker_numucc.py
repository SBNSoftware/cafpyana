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
band and chi2. Writes coworker_<variable>.png.

  python analysis_village/SinglePhotonWC/coworker_numucc.py --mc $MCDIR --onbeam $ONBEAMDIR --offbeam $OFFBEAMDIR -o coworker/
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis_village.SinglePhotonWC import cuts, cutflow, plot_data_mc as P  # noqa: E402

FV_MARGIN, CATHODE, NUMU_MIN = 7.0, 4.0, 0.9
BEAM_WINDOW_US = (0.2, 2.2)   # Wire-Cell's beam_pref window; set to the notebook's BEAM_WINDOW_MIN/MAX_US if they differ
VARIABLES = [   # the notebook's CANDIDATE_EXTRA_VARIABLES binning
    ("nu_z", "nu_z", np.arange(0.0, 510.0, 10.0), "Reco Neutrino Vertex z (cm)"),
    ("nu_z_front", "nu_z", np.arange(0.0, 60.1, 2.5), "Reco Neutrino Vertex z, front (cm)"),
    ("nu_x", "nu_x", np.arange(-200.0, 210.0, 10.0), "Reco Neutrino Vertex x (cm)"),
    ("nu_y", "nu_y", np.arange(-200.0, 210.0, 10.0), "Reco Neutrino Vertex y (cm)"),
    ("numu_score", "numu_score", np.arange(-10.0, 5.5, 0.5), "numu_score (BDT)"),
]


def stages(df):
    """[(name, mask)], cumulative."""
    x, y, z = df.nu_x, df.nu_y, df.nu_z
    m = (df.wc_valid == 1) if "wc_valid" in df else pd.Series(True, index=df.index)
    out = [("valid", m.copy())]
    m &= df.flash_time_us.between(*BEAM_WINDOW_US)
    out.append(("+ beam window", m.copy()))
    fv = (x.abs() <= 200 - FV_MARGIN) & (x.abs() > CATHODE) & (y.abs() <= 200 - FV_MARGIN) \
        & (z >= FV_MARGIN) & (z <= 500 - FV_MARGIN) & ~((x == 0) & (y == 0) & (z == 0))
    m &= fv.fillna(False)
    out.append(("+ reco vertex in FV (%g cm, |x| > %g cm)" % (FV_MARGIN, CATHODE), m.copy()))
    m &= df.numu_score > NUMU_MIN
    out.append(("+ numu_score > %g" % NUMU_MIN, m.copy()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", nargs="+", required=True)
    ap.add_argument("--onbeam", nargs="+", required=True)
    ap.add_argument("--offbeam", nargs="+", required=True)
    ap.add_argument("-o", "--outdir", default="coworker")
    ap.add_argument("--no-syst", action="store_true", help="MC statistics only in the band and the chi2")
    ap.add_argument("-j", "--nproc", type=int)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    mc, _, pot_mc = P.load_mc(args.mc, None, nproc=args.nproc)
    on, pot_on, _ = P.load_data(args.onbeam, args.nproc, uboone_bdt=False)
    off, _, gates_off = P.load_data(args.offbeam, args.nproc, uboone_bdt=False)
    sc_mc, sc_off, line = P.normalisation(mc, on, off, pot_mc, pot_on, gates_off)
    print(line)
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
    title = "numu CC (FV %g cm, numu_score > %g)" % (FV_MARGIN, NUMU_MIN)
    for name, var, bins, label in VARIABLES:
        n_out, _ = P.plot_one(name, var, bins, label, "coworker", title, m, o, d, sc_mc, sc_off, args.outdir, False, W=W)
        if n_out:
            print("%s: %d entries outside the range" % (name, n_out))
    print("wrote the plots to %s" % args.outdir)


if __name__ == "__main__":
    main()
