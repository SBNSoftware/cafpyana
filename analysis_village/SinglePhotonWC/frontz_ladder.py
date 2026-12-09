#!/usr/bin/env python3
"""The front-of-detector data / MC deficit for a ladder of selections, from our preselection to the coworker's numu CC
selection: data / prediction at the front (FRONT, inside every FV), in the bulk (BULK), and their ratio (the overall
normalisation cancels), with statistical errors (data Poisson, MC and off-beam statistics). Counts only, no plots.

  python analysis_village/SinglePhotonWC/frontz_ladder.py --mc $MCDIR --onbeam $ONBEAMDIR --offbeam $OFFBEAMDIR [-o frontz_ladder.csv]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis_village.SinglePhotonWC import cuts, plot_data_mc as P  # noqa: E402

FRONT, BULK = (10.0, 25.0), (50.0, 450.0)   # reco vertex z [cm]


def box_fv(df, margin, cathode):
    x, y, z = df.nu_x, df.nu_y, df.nu_z
    return ((x.abs() <= 200 - margin) & (x.abs() > cathode) & (y.abs() <= 200 - margin) & (z >= margin) & (z <= 500 - margin)
            & ~((x == 0) & (y == 0) & (z == 0))).fillna(False)


def ladder(df):
    """[(name, mask)]; our preselection is cuts.PRESELECTION (FV 10 cm, cathode 5 cm, has_vertex, Wire-Cell fully contained),
    then with matched-flash PE cuts, then the coworker's selection."""
    ours = cuts.passes(df, cuts.PRESELECTION)
    hi = df.numu_score > 0.9
    valid = (df.wc_valid == 1) if "wc_valid" in df else pd.Series(True, index=df.index)
    fv2 = valid & box_fv(df, 2.0, 4.0)
    pe = lambda c: (df.flash_pe > c).fillna(False)
    return [("ours: preselection (FV 10 cm, cathode 5 cm)", ours),
            ("ours, flash PE > 2000", ours & pe(2000)),
            ("ours, flash PE > 3000", ours & pe(3000)),
            ("ours, flash PE > 5000", ours & pe(5000)),
            ("ours, flash PE <= 3000", ours & ~pe(3000)),
            ("ours, numu_score > 0.9", ours & hi),
            ("ours, numu_score <= 0.9", ours & ~hi),
            ("FV 2 cm, cathode 4 cm, no score cut", fv2),
            ("coworker: FV 2 cm, cathode 4 cm, numu_score > 0.9", fv2 & hi),
            ("FV 2 cm, cathode 4 cm, numu_score <= 0.9", fv2 & ~hi)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", nargs="+", required=True)
    ap.add_argument("--onbeam", nargs="+", required=True)
    ap.add_argument("--offbeam", nargs="+", required=True)
    ap.add_argument("-o", "--out", default="frontz_ladder.csv")
    ap.add_argument("-j", "--nproc", type=int)
    args = ap.parse_args()
    mc, _, pot_mc = P.load_mc(args.mc, None, nproc=args.nproc)
    on, pot_on, _ = P.load_data(args.onbeam, args.nproc, uboone_bdt=False)
    off, _, gates = P.load_data(args.offbeam, args.nproc, uboone_bdt=False)
    sc_mc, sc_off, line = P.normalisation(mc, on, off, pot_mc, pot_on, gates)
    print(line)
    L = {k: ladder(d) for k, d in (("mc", mc), ("on", on), ("off", off))}
    rows = []
    for i, (name, _) in enumerate(L["mc"]):
        r = dict(selection=name)
        for reg, (lo, hi) in (("front", FRONT), ("bulk", BULK)):
            n = {}
            for k, d in (("mc", mc), ("on", on), ("off", off)):
                k_ = L[k][i][1] & d.nu_z.between(lo, hi, inclusive="left")
                n[k] = int(k_.sum())
            pred = n["mc"] * sc_mc + n["off"] * sc_off
            vpred = n["mc"] * sc_mc ** 2 + n["off"] * sc_off ** 2
            q = n["on"] / pred
            r.update({"%s_data" % reg: n["on"], "%s_pred" % reg: round(pred, 1), "%s_ratio" % reg: q,
                      "%s_err" % reg: q * np.sqrt(1 / max(n["on"], 1) + vpred / pred ** 2)})
        r["double_ratio"] = r["front_ratio"] / r["bulk_ratio"]
        r["double_err"] = r["double_ratio"] * np.hypot(r["front_err"] / r["front_ratio"], r["bulk_err"] / r["bulk_ratio"])
        r["pull_sigma"] = (r["double_ratio"] - 1) / r["double_err"]
        rows.append(r)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("\nfront: reco z %g-%g cm, bulk: %g-%g cm; errors statistical" % (FRONT + BULK))
    print(t[["selection", "front_data", "front_pred", "front_ratio", "front_err", "bulk_ratio", "bulk_err", "double_ratio",
             "double_err", "pull_sigma"]].round(3).to_string(index=False))
    t.to_csv(args.out, index=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
