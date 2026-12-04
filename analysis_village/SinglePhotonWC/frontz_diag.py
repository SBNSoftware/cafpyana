#!/usr/bin/env python3
"""Where does the front-of-detector data / MC disagreement live? Binned counts only (no event-level output),
so the json can be shared.

Preselected candidates in two regions of the reco vertex z: front (FV start to FRONT_END) and a reference
(FRONT_END to REF_END). For each split (a variable and its bins) and each region: the on-beam count, the
off-beam count x its weight, the MC count x its weight by truth group, and the MC statistical variance.
The figure of merit per bin is the double ratio
    R = (on-beam / prediction)_front / (on-beam / prediction)_reference,
so the overall normalisation cancels: R != 1 marks the bins that make the front different from the rest.

usage: python frontz_diag.py --mc <MC dir> --onbeam <dir> --offbeam <dir> [-o frontz_diag.json]
Prints the splits with the largest |R - 1| / error and writes every count to the json.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis_village.SinglePhotonWC import cuts, dfio  # noqa: E402
from analysis_village.SinglePhotonWC.cutflow import load as load_mc  # noqa: E402
from analysis_village.SinglePhotonWC.plot_data_mc import load_data, normalisation, ENERGY_GROUPS, _n_vis_em  # noqa: E402

FRONT_END, REF_END = cuts.FV_INSET + 50, 250.0   # cm
Y_SLICES = [(-190, -95), (-95, 0), (0, 95), (95, 190)]   # cm, the FV in y in four


def col(c, fill=np.nan):
    return lambda d: d[c].astype(float) if c in d else np.full(len(d), fill)


SPLITS = {   # name: (function of the candidates, bin edges); NaN goes to its own "none" bin
    "all": (lambda d: np.zeros(len(d)), [-0.5, 0.5]),
    "y": (col("nu_y"), [s[0] for s in Y_SLICES] + [Y_SLICES[-1][1]]),
    "x": (col("nu_x"), [-200, -100, -5, 5, 100, 200]),
    "abs_x": (lambda d: d.nu_x.abs(), [0, 50, 100, 150, 200]),
    "shw_energy": (col("shw_sp_energy"), [0, 20, 100, 200, 350, 600, 1200, 5000]),
    "trk1_len": (col("trk1_len"), [0, 10, 30, 100, 200, 600]),
    "has_track": (lambda d: d.trk1_len.notna().astype(float), [-0.5, 0.5, 1.5]),
    "n_vis_em": (lambda d: _n_vis_em(d).astype(float), [-0.5, 0.5, 1.5, 2.5]),
    "nue_evaluated": (lambda d: (d.nue_score != -15).astype(float), [-0.5, 0.5, 1.5]),
    "numu_score": (col("numu_score_3af_nocorr"), [-10, -2, -1, 0, 0.8, 2, 10]),
    "match_isFC": (col("match_isFC"), [-0.5, 0.5, 1.5]),
    "main_cluster_tgm": (col("main_cluster_tgm"), [-0.5, 0.5, 1.5]),
    "main_cluster_stm": (col("main_cluster_stm"), [-0.5, 0.5, 1.5]),
    "main_cluster_length": (col("main_cluster_length_cm"), [0, 20, 50, 100, 200, 400, 1000]),
    "flash_time": (col("flash_time_us"), [-1, 0.5, 1.0, 1.5, 2.0, 5]),
    "flash_pe": (col("flash_pe"), [0, 500, 1000, 2000, 5000, 20000, 1e7]),
    "shw_back_dist": (col("shw1_back_dist"), [0, 20, 80, 200, 600]),
    "vtx_dist_wall": (lambda d: cuts.dist_to_active_boundary(d.nu_x, d.nu_y, d.nu_z), [10, 15, 20, 30, 50, 100, 200]),
    "q_min_wall_dist": (col("q_min_wall_dist"), [-10, 0, 5, 10, 20, 50, 200]),
    "q_wall_dist_upstream": (col("q_wall_dist_upstream"), [-10, 0, 5, 10, 20, 500]),
}


def counts(d, f, edges):
    x = np.asarray(f(d), float)
    b = np.digitize(x, edges) - 1
    b = np.where(np.isfinite(x) & (b >= 0) & (b < len(edges) - 1), b, len(edges) - 1)   # last: none / out of range
    return np.bincount(b, minlength=len(edges)).astype(float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", nargs="+", required=True)
    ap.add_argument("--onbeam", nargs="+", required=True)
    ap.add_argument("--offbeam", nargs="+", required=True)
    ap.add_argument("-o", "--out", default="frontz_diag.json")
    ap.add_argument("-j", "--nproc", type=int)
    args = ap.parse_args()
    mc, _, pot_mc = load_mc(dfio.expand_inputs(args.mc), None, nproc=args.nproc)
    on, pot_on, _ = load_data(args.onbeam, args.nproc, uboone_bdt=False)
    off, _, gates_off = load_data(args.offbeam, args.nproc, uboone_bdt=False)
    sc_mc, sc_off, norm = normalisation(mc, on, off, pot_mc, pot_on, gates_off)
    reg = {"front": (cuts.FV_INSET, FRONT_END), "reference": (FRONT_END, REF_END)}
    sel = {k: d[cuts.passes(d, cuts.PRESELECTION)] for k, d in (("mc", mc), ("on", on), ("off", off))}
    out = dict(norm=norm, sc_mc=sc_mc, sc_off=sc_off, regions=reg, splits={})
    for name, (f, edges) in SPLITS.items():
        S = dict(edges=list(map(float, edges)), regions={})
        for r, (z0, z1) in reg.items():
            inz = {k: d[(d.nu_z >= z0) & (d.nu_z < z1)] for k, d in sel.items()}
            m = inz["mc"]
            S["regions"][r] = dict(
                on=counts(inz["on"], f, edges).tolist(), off=(sc_off * counts(inz["off"], f, edges)).tolist(),
                off_raw=counts(inz["off"], f, edges).tolist(),
                mc={g: (sc_mc * counts(m[m.cat.isin(cats)], f, edges)).tolist() for g, cats, _ in ENERGY_GROUPS},
                mc_raw=counts(m, f, edges).tolist())
        out["splits"][name] = S
    json.dump(out, open(args.out, "w"), indent=1)

    # summary: double ratio per bin
    rows = []
    for name, S in out["splits"].items():
        labels = ["[%g, %g)" % (a, b) for a, b in zip(S["edges"][:-1], S["edges"][1:])] + ["none / out of range"]
        R = {}
        for r, c in S["regions"].items():
            on_ = np.array(c["on"]); pred = np.array(c["off"]) + np.sum([c["mc"][g] for g in c["mc"]], axis=0)
            var = on_ + sc_mc ** 2 * np.array(c["mc_raw"]) + sc_off ** 2 * np.array(c["off_raw"])
            R[r] = (on_, pred, var)
        for i, lab in enumerate(labels):
            (nf, pf, vf), (nr, pr, vr) = [(a[i], b[i], v[i]) for a, b, v in (R["front"], R["reference"])]
            if min(nf, nr, pf, pr) <= 0:
                continue
            rr = (nf / pf) / (nr / pr)
            err = rr * np.sqrt(vf / nf ** 2 + vr / nr ** 2)
            rows.append((abs(rr - 1) / err, name, lab, nf, pf, nr, pr, rr, err))
    print(norm)
    print("\n%-22s %-22s %8s %9s %9s %9s %7s %6s" % ("split", "bin", "on front", "pred", "on ref", "pred", "R", "pull"))
    for pull, name, lab, nf, pf, nr, pr, rr, err in sorted(rows, reverse=True)[:30]:
        print("%-22s %-22s %8d %9.1f %9d %9.1f %7.3f %+6.1f" % (name, lab, nf, pf, nr, pr, rr, (rr - 1) / err))
    a = [r for r in rows if r[1] == "all"][0]
    print("\noverall: front data/pred %.3f, reference %.3f, R = %.3f +- %.3f" % (a[3] / a[4], a[5] / a[6], a[7], a[8]))
    print("wrote %s (binned counts only)" % args.out)


if __name__ == "__main__":
    main()
