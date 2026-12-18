#!/usr/bin/env python3
"""Checks of makedf/wirecell.py, the Wire-Cell (recTreeWireCell) dataframe makers.

  python analysis_village/wirecell/test_wirecell.py --wc <Wire-Cell CAF> [<more> ...] [--plain <CAF without Wire-Cell>] \
      [--run-df-maker]

Run from the cafpyana top directory. Checks, printing PASS / FAIL / SKIP per check (exit code 1 on any FAIL):
  isolation    no other makedf module imports makedf.wirecell, so analyses not using Wire-Cell are unaffected
  every maker  returns a DataFrame (never None: run_df_maker pairs frames with NAMES by position)
  Wire-Cell    per file: one wcevt row per recTree entry; T_tagger rows = sum of n_nu; unique indices; T_kine rows
               match T_tagger rows; kine particles belong to candidates; table row counts = the tree's vector lengths;
               truth match indices point into rec.mc.nu; flash_both_tpc is 0 / 1; missing leaves and tables give NaN
               columns / empty frames instead of errors
  plain CAF    every maker returns an empty frame with the same columns and index levels as on a Wire-Cell file
  --run-df-maker  run_df_maker.py with configs/wirecell.py on all the given files together (needs makedf.makedf,
               i.e. CVMFS for chi2pid; skipped otherwise), and check the output tables
Only uproot, pandas, numpy and pyanalib are needed for everything but --run-df-maker.
"""

import argparse
import glob
import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
import uproot

TOP = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, TOP)
from makedf import wirecell as wc  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, "PASS" if ok else "FAIL"))
    print("%-4s  %s%s" % ("PASS" if ok else "FAIL", name, ("  (%s)" % detail) if detail and not ok else ""), flush=True)
    return ok


def skip(name, why):
    RESULTS.append((name, "SKIP"))
    print("SKIP  %s  (%s)" % (name, why), flush=True)


# every public maker, with how to call it
MAKERS = {
    "make_wc_evtdf": wc.make_wc_evtdf,
    "make_wc_taggerdf": wc.make_wc_taggerdf,
    "make_wc_kinedf": wc.make_wc_kinedf,
    "make_wc_kineparticledf": wc.make_wc_kineparticledf,
    "make_wc_nudf": wc.make_wc_nudf,
    "make_wc_tmatchdf": wc.make_wc_tmatchdf,
    "make_wc_flashbothtpcdf": wc.make_wc_flashbothtpcdf,
    "make_wc_rundf": wc.make_wc_rundf,
    "make_wc_clusterdf": wc.make_wc_clusterdf,
    "make_wc_bundledf": wc.make_wc_bundledf,
    "make_wc_segmentdf": wc.make_wc_segmentdf,
    "make_wc_chargedf": wc.make_wc_chargedf,
    "make_wc_flashdf": wc.make_wc_flashdf,
    "make_wc_pfdf": wc.make_wc_pfdf,
    "make_wc_truthnudf": wc.make_wc_truthnudf,
    "make_wc_truthtrackdf": wc.make_wc_truthtrackdf,
}
TABLES = {   # table makers and their tree, for the row-count check
    "make_wc_rundf": "Trun", "make_wc_clusterdf": "T_cluster", "make_wc_bundledf": "T_bundle",
    "make_wc_segmentdf": "T_segment", "make_wc_chargedf": "T_rec_charge", "make_wc_flashdf": "T_flash",
    "make_wc_pfdf": "T_pf", "make_wc_truthnudf": "T_truth_nu", "make_wc_truthtrackdf": "T_truth_track",
}


def run_makers(f):
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, mk in MAKERS.items():
            out[name] = mk(f)
    return out


def test_isolation():
    users = []
    for p in glob.glob(os.path.join(TOP, "makedf", "*.py")):
        if os.path.basename(p) == "wirecell.py":
            continue
        src = open(p).read()
        if "wirecell" in src:
            users.append(os.path.basename(p))
    check("isolation: no other makedf module imports wirecell", not users, ", ".join(users))


def test_wc_file(path):
    tag = os.path.basename(path)[-40:]
    f = uproot.open(path)
    if not check("[%s] has recTreeWireCell" % tag, wc.has_wc(f)):
        return None
    d = run_makers(f)
    check("[%s] every maker returns a DataFrame" % tag, all(isinstance(v, pd.DataFrame) for v in d.values()),
          ", ".join(k for k, v in d.items() if not isinstance(v, pd.DataFrame)))
    t = f[wc.WC_TREE]
    nent = f["recTree"].num_entries
    ev = d["make_wc_evtdf"]
    check("[%s] wcevt: one row per recTree entry" % tag, len(ev) == nent and ev.index.is_unique, "%d vs %d" % (len(ev), nent))
    tg, kn, nu = d["make_wc_taggerdf"], d["make_wc_kinedf"], d["make_wc_nudf"]
    check("[%s] T_tagger rows = sum of n_nu" % tag, len(tg) == int(ev.n_nu.sum()), "%d vs %d" % (len(tg), ev.n_nu.sum()))
    for name in ("make_wc_taggerdf", "make_wc_kinedf", "make_wc_nudf", "make_wc_tmatchdf", "make_wc_kineparticledf"):
        check("[%s] %s: unique index" % (tag, name), d[name].index.is_unique)
    check("[%s] T_kine candidates = T_tagger candidates" % tag, set(kn.index) == set(tg.index))
    check("[%s] wcnu: one row per candidate" % tag, len(nu) == len(tg) and set(nu.index) == set(tg.index))
    kp = d["make_wc_kineparticledf"]
    check("[%s] kine particles belong to candidates" % tag, set(kp.index.droplevel("kine_particle")) <= set(tg.index))
    for name, grp in TABLES.items():
        lb = "wc.%s..length" % grp
        if lb in t.keys():
            n = int(t[lb].array(library="np").sum())
            check("[%s] %s rows = sum of wc.%s..length" % (tag, name, grp), len(d[name]) == n, "%d vs %d" % (len(d[name]), n))
    fb = d["make_wc_flashbothtpcdf"].flash_both_tpc
    check("[%s] flash_both_tpc in {0, 1}" % tag, fb.dropna().isin([0, 1]).all() and len(fb) == len(tg))
    tm = d["make_wc_tmatchdf"]
    if len(tm):
        nmc = uproot.open(path)["recTree"]["rec.mc.nu..length"].array(library="np")
        ok = ((tm.tmatch_idx >= -1) & (tm.tmatch_idx < nmc[tm.index.get_level_values("entry")])).all()
        check("[%s] tmatch_idx points into rec.mc.nu (or -1)" % tag, bool(ok))
        check("[%s] wcnu has the truth match on MC" % tag, "tmatch_idx" in nu.columns)
    else:
        skip("[%s] truth match" % tag, "no T_match rows (data, or no truth match)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = wc.make_wc_tabledf(f, "T_tagger", ["nu_index", "no_such_leaf"])
        y = wc.make_wc_tabledf(f, "T_no_such_table", ["a", "b"])
    check("[%s] a missing leaf gives a NaN column" % tag, list(x.columns) == ["nu_index", "no_such_leaf"]
          and len(x) == len(tg) and x.no_such_leaf.isna().all())
    check("[%s] a missing table gives an empty frame" % tag, len(y) == 0 and list(y.columns) == ["a", "b"])
    return {k: (list(v.columns), list(v.index.names)) for k, v in d.items()}


def test_plain_file(path, layout):
    tag = os.path.basename(path)[-40:]
    f = uproot.open(path)
    if not check("[%s] has no recTreeWireCell" % tag, not wc.has_wc(f)):
        return
    try:
        d = run_makers(f)
    except Exception as e:   # the point of this check
        check("[%s] every maker runs on a CAF without Wire-Cell" % tag, False, repr(e))
        return
    check("[%s] every maker runs on a CAF without Wire-Cell" % tag, True)
    check("[%s] every maker returns an empty DataFrame" % tag,
          all(isinstance(v, pd.DataFrame) and len(v) == 0 for v in d.values()))
    if layout:
        bad = [k for k, v in d.items() if k != "make_wc_nudf" and (list(v.columns), list(v.index.names)) != tuple(layout[k])]
        # make_wc_nudf drops the truth-match columns where there is no truth match
        nu_cols = [c for c in layout["make_wc_nudf"][0] if c not in wc.WC_TMATCH_COLUMNS]
        if list(d["make_wc_nudf"].columns) != nu_cols:
            bad.append("make_wc_nudf")
        check("[%s] same columns and index levels as on a Wire-Cell file" % tag, not bad, ", ".join(bad))


def test_run_df_maker(files):
    try:
        import makedf.makedf  # noqa: F401  (needs CVMFS for chi2pid)
    except Exception as e:
        skip("run_df_maker.py with configs/wirecell.py", "makedf.makedf does not import here: %s" % type(e).__name__)
        return
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "wirecell_test")
        cmd = [sys.executable, "run_df_maker.py", "-c", "configs/wirecell.py", "-o", out, "-i", ",".join(files)]
        r = subprocess.run(cmd, cwd=TOP, capture_output=True, text=True)
        produced = sorted(glob.glob(out + "*.df"))
        if not check("run_df_maker.py with configs/wirecell.py", r.returncode == 0 and bool(produced),
                     (r.stderr.strip().splitlines() or ["no output file"])[-1]):
            return
        with pd.HDFStore(produced[0], "r") as s:
            keys = {k.lstrip("/").rsplit("_", 1)[0] for k in s.keys()}
        check("output has hdr, mcnu, wcevt, wcnu", {"hdr", "mcnu", "wcevt", "wcnu"} <= keys, ", ".join(sorted(keys)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wc", nargs="+", required=True, help="CAF(s) with recTreeWireCell")
    ap.add_argument("--plain", nargs="*", default=[], help="CAF(s) without recTreeWireCell")
    ap.add_argument("--run-df-maker", action="store_true", help="also run run_df_maker.py on all the files")
    args = ap.parse_args()
    test_isolation()
    layout = None
    for p in args.wc:
        layout = test_wc_file(p) or layout
    for p in args.plain:
        test_plain_file(p, layout)
    if not args.plain:
        skip("CAF without Wire-Cell", "no --plain file given")
    if args.run_df_maker:
        test_run_df_maker(args.wc + args.plain)
    n = {s: sum(1 for _, r in RESULTS if r == s) for s in ("PASS", "FAIL", "SKIP")}
    print("\n%d passed, %d failed, %d skipped" % (n["PASS"], n["FAIL"], n["SKIP"]))
    sys.exit(1 if n["FAIL"] else 0)


if __name__ == "__main__":
    main()
