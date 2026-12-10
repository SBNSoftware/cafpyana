#!/usr/bin/env python3
"""Cut flows (cuts.CHAINS: our preselection, the MicroBooNE reference
selection, or both) by truth category.

Input: configs/sp_mc*.py outputs (wc + mcnu). Candidates join to the truth on
(file, __ntuple, entry, tmatch_idx); unmatched ones are cosmic. Event
cuts (cuts.EVENT_CUTS, e.g. wc_valid from wcevt) come first and are rows
of true neutrinos, before "all candidates".
  efficiency  true signal neutrinos with >= 1 passing candidate matched to
              them / all true signal neutrinos
  purity      signal candidates / passing candidates
eff_err and purity_err are binomial, from the MC counts.

syst_unc() gives the fractional uncertainty on a selected rate from the
systematic weights (wgt / slimwgt tables, make_weights.py), per bin:
  multisim (univ_<i>)   rms of the universes about the nominal rate
  +/- sigma unisim      max(|ps1 - cv|, |ms1 - cv|)
  morph unisim          |morph - nominal|
summed in quadrature over the knobs of each group (flux, GENIE, Geant4).

  python analysis_village/SinglePhotonWC/cutflow.py -i <dir or .df files> \
      [-c presel uboone presel+uboone] [--uboone-bdt <xml dir>]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis_village.SinglePhotonWC import cuts, dfio  # noqa: E402

NU_KEY = ["file", "__ntuple", "entry", "tmatch_idx"]


def load(inputs, uboone_bdt=None, nproc=None):
    """(candidates with truth and cat, mcnu with cat, POT). With uboone_bdt,
    the candidates also get the MicroBooNE BDT scores (ub_*)."""
    files = dfio.expand_inputs(inputs)
    frames, totals = dfio.load(files, keys=["wc", "mcnu", "wcevt"] + numu_keys(files), nproc=nproc)
    w, m, ev = frames["wc"], frames["mcnu"], frames["wcevt"]
    m.index = m.index.set_names(NU_KEY)
    if len(ev):
        m["wc_valid"] = ev.valid.reindex(m.index.droplevel("tmatch_idx")).fillna(0).astype(int).values
    else:
        print("Warning: no wcevt table (older inputs); taking every event as wc_valid.")
        m["wc_valid"] = 1
    m["cat"] = cuts.truth_category(m)
    w = w.join(m.drop(columns=["cat", "wc_valid"]), on=NU_KEY)
    w["wc_valid"] = 1  # a candidate implies Wire-Cell output
    w["cat"] = cuts.truth_category(w)
    w = add_numu_score(w, frames, ismc=True)
    if uboone_bdt:
        from analysis_village.SinglePhotonWC import microboone_bdt
        w = w.join(microboone_bdt.score(w, uboone_bdt, nproc=nproc))
    return w, m, totals.pot.sum()


NUMU_KEY = "numuobj"


def numu_keys(files):
    """["numuobj"] if the inputs carry the numu BDT object table (configs since the numu_round3af BDT), else []."""
    return [NUMU_KEY] if NUMU_KEY in dfio.file_keys(files[0]) else []


def add_numu_score(w, frames, ismc):
    """The numu_round3af BDT values (numu_bdt.score: numu_score_3af, the small-model values, numu_cc_flag_3af;
    the simulation charge correction on MC) joined to the candidates, when the inputs have the numuobj table."""
    if NUMU_KEY not in frames or not len(w):
        print("No numuobj table in the inputs (older dataframes): no numu_score_3af.")
        return w
    from analysis_village.SinglePhotonWC import numu_bdt
    return w.join(numu_bdt.score(w, frames[NUMU_KEY], ismc))


WEIGHT_KEYS = ("wgt", "slimwgt")   # full / slim systematic weights, index as mcnu
SYST_GROUPS = {"flux": "flux", "genie": "cross section (GENIE)", "g4": "hadron reinteractions (Geant4)",
               "detector": "detector (placeholder: 3% normalisation)", "dirt": "dirt (100% normalisation)"}
DETSYS_FRAC = 0.03   # placeholder for the detector systematics: a flat, fully correlated normalisation on the MC
# Dirt: neutrino interactions with the true vertex outside the active volume (the non-instrumented argon, the cryostat,
# the hall), a fully correlated 100% normalisation uncertainty on that MC component, as in earlier analyses.
DIRT_FRAC = 1.0


def is_dirt(df):
    """Boolean array: MC rows whose true neutrino vertex is outside the active volume (cosmics, NaN vertex: not dirt)."""
    d = cuts.dist_to_active_boundary(df.true_vtx_x, df.true_vtx_y, df.true_vtx_z)
    return np.isfinite(d) & (d <= 0)


def dirt_cov(x, dirt, bins, scale):
    """DIRT_FRAC normalisation covariance of the dirt rows (mask dirt) of the values x in bins, scaled by scale."""
    h = np.histogram(np.asarray(x, float)[np.asarray(dirt, bool)], bins)[0] * scale
    return DIRT_FRAC ** 2 * np.outer(h, h)


def load_weights(inputs, keep=None, nproc=None, groups=None):
    """The wgt table (else slimwgt) indexed like mcnu (NU_KEY), None if the
    inputs have neither. keep: an index of NU_KEY tuples to keep (rows are
    selected per file, so the full table is never in memory); groups: keep
    only the knobs of these syst_group()s."""
    files = dfio.expand_inputs(inputs)
    key = next((k for k in WEIGHT_KEYS if k in dfio.file_keys(files[0])), None)
    if key is None:
        return None

    def select(k, d):
        if k != key:
            return d
        d.index = d.index.set_names(NU_KEY)
        if groups is not None:
            d = d.loc[:, [syst_group(n) in groups for n in d.columns.get_level_values(0)]]
        return d if keep is None else d[d.index.isin(keep)]
    frames, _ = dfio.load(files, keys=[key], nproc=nproc, select=select)
    print("systematic weights: '%s' table, %d neutrinos x %d weights" % (key, *frames[key].shape))
    return frames[key]


def syst_group(name):
    if name == "Flux" or name.endswith("_Flux"):
        return "flux"
    if name.startswith("GENIE"):
        return "genie"
    if "Geant4" in name:
        return "g4"
    return name


def align_weights(sel, wgt):
    """The wgt rows of the candidates sel, index as sel; candidates without a weight row (cosmics) weigh 1."""
    W = wgt.reindex(pd.MultiIndex.from_frame(sel.reset_index()[NU_KEY].fillna(-1).astype(int))).fillna(1.0)
    W.index = sel.index
    return W


def syst_cov(W, cols, b, nbins):
    """Systematic covariance [candidates^2] between nbins bins: W the aligned
    weights (align_weights, as an array; cols its columns), b each
    candidate's bin (outside 0..nbins-1: not counted). Summed over the knobs,
    each as in syst_unc: multisim universes (mean outer product), cv / ps1 /
    ms1 (the larger shift), morph."""
    N, nom = bin_sums(W, b, nbins)
    return cov_from_sums(N, nom, cols)


def bin_sums(W, b, nbins):
    """(per-bin sums of the weight columns, per-bin candidate counts) for the candidates' bins b (outside: not counted);
    additive over candidate subsets, so a large sample can be summed in pieces (numu_cut_scan.py)."""
    from scipy import sparse
    ok = (b >= 0) & (b < nbins)
    M = sparse.csr_matrix((np.ones(ok.sum()), (b[ok], np.flatnonzero(ok))), shape=(nbins, len(b)))
    return np.asarray(M @ W, dtype=float), np.bincount(b[ok], minlength=nbins).astype(float)


def cov_from_sums(N, nom, cols):
    """syst_cov from bin_sums' output (summed over pieces)."""
    nbins = len(nom)
    C = np.zeros((nbins, nbins))
    knob = cols.get_level_values(0)
    for k in knob.unique():
        i = np.flatnonzero(knob == k); sub = list(cols[i].get_level_values(1)); V = N[:, i]
        if "cv" in sub:
            cv = V[:, sub.index("cv")]
            D = max((V[:, sub.index(t)] - cv for t in ("ps1", "ms1") if t in sub), key=lambda d: d @ d, default=None)
        elif "morph" in sub:
            D = V[:, sub.index("morph")] - nom
        else:
            U = V - nom[:, None]
            C += U @ U.T / U.shape[1]
            continue
        if D is not None:
            C += np.outer(D, D)
    return C


def syst_unc(sel, wgt, groups):
    """Fractional uncertainty per group on the rate of the candidates sel,
    summed within each label of groups (a Series over sel, e.g. the energy
    bin): DataFrame (label x group) plus "syst" (in quadrature) and "n" (MC
    candidates). Candidates without a weight row (cosmics) weigh 1."""
    W = wgt.reindex(pd.MultiIndex.from_frame(sel.reset_index()[NU_KEY].fillna(-1).astype(int))).fillna(1.0)
    W.index = sel.index
    N = W.groupby(groups.to_numpy()).sum()
    n = groups.value_counts()
    nom = n.reindex(N.index).astype(float)
    var = {}
    for s in N.columns.get_level_values(0).unique():
        v = N[s]
        if "cv" in v:
            d = np.maximum(abs(v.get("ps1", v.cv) - v.cv), abs(v.get("ms1", v.cv) - v.cv)) ** 2
        elif "morph" in v:
            d = (v.morph - nom) ** 2
        else:
            d = v.sub(nom, axis=0).pow(2).mean(axis=1)
        g = syst_group(s)
        var[g] = var.get(g, 0) + d
    out = pd.DataFrame({g: np.sqrt(var[g]) / nom for g in var})
    out["syst"] = np.sqrt(sum(var.values())) / nom
    out["n"] = nom
    return out


def n_signal_nu(p):
    """True signal neutrinos with at least one candidate in p."""
    s = p[cuts.is_signal_cat(p.cat)]
    return len(s.reset_index().drop_duplicates(NU_KEY))


def _binom(k, n):
    return 100 * np.sqrt(k / n * (1 - k / n) / n) if n else np.nan


def _row(name, p, nsel, nsig, pot):
    n = p.cat.value_counts().reindex(list(cuts.CATEGORY_LABELS)).fillna(0) / pot * 1e20
    nsp = cuts.is_signal_cat(p.cat).sum()
    return dict(cut=name, **n.rename(cuts.CATEGORY_LABELS), total=n.sum(),
                eff=100 * nsel / nsig if nsig else np.nan, eff_err=_binom(nsel, nsig),
                purity=100 * nsp / len(p) if len(p) else 0, purity_err=_binom(nsp, len(p)))


def cutflow(w, m, pot, chain):
    """Rates per 1e20 POT, eff and purity after each cut. Event-cut rows
    count true neutrinos (keeping them, before candidates); the rest count
    candidates. Every efficiency is over all true signal neutrinos."""
    nsig = cuts.is_signal_cat(m.cat).sum()
    rows, keep = [], pd.Series(True, index=m.index)
    events = [k for k in chain if k in cuts.EVENT_CUTS]
    for name in events:
        keep &= chain[name](m)
        rows.append(_row(name, m[keep], cuts.is_signal_cat(m.cat[keep]).sum(), nsig, pot))
    mask = pd.Series(True, index=w.index)
    for name, cut in [("all candidates", None)] + [(k, c) for k, c in chain.items() if k not in events]:
        if cut is not None:
            mask &= cut(w)
        p = w[mask]
        rows.append(_row(name, p, n_signal_nu(p), nsig, pot))
    return pd.DataFrame(rows).set_index("cut")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--inputs", nargs="+", required=True, help=".df files, directories or globs")
    ap.add_argument("-c", "--chain", nargs="+", default=["presel"], choices=list(cuts.CHAINS))
    ap.add_argument("--uboone-bdt", help="directory of the MicroBooNE BDT XMLs (needed by the uboone chains)")
    args = ap.parse_args()
    w, m, pot = load(args.inputs, args.uboone_bdt)
    pd.set_option("display.width", 250)
    for c in args.chain:
        print("\n[%s] candidates per 1e20 POT (sample %.3g POT); eff and purity in %%" % (c, pot))
        print(cutflow(w, m, pot, cuts.CHAINS[c]).T.round(1).to_string())


if __name__ == "__main__":
    main()
