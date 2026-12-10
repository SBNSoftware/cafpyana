#!/usr/bin/env python3
"""Data / MC comparisons for the single-photon selection (cuts.py).

For each variable the selection cuts on (selection_variables; --variables for
others or all of VARIABLES), at the preselection: on-beam
data (points, Poisson errors) over the prediction, stacked by truth category
(MC, scaled to the on-beam POT) plus off-beam data (scaled to the on-beam
spills), with the prediction's uncertainty (MC statistics, flux and cross
section (GENIE) weights, a 3% MC normalisation as a detector placeholder, a 100% normalisation of the dirt (true
vertex outside the active volume)) as a hatched band and a data / prediction ratio
panel; chi2 with the full flux + cross-section covariance, and its p-value.
The x range is cut to the bins the stage's MC fills; no under/overflow bins,
the number of entries outside each range is printed. Linear axes.
chi2_explorer.html: interactive page to drop bins from each plot's chi2 and
see where it comes from (chi2_explorer.py).

Normalisation, read from the dataframes:
  MC        on-beam POT / MC POT. MC POT: histpotdf. On-beam POT: the sum of
            rec.hdr.pot in the hdr table (histpotdf if there is no hdr table)
  off-beam  on-beam POT / off-beam equivalent POT, the latter the number of
            off-beam BNB gates (sum of rec.hdr.noffbeambnb) x 5e12 /
            N_GATES_ON_PER_5E12POT (on-beam gates per 5e12 POT, so 4.76e12 POT per gate)
MC events already contain cosmics in the neutrino spill ("Cosmic /
unmatched"); off-beam data models the spills without a neutrino.

--area-norm: shape comparison; the prediction (MC + off-beam) is scaled to the
on-beam data total in each plot (blinded stages: to unit area). Works without
the POT / gate information: if hdr.pot or hdr.noffbeambnb is missing, the
off-beam share of the prediction is fitted to the on-beam data at preselection
(binned Poisson likelihood over FIT_VARIABLES, see fit_offbeam_fraction), or set with
--offbeam-frac. Those fit variables are then not an independent check.

Inputs: MC .df from configs/sp_mc.py (wc + mcnu + wcevt + wgt), data .df from
configs/sp_data.py (wc + wcevt + hdr). The MicroBooNE BDT XMLs are read from
UBOONE_BDT_DIR.

  python analysis_village/SinglePhotonWC/plot_data_mc.py \\
      --mc <MC dir or .df> --onbeam <on-beam dir or .df> --offbeam <off-beam dir or .df> \\
      -o data_mc_plots/ [--area-norm] [--fv-inset 5 --front-z]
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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis_village.SinglePhotonWC import cuts, dfio  # noqa: E402
from analysis_village.SinglePhotonWC import chi2_explorer, cutflow  # noqa: E402
from analysis_village.SinglePhotonWC.cutflow import add_numu_score, load as load_mc, numu_keys  # noqa: E402
from analysis_village.SinglePhotonWC.plot_selection import ENERGY_GROUPS, fs  # noqa: E402

plt.style.use(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dune.mplstyle"))

OFFBEAM_COLOR = "#a3a29d"
OTHER_COLOR = "#7f5bd5"   # the MC "other" group (no reconstructable photon, cosmic / unmatched)
UBOONE_BDT_DIR = "/home/nathanielerowe/claude-devcontainer/photons/bdt/for_claude"
N_GATES_ON_PER_5E12POT = 1.05104   # SBND BNB on-beam gates per 5e12 POT (gump/pot.py; loaddf.py on this branch multiplies)
POT_PER_OFFBEAM_GATE = 5e12 / N_GATES_ON_PER_5E12POT

def stages_for(chain_name=cuts.DEFAULT_CHAIN):
    """name: (cut chain, title): the preselection only (after the full chain the samples are too small to say much)."""
    return {"presel": (cuts.PRESELECTION, "Preselection")}


STAGES = stages_for(cuts.DEFAULT_CHAIN)

def _sp(col):
    """Single-photon-tagger column, NaN (not drawn) where the tagger did not run."""
    return lambda d: d[col].where(d.shw_sp_filled == 1)


def _n_vis_em(d):
    """EM showers above SECOND_EM_MAX in the candidate, attached or not (as no_second_em), capped at 2: the
    n_vis_em column, else (older dataframes) the leading one from E_em_1 / E_em_unclear_1 and the second
    from E_em_all_2 (E_em_2)."""
    if "n_vis_em" in d:
        return np.minimum(d.n_vis_em, 2)
    lead = np.fmax(d.E_em_1, d.E_em_unclear_1) if "E_em_unclear_1" in d else d.E_em_1
    second = d.E_em_all_2 if "E_em_all_2" in d else d.E_em_2
    return (lead.fillna(0) > cuts.SECOND_EM_MAX).astype(int) + (second.fillna(0) > cuts.SECOND_EM_MAX).astype(int)


def _mip(col):
    """make_wc_candidates track dQ/dx (T_rec_charge q / nq) in MIP units."""
    from analysis_village.SinglePhotonWC.make_wc_candidates import DQDX_MIP
    return lambda d: d[col] / DQDX_MIP


MAX_BINS = 20   # per variable: the selected MC sample is small (wider ranges: coarsened below)
LOG_Y = set()   # variables drawn with a log y axis (none since nue_score leaves out the -15 spike)
VARIABLES = [   # name, column or function of the candidate frame, bins, axis label; NaN entries are not drawn
    ("nu_x", "nu_x", np.linspace(-200, 200, 21), "reco vertex x [cm]"),
    ("nu_y", "nu_y", np.linspace(-200, 200, 21), "reco vertex y [cm]"),
    ("nu_z", "nu_z", np.linspace(0, 500, 21), "reco vertex z [cm]"),
    ("nu_z_front", "nu_z", np.arange(0, 60.1, 5), "reco vertex z, front of the detector [cm]"),   # --front-z
    ("q_min_wall_dist", "q_min_wall_dist", np.linspace(-10, 190, 21), "candidate charge nearest the AV walls [cm]"),
    ("shw_energy", "shw_sp_energy", np.arange(0, 2001, 100), "counted shower reco energy [MeV]"),
    ("shw_a68", "shw1_a68", np.arange(0, 40.1, 2), "counted shower 68% opening angle [deg]"),
    ("shw_lobe_sep", "shw1_lobe_sep", np.arange(0, 60.1, 3), "counted shower two-lobe angle [deg]"),
    ("shw_costheta", "shw1_dir_z", np.linspace(-1, 1, 21), "counted shower cos(θ) to the beam"),
    ("shw_back_dist", "shw1_back_dist", np.arange(0, 501, 25), "counted shower traced back to the AV wall [cm]"),
    # dQ/dx of the counted shower's stem (SP tagger, first 20 fit points from the vertex end, MIP units)
    ("shw_stem_dqdx", _sp("shw_sp_medium_dQ_dx"), np.arange(0, 5.01, 0.25), "shower stem median dQ/dx [MIP]"),
    ("shw_stem_dqdx_0", _sp("shw_sp_vec_dQ_dx_0"), np.linspace(0, 6, 21), "shower stem dQ/dx, 1st point [MIP]"),
    ("shw_stem_dqdx_1", _sp("shw_sp_vec_dQ_dx_1"), np.linspace(0, 6, 21), "shower stem dQ/dx, 2nd point [MIP]"),
    ("shw_stem_dqdx_2", _sp("shw_sp_vec_dQ_dx_2"), np.linspace(0, 6, 21), "shower stem dQ/dx, 3rd point [MIP]"),
    ("shw_stem_dqdx_max", _sp("shw_sp_max_dQ_dx_sample"), np.linspace(0, 6, 21), "shower stem max dQ/dx [MIP]"),
    ("shw_stem_dedx", _sp("shw_sp_vec_median_dedx"), np.arange(0, 10.01, 0.5), "shower stem median dE/dx [MeV/cm]"),
    # dQ/dx of tracks (make_wc_candidates._tracks)
    ("trk1_dqdx", _mip("trk1_dqdx"), np.linspace(0, 6, 21), "longest track median dQ/dx [MIP]"),
    ("mu1_dqdx", _mip("mu1_dqdx"), np.linspace(0, 6, 21), "longest μ-labelled track median dQ/dx [MIP]"),
    ("mu1_dqdx_start", _mip("mu1_dqdx_start"), np.linspace(0, 6, 21), "longest μ-labelled track dQ/dx, first 4 cm [MIP]"),
    ("mu1_end_ratio", "mu1_end_ratio", np.arange(0, 5.01, 0.25), "longest μ-labelled track: last 3 cm / median dQ/dx"),
    ("n_sp_showers", "shw_sp_n_20br1_showers", np.arange(-0.5, 6.5), "SP-tagger showers > 20 MeV at the vertex"),
    ("n_em", "n_em", np.arange(-0.5, 8.5), "EM particles in the candidate"),
    ("E_em_2", lambda d: d.E_em_all_2.fillna(0) if "E_em_all_2" in d else d.E_em_2.fillna(0),
     np.arange(0, 201, 10), "second EM shower energy (none: 0) [MeV]"),
    ("n_vis_em", _n_vis_em, np.arange(-0.5, 3.5), "visible EM showers > %g MeV (2: two or more)" % cuts.SECOND_EM_MAX),
    ("trk1_len", lambda d: d.trk1_len.fillna(0), np.arange(0, 201, 10), "longest track (none: 0) [cm]"),
    ("reco_Enu", "kine_reco_Enu", np.arange(0, 3001, 150), "reco neutrino energy [MeV]"),
    ("numu_score", "numu_score", np.arange(-6.4, 5.61, 0.8), "Wire-Cell νμ CC score"),
    ("numu_score_3af", "numu_score_3af", np.arange(-6.4, 5.61, 0.8), "Wire-Cell νμ CC score (round3af)"),
    ("numu_score_3af_nocorr", "numu_score_3af_nocorr", np.arange(-6.4, 5.61, 0.8), "Wire-Cell νμ CC score (round3af, no MC correction)"),
    # the candidates the nue tagger scored (-15 = not run: 93% of the preselection, left out); edge on the 2.5 cut
    ("nue_score", "nue_score", np.arange(-7.5, 8.76, 1.25), "Wire-Cell νe score (νe tagger run)"),
    ("ub_numu", "ub_numu", np.arange(-3.6, 4.01, 0.4), "uB νμ BDT"),
    ("ub_other", "ub_other", np.arange(-4.4, 3.01, 0.4), "uB other BDT"),
    ("ub_ncpi0", "ub_ncpi0", np.arange(-3.0, 3.51, 0.5), "uB NC π⁰ BDT"),
    ("flash_pe", "flash_pe", np.linspace(0, 20000, 21), "matched flash PE"),
    ("flash_time", "flash_time_us", np.linspace(0, 2.5, 21), "matched flash time [µs]"),
]
# more than MAX_BINS bins: MAX_BINS equal bins over the same range
VARIABLES = [(n, v, b if len(b) - 1 <= MAX_BINS else np.linspace(b[0], b[-1], MAX_BINS + 1), l) for n, v, b, l in VARIABLES]
assert all(len(b) - 1 <= MAX_BINS for _, _, b, _ in VARIABLES)
# the VARIABLES each cut of a chain acts on (wc_numu: the chain's numu score column, cuts.CHAIN_SCORES)
CUT_VARIABLES = {"fv": ["nu_x", "nu_y", "nu_z"], "wc_nue": ["nue_score"], "ub_numu": ["ub_numu"], "ub_other": ["ub_other"],
                 "ub_ncpi0": ["ub_ncpi0"], "narrow_shower": ["shw_a68"], "shower_e_min": ["shw_energy"],
                 "shower_e_max": ["shw_energy"], "one_shower": ["n_sp_showers"],
                 "no_second_em": ["n_vis_em"], "contained": ["q_min_wall_dist"], "back_traced": ["shw_back_dist"],
                 "flash_pe": ["flash_pe"]}


def selection_variables(chain_name=cuts.DEFAULT_CHAIN):
    """Names of the VARIABLES the cuts of cuts.CHAINS[chain_name] act on, in VARIABLES order."""
    names = {n for c in cuts.CHAINS[chain_name] for n in CUT_VARIABLES.get(c, [])}
    if "wc_numu" in cuts.CHAINS[chain_name]:
        names |= {n for n, v, _, _ in VARIABLES if v == cuts.CHAIN_SCORES[chain_name][1]}
    return [v for v in VARIABLES if v[0] in names]


def load_data(inputs, nproc=None, uboone_bdt=True):
    """On- or off-beam data: (candidates with the uB scores, POT from the hdr
    table, off-beam BNB gates)."""
    files = dfio.expand_inputs(inputs)
    frames, totals = dfio.load(files, keys=["wc", "wcevt", "hdr"] + numu_keys(files), nproc=nproc)
    w = add_numu_score(frames["wc"], frames, ismc=False)
    w["wc_valid"] = 1   # a candidate implies Wire-Cell output
    if uboone_bdt:
        from analysis_village.SinglePhotonWC import microboone_bdt
        w = w.join(microboone_bdt.score(w, UBOONE_BDT_DIR, nproc=nproc))
    hdr = frames["hdr"]
    if len(hdr):
        pot, gates = hdr.pot.sum(), hdr.noffbeambnb.sum()
    else:
        print("Warning: no hdr table (made without configs/sp_data.py?); POT from histpotdf, no off-beam gates.")
        pot, gates = totals.pot.sum(), 0
    return w, pot, gates


# variables whose preselection shapes fix the off-beam share when the gate count is unknown:
# cosmics enter from the top and leave little light in the beam window
FIT_VARIABLES = ["nu_y", "flash_pe", "numu_score"]


def fit_offbeam_fraction(mc, off, on):
    """Off-beam share f of the prediction minimising the summed Poisson
    deviance of the unit-area shapes (1 - f) MC + f off-beam vs on-beam over FIT_VARIABLES."""
    spec = {v[0]: v for v in VARIABLES}
    fs = np.linspace(0, 1, 201); chi2 = np.zeros(len(fs))
    for name in FIT_VARIABLES:
        _, var, bins, _ = spec[name]
        hm, ho, hd = (np.histogram(values(x, var), bins)[0].astype(float) for x in (mc, off, on))
        hm /= max(len(mc), 1); ho /= max(len(off), 1); n = len(on)   # per candidate, out-of-range ones included
        for i, f in enumerate(fs):
            p = np.maximum(n * ((1 - f) * hm + f * ho), 1e-9)
            chi2[i] += 2 * np.sum(p - hd + hd * np.log(np.where(hd > 0, hd / p, 1)))   # Poisson deviance
    return fs[np.argmin(chi2)]


def normalisation(mc, on, off, pot_mc, pot_on, gates_off, area_norm=False, offbeam_frac=None):
    """(MC weight, off-beam weight, description): POT and gate scaling, or,
    without that information and with area_norm, the off-beam share at
    preselection (offbeam_frac, else fitted) matched to the on-beam total."""
    if pot_on > 0 and gates_off > 0:
        pot_off = gates_off * POT_PER_OFFBEAM_GATE
        return pot_on / pot_mc, pot_on / pot_off, (
            "MC POT %.4g, on-beam POT %.4g, off-beam %d gates = %.4g POT-equivalent" % (pot_mc, pot_on, gates_off, pot_off))
    if not area_norm:
        sys.exit("No on-beam POT (hdr.pot / histpotdf) or no off-beam gates (hdr.noffbeambnb); make the data dataframes "
                 "with configs/sp_data.py, or use --area-norm for a shape-only comparison.")
    pm, po, pd_ = (df[cuts.passes(df, cuts.PRESELECTION)] for df in (mc, off, on))
    f = offbeam_frac if offbeam_frac is not None else fit_offbeam_fraction(pm, po, pd_)
    sc_mc, sc_off = (1 - f) * len(pd_) / max(len(pm), 1), f * len(pd_) / max(len(po), 1)
    line = ("no %s: off-beam share at preselection %s f = %.3f (MC weight %.4g, off-beam weight %.4g, "
            "matched to the on-beam preselection total)" % (
                "on-beam POT" if not pot_on > 0 else "off-beam gate count",
                "set" if offbeam_frac is not None else "fitted over %s:" % "/".join(FIT_VARIABLES), f, sc_mc, sc_off))
    print("Warning: " + line)
    return sc_mc, sc_off, line


def values(df, var):
    return np.asarray(var(df) if callable(var) else df[var], dtype=float)


SYST = ("flux", "genie")   # systematic groups in the band and the chi2 (cutflow.syst_group)


def trim_bins(bins, x):
    """bins cut down to the ones from the bin holding min(x) to the one holding max(x) (x in range)."""
    x = x[(x >= bins[0]) & (x < bins[-1])]
    if not len(x):
        return bins
    i0 = np.searchsorted(bins, x.min(), "right") - 1
    return bins[i0:np.searchsorted(bins, x.max(), "right") + 1]


def plot_one(name, var, bins, label, stage, title, mc, off, on, sc_mc, sc_off, out, blind, area_norm=False, W=None, axes=None):
    """W: (aligned weight array, its columns) of the SYST knobs for the rows of mc, or None (MC statistics
    only); with W also the cutflow.DETSYS_FRAC normalisation on the MC (detector placeholder). axes: (main, ratio)
    to draw into (no legend, nothing saved; fv_compare.py), else a new figure saved in out."""
    x_mc = values(mc, var); x_off = values(off, var)
    fin = np.isfinite(x_mc)
    bins = trim_bins(bins, x_mc[fin])   # the x range from the MC of the stage
    cov_fx = (sc_mc ** 2 * cutflow.syst_cov(W[0], W[1], np.where(fin, np.searchsorted(bins, np.nan_to_num(x_mc), "right") - 1, -1),
                                            len(bins) - 1) if W is not None else np.zeros((len(bins) - 1,) * 2))
    cov_det = np.zeros_like(cov_fx)
    if W is not None and not area_norm:   # detector placeholder: MC normalisation (no shape information, so not with area_norm)
        h = np.histogram(x_mc[fin], bins)[0] * sc_mc
        cov_det = cutflow.DETSYS_FRAC ** 2 * np.outer(h, h)
    if W is not None:   # dirt: 100% normalisation of the MC with the true vertex outside the active volume (shapes too)
        cov_det = cov_det + cutflow.dirt_cov(x_mc[fin], cutflow.is_dirt(mc)[fin], bins, sc_mc)
    mc, x_mc = mc[fin], x_mc[fin]; x_off = x_off[np.isfinite(x_off)]
    stacks, weights, labels, colors = [], [], [], []
    for lab, cats, col in ENERGY_GROUPS:   # the slide groups of the final shower-energy plot
        col = OTHER_COLOR if col == OFFBEAM_COLOR else col   # keep "other" apart from the off-beam grey
        m = mc.cat.isin(cats).to_numpy()
        stacks.append(x_mc[m]); weights.append(np.full(m.sum(), sc_mc)); colors.append(col)
        labels.append(lab)
    stacks.append(x_off); weights.append(np.full(len(x_off), sc_off)); colors.append(OFFBEAM_COLOR)
    labels.append("off-beam data")
    pred = sum(np.histogram(x, bins, weights=w_)[0] for x, w_ in zip(stacks, weights))
    var_pred = (np.histogram(x_mc, bins)[0] * sc_mc ** 2 + np.histogram(x_off, bins)[0] * sc_off ** 2)
    if not blind:
        x_on = values(on, var); x_on = x_on[np.isfinite(x_on)]; n_on = np.histogram(x_on, bins)[0]
    if area_norm:   # scale the prediction to the data total (blinded: to unit area)
        k = (n_on.sum() if not blind else 1.0) / max(pred.sum(), 1e-12)
        weights = [w_ * k for w_ in weights]; pred = pred * k; var_pred = var_pred * k ** 2; cov_fx = cov_fx * k ** 2
    cov = cov_fx + cov_det
    err = np.sqrt(var_pred + np.diag(cov))
    n_out = int(((x_mc < bins[0]) | (x_mc >= bins[-1])).sum() + ((x_off < bins[0]) | (x_off >= bins[-1])).sum())

    if axes is None:
        fig, (a, r) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.05))
    else:
        a, r = axes
    note, bins_out = "", None
    a.hist(stacks, bins=bins, weights=weights, stacked=True, color=colors, label=labels, edgecolor="white", linewidth=0.5)
    a.fill_between(bins, np.r_[pred - err, (pred - err)[-1]], np.r_[pred + err, (pred + err)[-1]], step="post",
                   facecolor="none", edgecolor="#3d3c39", hatch="////", linewidth=0,
                   label=("MC stat. + flux + xsec + dirt unc." if area_norm else "MC stat. + flux + xsec + det. + dirt unc.")
                   if W is not None else "MC stat. unc.")
    c = 0.5 * (bins[1:] + bins[:-1]); w_bin = np.diff(bins) / 2
    if blind:
        note = " (blinded)"
        r.text(0.5, 0.5, "blinded", transform=r.transAxes, ha="center", va="center", fontsize=fs(12), color="#b00020")
    else:
        n_out += int(((x_on < bins[0]) | (x_on >= bins[-1])).sum())
        a.errorbar(c, n_on, yerr=np.sqrt(n_on), xerr=w_bin, fmt="o", color="k", ms=5, label="on-beam data")
        ok = pred > 0
        # data and MC statistics on the diagonal, the flux + xsec covariance in full
        C = np.diag(np.maximum(n_on + var_pred, 1e-9)) + cov
        d = (n_on - pred)[ok]
        chi2 = float(d @ np.linalg.pinv(C[np.ix_(ok, ok)]) @ d)
        note = ("\n" if axes is not None else "      ") + "data / pred. %.2f, χ²/ndf %.0f / %d, p = %.2g" % (n_on.sum() / max(pred.sum(), 1e-9), chi2, ok.sum(),
                                                                       stats.chi2.sf(chi2, ok.sum()))
        r.errorbar(c[ok], n_on[ok] / pred[ok], yerr=np.sqrt(n_on[ok]) / pred[ok], xerr=w_bin[ok], fmt="o", color="k", ms=4)
        bins_out = chi2_explorer.entry(name, label, stage, title + (", shape only" if area_norm else ""), bins, n_on,
                                       [(lab, col, np.histogram(x, bins, weights=w_)[0]) for lab, col, x, w_ in zip(labels, colors, stacks, weights)],
                                       var_pred, cov_fx, cov_det, logy=name in LOG_Y)
    rel = np.where(pred > 0, err / np.maximum(pred, 1e-9), 0)
    r.fill_between(bins, np.r_[1 - rel, 1 - rel[-1]], np.r_[1 + rel, 1 + rel[-1]], step="post", color="#c9c8c3", alpha=0.6, linewidth=0)
    r.axhline(1, color="k", lw=1); r.set_ylim(0, 2); r.set_ylabel("data / pred.")
    r.set_xlabel(label)
    a.set_ylabel("area-normalised" if area_norm and blind else
                 "candidates / bin" if area_norm else "candidates / bin")
    if name in LOG_Y:
        pos = np.r_[pred[pred > 0], n_on[n_on > 0] if not blind else []]
        a.set_yscale("log")
        a.set_ylim(10 ** np.floor(np.log10(pos.min() / 2)) if len(pos) else 0.1, 3 * pos.max() if len(pos) else 10)
    else:
        a.set_ylim(bottom=0)
    a.set_title("%s%s%s" % (title, ", shape only" if area_norm else "", note), loc="left", fontsize=fs(13),
                color="#b00020" if blind else "k")
    if axes is not None:
        return n_out, bins_out
    h, l = a.get_legend_handles_labels()
    a.legend(h[::-1], l[::-1], fontsize=fs(12), loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)   # stack order
    fig.savefig(os.path.join(out, "%s_%s%s.png" % (stage, name, "_areanorm" if area_norm else "")), dpi=120, bbox_inches="tight")
    plt.close(fig)
    return n_out, bins_out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", nargs="+", required=True, help="MC .df files, directories or globs")
    ap.add_argument("--onbeam", nargs="+", required=True, help="on-beam data .df files, directories or globs")
    ap.add_argument("--offbeam", nargs="+", required=True, help="off-beam data .df files, directories or globs")
    ap.add_argument("-o", "--outdir", default="data_mc_plots")
    ap.add_argument("--area-norm", action="store_true", help="scale the prediction to the data total in each plot")
    ap.add_argument("--offbeam-frac", type=float, help="--area-norm without POT / gate info: off-beam share of the "
                    "prediction at preselection (default: fitted to the on-beam data)")
    ap.add_argument("-j", "--nproc", type=int, help="worker processes for reading the files and the BDT scoring (default: up to 8)")
    ap.add_argument("--variables", nargs="+", help="VARIABLES names, or all (default: the variables the --chain cuts act on)")
    ap.add_argument("--no-syst", action="store_true", help="MC statistics only in the band and the chi2 (no wgt table read)")
    ap.add_argument("--chain", default=cuts.DEFAULT_CHAIN, choices=list(cuts.CHAIN_SCORES),
                    help="selection (cuts.CHAINS); default %s (new Wire-Cell BDT weights, no uB numu BDT); "
                         "presel+uboone for productions with the shipped weights" % cuts.DEFAULT_CHAIN)
    ap.add_argument("--fv-inset", type=float, default=cuts.FV_INSET,
                    help="reco FV: vertex distance to the AV walls [cm] (default %g; the cathode inset and the signal "
                         "definition unchanged)" % cuts.FV_INSET)
    ap.add_argument("--front-z", action="store_true", help="also plot nu_z_front (0-60 cm, 5 cm bins)")
    args = ap.parse_args()
    cuts.FV_INSET = args.fv_inset
    stages = stages_for(args.chain)

    os.makedirs(args.outdir, exist_ok=True)

    mc, _, pot_mc = load_mc(args.mc, UBOONE_BDT_DIR, nproc=args.nproc)
    mc = mc[cuts.passes(mc, cuts.PRESELECTION)]   # every stage starts with it
    W = None
    if not args.no_syst:
        wgt = cutflow.load_weights(args.mc, keep=pd.MultiIndex.from_frame(mc.reset_index()[cutflow.NU_KEY].fillna(-1).astype(int)),
                                   nproc=args.nproc, groups=SYST)
        if wgt is None:
            print("no wgt / slimwgt table in the MC: MC statistics only")
        else:
            a = cutflow.align_weights(mc, wgt); W = (a.to_numpy(np.float32), a.columns); del wgt, a
    on, pot_on, _ = load_data(args.onbeam, args.nproc)
    off, _, gates_off = load_data(args.offbeam, args.nproc)
    sc_mc, sc_off, norm_line = normalisation(mc, on, off, pot_mc, pot_on, gates_off, args.area_norm, args.offbeam_frac)
    variables = (selection_variables(args.chain) if not args.variables else VARIABLES if args.variables == ["all"]
                 else [v for v in VARIABLES if v[0] in args.variables])
    if args.front_z:
        variables = variables + [v for v in VARIABLES if v[0] == "nu_z_front" and v not in variables]

    lines = ["reco FV: %g cm from the AV walls, %g cm from the cathode" % (cuts.FV_INSET, cuts.CATHODE_INSET), norm_line,
             "weights: MC %.4g, off-beam %.4g%s" % (sc_mc, sc_off, "; plots area-normalised" if args.area_norm else ""), ""]
    explorer = []   # per-bin numbers for chi2_explorer.html
    for stage in stages:
        chain, title = stages[stage]
        keep = cuts.passes(mc, chain).to_numpy()
        m, o, d = mc[keep], off[cuts.passes(off, chain)], on[cuts.passes(on, chain)]
        Wm = None if W is None else (W[0] if keep.all() else W[0][keep], W[1])
        blind = False
        pred = len(m) * sc_mc + len(o) * sc_off
        lines.append("%-7s MC %8.1f (signal %.1f)  off-beam %8.1f  prediction %8.1f  on-beam %s" % (
            stage, len(m) * sc_mc, cuts.is_signal_cat(m.cat).sum() * sc_mc, len(o) * sc_off, pred,
            "blinded" if blind else "%d  (data/pred %.3f)" % (len(d), len(d) / max(pred, 1e-9))))
        for name, var, bins, label in variables:
            if not callable(var) and var not in mc:
                print("skip %s: column %s not in the MC dataframe" % (name, var))
                continue
            n_out, e = plot_one(name, var, bins, label, stage, title, m, o, d, sc_mc, sc_off, args.outdir, blind, args.area_norm, Wm)
            if e is not None:
                explorer.append(e)
            if n_out:
                print("%s %s: %d entries outside the range, not drawn" % (stage, name, n_out))
    open(os.path.join(args.outdir, "normalisation.txt"), "w").write("\n".join(lines) + "\n")
    if explorer:
        chi2_explorer.write_html(explorer, os.path.join(args.outdir, "chi2_explorer.html"))
        print("wrote %s (open in a browser)" % os.path.join(args.outdir, "chi2_explorer.html"))
    print("\n".join(lines))
    print("wrote the plots to %s" % args.outdir)


if __name__ == "__main__":
    main()
