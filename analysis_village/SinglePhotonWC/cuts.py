"""Signal definition, truth categories and reco cuts for the SBND inclusive
single-photon search with Wire-Cell.

Signal, adapted from the MicroBooNE inclusive photon-like LEE search (PRL,
doi:10.1103/89qs-4lcp):
  * exactly one reconstructable photon: true E >= 20 MeV, shower start >=
    SHOWER_INSET inside the TPC. No other such photon anywhere in the TPC;
    a pair < 20 deg apart is two photons (MicroBooNE counts it as one
    shower: MERGED_PAIRS_ARE_SIGNAL).
  * true vertex and shower start >= SIGNAL_FV_INSET = 10 cm inside the TPC
  * contained: no prompt photon >= 20 MeV escapes the TPC (or converts
    < SHOWER_INSET from its boundary), e.g. the other photon of a pi0
  * no primary muon or e+- (MicroBooNE allows muons < 100 MeV KE); any
    number of protons, charged pions and neutrons
Photons are the prompt ones: GENIE primaries and decay photons of primary
hadrons. Unlike MicroBooNE, single photons from outside the AV (dirt) are
background (category 12), as are those from 0-10 cm inside (category 11).

Truth columns come from make_truth.make_sp_truthdf; candidates join them on
(entry, tmatch_idx) and an unmatched candidate is cosmic. Reco cut chains
(PRESELECTION, UB_SELECTION) are applied in order by passes().
"""

import numpy as np
import pandas as pd

# --- Geometry and signal definition

ACTIVE_VOLUME = {"x": (-200.0, 200.0), "y": (-200.0, 200.0), "z": (0.0, 500.0)}  # cm, SBND TPC

PHOTON_E_MIN = 0.020         # GeV, true photon energy
SHOWER_INSET = 3.0           # cm, shower start from the TPC boundary for a visible photon
SIGNAL_FV_INSET = 10.0       # cm, FV for the signal vertex and photon conversion
MERGE_ANGLE = 20.0           # deg, photons closer than this are one shower (true_nshower)
MERGED_PAIRS_ARE_SIGNAL = False  # True: count showers (MicroBooNE), False: count photons

RESNUM_DELTA_1232 = 0        # genie::EResonance kP33_1232
ORIGIN_PRIMARY = 22          # true_shw1_origin of a GENIE-primary photon


def dist_to_active_boundary(x, y, z):
    """Signed distance [cm] to the active-volume boundary, positive inside
    (NaN for NaN coordinates)."""
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    b = ACTIVE_VOLUME
    d = np.minimum.reduce([
        x - b["x"][0], b["x"][1] - x,
        y - b["y"][0], b["y"][1] - y,
        z - b["z"][0], b["z"][1] - z,
    ])
    d[~(np.isfinite(x) & np.isfinite(y) & np.isfinite(z))] = np.nan
    return d


def _true_vtx_dist(df):
    return dist_to_active_boundary(df.true_vtx_x, df.true_vtx_y, df.true_vtx_z)


def true_in_active(df):
    return pd.Series(_true_vtx_dist(df) > 0, index=df.index)


def true_in_fv(df):
    return pd.Series(_true_vtx_dist(df) >= SIGNAL_FV_INSET, index=df.index)


def is_cosmic(df):
    """No true neutrino behind the row (never true in the truth table)."""
    m = df.true_E.isna()
    if "tmatch_idx" in df.columns:
        m |= df.tmatch_idx < 0
    return m


def n_visible(df):
    """Reconstructable showers (merged pairs as one) or photons."""
    return df.true_nshower if MERGED_PAIRS_ARE_SIGNAL else df.true_ngamma_rec


def one_shower_in_fv(df):
    """Exactly one visible photon in the TPC, its shower starting in the FV.
    true_ngamma_edge (converting 0.5-3 cm in) also counts as visible."""
    conv = dist_to_active_boundary(df.true_shw1_conv_x, df.true_shw1_conv_y, df.true_shw1_conv_z)
    return (n_visible(df) == 1) & (df.true_ngamma_edge == 0) & (conv >= SIGNAL_FV_INSET)


def contained(df):
    return df.true_ngamma_out == 0


def is_signal(df):
    return one_shower_in_fv(df) & true_in_fv(df) & contained(df) & (df.true_nmu == 0) & (df.true_ne == 0)


# --- Truth categories

CATEGORY_LABELS = {
    0: "1g: NC Delta->Ngamma",
    1: "1g: NC pi0",
    3: "1g: other",
    4: ">=2 visible photons",
    5: "0 showers",
    6: "Primary muon (CC numu)",
    7: "CC nue (primary e)",
    8: "True vertex outside the FV (< 10 cm in or outside the AV), not dirt 1g",
    9: "Cosmic / unmatched",
    11: "1g, vertex in the FV, conversion < 10 cm in",
    12: "1g from outside the AV (dirt)",
    13: "1g + escaping photon (not contained)",
}
SIGNAL_CATEGORIES = [0, 1, 3]


def is_signal_cat(cat):
    return cat.isin(SIGNAL_CATEGORIES)


def truth_category(df):
    """Integer category per row (CATEGORY_LABELS); first match wins."""
    o = df.true_shw1_origin
    sig = is_signal(df)
    nvis = n_visible(df)
    ncdelta = (df.true_isnc == 1) & (o == ORIGIN_PRIMARY) & (df.true_resnum == RESNUM_DELTA_1232)
    conds = [
        (is_cosmic(df), 9),
        (~true_in_active(df) & one_shower_in_fv(df), 12),
        (~true_in_fv(df), 8),   # every non-cosmic true vertex outside the FV, whatever the interaction
        (df.true_ne > 0, 7),
        (df.true_nmu > 0, 6),
        (sig & ncdelta, 0),
        (sig & (df.true_isnc == 1) & (o == 111), 1),
        (sig, 3),
        (one_shower_in_fv(df) & ~contained(df), 13),
        (nvis + df.true_ngamma_edge >= 2, 4),
        (nvis == 1, 11),
        (nvis == 0, 5),
    ]
    cat = pd.Series(-1, index=df.index)
    for m, c in reversed(conds):
        cat[m.fillna(False).astype(bool)] = c
    return cat


# --- Reco preselection (Wire-Cell candidate columns)
#
# Not cut, unlike MicroBooNE: the TGM/STM/light-mismatch flags (Wire-Cell
# makes no candidate from a flagged cluster; 0.04% effect), the > 15 cm
# main-cluster length (-20% signal, no purity gain) and >= 1 EM shower
# (implied by one_shower).

FV_INSET = SIGNAL_FV_INSET   # cm, from every AV face
CATHODE_INSET = 5.0          # cm, from the cathode (x = 0); purity 27% -> 32%


def reco_in_fv(df, inset=None):
    """inset: from the AV walls [cm], default FV_INSET (read at the call: plot_data_mc --fv-inset sets it)."""
    d = dist_to_active_boundary(df.nu_x, df.nu_y, df.nu_z)
    return pd.Series(d >= (FV_INSET if inset is None else inset), index=df.index) & (df.nu_x.abs() >= CATHODE_INSET)


# Cuts on true neutrinos (cutflow applies them to mcnu): wc_valid = 0 is a
# production failure, such events have no candidates.
EVENT_CUTS = {"wc_valid"}

def fv_cut(df):
    """A reconstructed vertex (has_vertex: the taggers ran; without one the
    vertex is a (0, 0, 0) placeholder, which reco_in_fv's cathode inset also
    removes) inside the FV."""
    return (df.has_vertex == 1) & reco_in_fv(df)


# All of the candidate's charge inside the FV walls: keeps the selection away from the edges, where the Nov30
# taggers use different measured boundaries for data and MC (curved FV, d50). Dataframes made before
# q_min_wall_dist fall back to Wire-Cell's match_isFC (its own boundary, a few cm from the walls).
CONTAIN_INSET = FV_INSET   # cm
_warned = set()


def charge_contained(df):
    """All of the candidate's charge >= CONTAIN_INSET from the AV walls (not the truth-level contained())."""
    if "q_min_wall_dist" in df:
        return df.q_min_wall_dist >= CONTAIN_INSET
    if "charge_contained" not in _warned:
        print("Warning: no q_min_wall_dist (dataframes before it): containment from match_isFC")
        _warned.add("charge_contained")
    return df.match_isFC == 1


SHOWER_CONTAIN_MIN = 0.9   # share of the leading shower's charge >= FV_INSET inside the AV walls


def shower_contained(df):
    """shw1_q_frac_in_fv >= SHOWER_CONTAIN_MIN (needs dataframes with shw1_q_frac_in_fv). Not in any chain: on the
    Nov8 selected events it keeps 80% of the signal and 87% of the background (350-1200 MeV: 77% / 91%)."""
    return df.shw1_q_frac_in_fv >= SHOWER_CONTAIN_MIN


FLASH_PE_MIN = 2000.0   # matched-flash PE


PRESELECTION = {
    "wc_valid": lambda df: df.wc_valid == 1,
    "fv": fv_cut,   # 10 cm from the walls, 5 cm from the cathode
    # a dim matched flash: mostly neutron- / photon-induced candidates from interactions outside the detector and
    # cosmics (Nov30: keeps 97% of the in-FV neutrinos, 99% of the signal, 70% of the out-of-FV, 57% of the cosmics)
    "flash_pe": lambda df: df.flash_pe > FLASH_PE_MIN,
    # Wire-Cell's fully-contained flag (its own measured boundary: the cluster's end points 3-6 cm inside it; 2026-12-08).
    # charge_contained (our 10 cm box, q_min_wall_dist) not applied: ~36% of the signal.
    "contained_fc": lambda df: df.match_isFC == 1,
}


# --- MicroBooNE reference selection (microboone_single_photon_selection.yaml)
#
# MicroBooNE numu / other / NC pi0 BDTs (ub_*, microboone_bdt.score, NaN =
# not evaluable, which fails the cut) plus the SBND Wire-Cell numu_score and
# nue_score (the latter replaces the MicroBooNE nue BDT: ~2x the signal at
# the same purity). The cuts are ANDed: the order only sets the per-stage
# plots (the two Wire-Cell scores first, then the MicroBooNE BDT cascade).

# Score thresholds per tuning. Tuned on the Nov18 sample (new vertexing),
# both file halves: eff x purity of the worse half, NC pi0 purity-first.
SCORE_CUTS = dict(wc_numu=-0.1, ub_numu=1.2, ub_other=-0.1, ub_ncpi0=0.05, wc_nue=6.5)
# With the numu_round3af numu score (numu_score_3af, numu_bdt.py) on wc_numu: retuned on the
# Nov24 sample (compare_numu_score.py, same figure of merit): eff 23.8%, purity 24.6%, against
# 23.5% / 25.3% for the shipped score retuned on the same grid (eff x purity 5.85 vs 5.95%).
SCORE_CUTS_NUMU3AF = dict(wc_numu=1.0, ub_numu=0.8, ub_other=-0.2, ub_ncpi0=0.05, wc_nue=6.5)
# Productions with the new Wire-Cell BDT weights in the chain (Nov30 MC: numu_round3af, new nue
# release): numu_score / numu_1_score etc. are the round3af values (the uB numu and other BDTs take
# them as inputs, trained on the shipped ones) and nue_score is on the new scale. No uB numu BDT
# (the round3af numu score covers it); wc_numu on numu_score_3af (the MC simulation correction
# applied, as the release requires); wc_nue and ub_other retuned. Tuned on Nov30 (eff x purity of
# the worse file half): eff 17.0%, purity 24.6% (eff x purity 4.19%); with the uB numu BDT kept
# and retuned 13.5% / 29.2% (3.95%); the old cuts on Nov30 3.8% / 31.8%.
SCORE_CUTS_NOV30 = dict(wc_numu=0.8, ub_numu=None, ub_other=-1.1, ub_ncpi0=0.05, wc_nue=2.5)
# No MicroBooNE BDTs (Nov30 on): the uB other BDT replaced by the lower shower energy edge
# SHOWER_E_MIN (most of what it removed is low-energy background), wc_numu on the round3af score
# without the simulation correction (numu_score_3af_nocorr). wc_numu and wc_nue as SCORE_CUTS_NOV30
# (still the best on the grid). Nov30: eff 15.1%, purity 33.5% (eff x purity 5.1%), against
# 17.0% / 24.6% (4.2%) for presel+uboone_nov30.
SCORE_CUTS_NOUB = dict(SCORE_CUTS_NOV30, ub_other=None)
# The uB other BDT back, no lower shower energy edge (the LEE region is low energy), wc_numu on
# numu_score_3af_nocorr. ub_other tightened from -1.1 for purity (best worse-half purity at >= 14%
# worse-half efficiency on the Nov30 grid; the score cuts do not separate the remaining pi0 background).
# Nov30: eff 14.1%, purity 27.1% (no tightening: 16.5% / 25.6%).
SCORE_CUTS_UBOTHER = dict(SCORE_CUTS_NOV30, ub_other=-0.8)
# Previous tuning (Nov14, on the Nov11 sample with the old vertexing)
SCORE_CUTS_NOV14 = dict(wc_numu=0.4, ub_numu=1.0, ub_other=0.2, ub_ncpi0=0.0, wc_nue=7.0)

WC_NUMU_SCORE_MAX = SCORE_CUTS["wc_numu"]
UB_NUMU_MIN = SCORE_CUTS["ub_numu"]     # MicroBooNE: 0.4
UB_OTHER_MIN = SCORE_CUTS["ub_other"]   # MicroBooNE: 0.2
UB_NCPI0_MIN = SCORE_CUTS["ub_ncpi0"]   # MicroBooNE: -0.05
WC_NUE_SCORE_MAX = SCORE_CUTS["wc_nue"]  # MicroBooNE's nue selection is nue_score > 7
BACK_DIST_MIN = 80.0   # cm; removes 24/25 dirt single photons for ~9% of signal (Nov8)
SECOND_EM_MAX = 20.0   # MeV; the SP tagger's shower threshold


def no_second_em(df):
    """No second EM shower above SECOND_EM_MAX anywhere in the candidate,
    attached to the main vertex or not (one_shower only counts showers
    Wire-Cell associated with the vertex); with E_em_all_2 (newer
    dataframes) also the unclear-link leftovers."""
    col = "E_em_all_2" if "E_em_all_2" in df else "E_em_2"
    return ~(df[col] > SECOND_EM_MAX)


# Narrow counted shower instead of the uB NC pi0 BDT: two photons merged into
# one shower are wide. Flat limit on the 68% charge opening angle; Nov18_2:
# eff 17.6 -> 21.3%, purity 22.9 -> 23.9% against the BDT > 0.05. The 2D
# version (energy-dependent limit + 1200 MeV cap, presel+uboone_shape2d)
# gains ~2-4 points of purity at ~1 point of efficiency.
SHOWER_A68_MAX = 10.0         # deg
# Upper cap on the counted shower: above it the background is merged high-energy
# pi0 pairs and CC nue electrons; little signal (Nov18_2: +0.9 pt purity).
SHOWER_E_MAX = 1200.0         # MeV
# Lower edge (presel+nov30_noub, in place of the uB other BDT); costs the signal below ~300 MeV
SHOWER_E_MIN = 350.0          # MeV
# 2D version
SHOWER_A68_AT_400MEV = 10.0   # deg
SHOWER_A68_SLOPE = 12.0       # deg per GeV of shw_sp_energy


def narrow_shower(df):
    """shw1_a68 < SHOWER_A68_MAX (no shape: passes)."""
    return ~(df.shw1_a68 >= SHOWER_A68_MAX)


def a68_limit(E):
    return SHOWER_A68_AT_400MEV + SHOWER_A68_SLOPE * (E - 400.0) / 1000.0


def narrow_shower_2d(df):
    """shw1_a68 below a68_limit(shw_sp_energy) and shw_sp_energy < SHOWER_E_MAX."""
    return ~(df.shw1_a68 >= a68_limit(df.shw_sp_energy)) & (df.shw_sp_energy < SHOWER_E_MAX)


def ub_selection(th=SCORE_CUTS, ncpi0="shape", numu="numu_score", ub_numu=True, ub_other=True, e_min=None):
    """ncpi0: "shape" (narrow_shower), "shape2d" (narrow_shower_2d) or "bdt"
    (the uB NC pi0 BDT). numu: the Wire-Cell numu score column of the wc_numu
    cut, numu_score (shipped weights) or numu_score_3af[_nocorr] (numu_bdt.py).
    ub_numu, ub_other: keep the uB numu / other BDT cut. e_min: lower shower
    energy edge [MeV] (shower_e_min, with the shape cuts)."""
    cap = {**({"shower_e_min": lambda df: df.shw_sp_energy >= e_min} if e_min else {}),
           "shower_e_max": lambda df: df.shw_sp_energy < SHOWER_E_MAX}
    pi0 = {"shape": {"narrow_shower": narrow_shower, **cap}, "shape2d": {"narrow_shower": narrow_shower_2d},
           "bdt": {"ub_ncpi0": lambda df: df.ub_ncpi0 > th["ub_ncpi0"]}}[ncpi0]
    return {
        "wc_numu": lambda df: df[numu] < th["wc_numu"],
        "wc_nue": lambda df: df.nue_score < th["wc_nue"],
        **({"ub_numu": lambda df: df.ub_numu > th["ub_numu"]} if ub_numu else {}),
        **({"ub_other": lambda df: df.ub_other > th["ub_other"]} if ub_other else {}),
        **pi0,
        # one EM shower > 20 MeV at the vertex passing the SP tagger's first check
        "one_shower": lambda df: df.shw_sp_n_20br1_showers == 1,
        # no shower labelled mu/pi/p: a second photon often gets a mu/pi start
        # segment, and one_shower does not count it
        "em_showers": lambda df: df.n_shower <= df.n_em,
        "no_second_em": no_second_em,
        # active volume behind the shower start along its axis; short for dirt
        "back_traced": lambda df: df.shw1_back_dist > BACK_DIST_MIN,
    }


UB_SELECTION = ub_selection()


CHAINS = {
    "presel": PRESELECTION,
    "uboone": UB_SELECTION,
    "presel+uboone": {**PRESELECTION, **UB_SELECTION},
    "presel+uboone_shape2d": {**PRESELECTION, **ub_selection(ncpi0="shape2d")},
    "presel+uboone_ncpi0bdt": {**PRESELECTION, **ub_selection(ncpi0="bdt")},
    "presel+uboone_nov14": {**PRESELECTION, **ub_selection(SCORE_CUTS_NOV14, ncpi0="bdt")},
    # the numu_round3af score in place of the shipped one, the thresholds unchanged
    "presel+uboone_numu3af_oldcuts": {**PRESELECTION, **ub_selection(numu="numu_score_3af")},
    "presel+uboone_numu3af": {**PRESELECTION, **ub_selection(SCORE_CUTS_NUMU3AF, numu="numu_score_3af")},
    # productions with the new Wire-Cell BDT weights (Nov30 MC on)
    "presel+uboone_nov30": {**PRESELECTION, **ub_selection(SCORE_CUTS_NOV30, numu="numu_score_3af", ub_numu=False)},
    # no MicroBooNE BDTs: the shower energy lower edge in place of the uB other BDT
    "presel+nov30_noub": {**PRESELECTION, **ub_selection(SCORE_CUTS_NOUB, numu="numu_score_3af_nocorr", ub_numu=False,
                                                         ub_other=False, e_min=SHOWER_E_MIN)},
    # the uB other BDT (tightened), no lower shower energy edge
    "presel+nov30_ubother": {**PRESELECTION, **ub_selection(SCORE_CUTS_UBOTHER, numu="numu_score_3af_nocorr",
                                                            ub_numu=False)},
}


# the selection the standard plots use: the new Wire-Cell BDT weights (Nov30 MC on), the uB other BDT,
# no lower energy edge. presel+nov30_noub has the 350 MeV edge instead; the shipped-weight selection
# stays as presel+uboone (Nov24 and earlier productions).
DEFAULT_CHAIN = "presel+nov30_ubother"

# score thresholds and numu score column per chain, for the plot labels (plot_selection.use_chain)
CHAIN_SCORES = {
    "presel+uboone": (SCORE_CUTS, "numu_score"),
    "presel+uboone_numu3af_oldcuts": (SCORE_CUTS, "numu_score_3af"),
    "presel+uboone_numu3af": (SCORE_CUTS_NUMU3AF, "numu_score_3af"),
    "presel+uboone_nov30": (SCORE_CUTS_NOV30, "numu_score_3af"),
    "presel+nov30_noub": (SCORE_CUTS_NOUB, "numu_score_3af_nocorr"),
    "presel+nov30_ubother": (SCORE_CUTS_UBOTHER, "numu_score_3af_nocorr"),
}


def passes(df, chain=PRESELECTION, upto=None):
    """Candidates passing the cuts of `chain`, through `upto` (inclusive)."""
    m = pd.Series(True, index=df.index)
    for name, cut in chain.items():
        m &= cut(df)
        if name == upto:
            break
    return m
