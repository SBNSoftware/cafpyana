"""Dataframe makers for the SBND Wire-Cell reconstruction (recTreeWireCell).

Optional: nothing else in makedf imports this module. On a file without the
Wire-Cell tree (or one of its tables) the makers return empty frames with the
usual columns, never None, so configs using them also run on plain CAFs.

Branches are "wc.<T_tree>.<leaf>", one vector per recTree entry. Per-candidate
frames are indexed by (entry, nu_index), tables by (entry, row). MC-only
tables (T_pf, T_match) are empty on data. Leaves missing from a
file give NaN columns. Units: Wire-Cell energies MeV, truth GeV, lengths cm.
"""

import warnings

import numpy as np
import pandas as pd

from pyanalib.pandas_helpers import loadbranches

WC_TREE = "recTreeWireCell"
WC_NU_LEVELS = ["entry", "nu_index"]
WC_ROW_LEVELS = ["entry", "row"]

# neutrino_type bits: 2 cosmic, 4 numu CC, 8 NC, 32 nue (0: no vertex)
wctaggerbranches = [
    "nu_x", "nu_y", "nu_z", "has_vertex", "neutrino_type",
    "cluster_id", "matched_flash_gid",
    "flash_time_us", "flash_pe", "flash_tpc",
    "match_isFC", "cosmict_flag", "numu_cc_flag", "photon_flag",
    "numu_score", "nue_score",
]
wckinebranches = [
    "kine_reco_Enu", "kine_reco_add_energy",
    "kine_nu_x_corr", "kine_nu_y_corr", "kine_nu_z_corr",
    "kine_pio_mass", "kine_pio_flag", "kine_pio_vtx_dis", "kine_pio_angle",
    "kine_pio_energy_1", "kine_pio_theta_1", "kine_pio_phi_1", "kine_pio_dis_1",
    "kine_pio_energy_2", "kine_pio_theta_2", "kine_pio_phi_2", "kine_pio_dis_2",
    "kine_energy_excluded", "kine_n_excluded", "kine_main_vertex_id",
]
wckineparticlebranches = [
    "kine_energy_particle", "kine_particle_type", "kine_energy_info",
    "kine_energy_included", "kine_particle_id", "kine_particle_is_shower",
    "kine_particle_cluster_id", "kine_particle_nseg", "kine_particle_pool",
]
wcrunbranches = [
    "nu_n_flashes", "nu_n_flashes_in_window", "nu_n_bundles", "nu_n_candidates",
    "beam_window_low_us", "beam_window_high_us",
]
wcclusterbranches = ["cluster_id", "is_main", "beam_flash", "fc", "tgm", "stm", "lm",
                     "npoints", "length_cm", "flash_time_us", "flash_pe"]
wcbundlebranches = ["gid", "reason", "nu_index", "n_main", "sel_cluster_id", "sel_length_cm",
                    "flash_time_us", "flash_pe"]
wcsegmentbranches = ["nu_index", "segment_id", "kine_index", "pdg", "flag_shower", "dirsign",
                     "length_cm", "ke_mev", "in_enu"]
wcchargebranches = ["x", "y", "z", "q", "rr", "nu_index", "sub_cluster_id"]
wcpfbranches = ["nu_index", "node_id", "parent_id", "depth", "pdg", "is_pseudo", "kine_index", "ke_mev"]
wcflashbranches = ["gid", "tpc", "time_us", "pe", "in_window", "flash_group", "nu_index"]
WC_TMATCH_COLUMNS = ["tmatch_idx", "tmatch_iou_q", "tmatch_iou_n"]
WC_EVT_COLUMNS = ["run", "subrun", "evt", "valid", "n_nu"]

_warned = set()


def _warn_once(key, msg):
    if key not in _warned:
        _warned.add(key)
        warnings.warn(msg, stacklevel=3)


def has_wc(f):
    return WC_TREE in f


def _wc_tree(f):
    if not has_wc(f):
        _warn_once("notree", "%s not in the file: the Wire-Cell makers return empty frames." % WC_TREE)
        return None
    return f[WC_TREE]


def _empty(columns, levels):
    if len(levels) > 1:
        index = pd.MultiIndex.from_arrays([np.array([], dtype=int)] * len(levels), names=levels)
    else:
        index = pd.Index(np.array([], dtype=int), name=levels[0])
    return pd.DataFrame({c: np.array([], dtype=float) for c in columns}, index=index)


def _index_by_nu(df):
    df = df.reset_index(level=1, drop=True).set_index("nu_index", append=True)
    df.index.names = WC_NU_LEVELS
    return df


def _nested_leaf(t, group, leaf, names):
    c = loadbranches(t, ["wc.%s.%s" % (group, leaf)]).wc[group][leaf]
    c.index.names = names
    return c


# --- Tables, index (entry, row)

def make_wc_tabledf(f, group, leaves):
    """Flat per-row leaves of wc.<group>."""
    t = _wc_tree(f)
    if t is None:
        return _empty(leaves, WC_ROW_LEVELS)
    keys = set(t.keys())
    br = {l: "wc.%s.%s" % (group, l) for l in leaves}
    have = [l for l in leaves if br[l] in keys]
    for l in leaves:
        if l not in have:
            _warn_once((group, l), "wc.%s.%s not in this file: NaN column." % (group, l))
    lenbr = "wc.%s..length" % group
    if lenbr in keys:
        n = t[lenbr].array(library="np").astype(int)
    elif have:
        n = np.array([len(x) for x in t[br[have[0]]].array(library="np")], dtype=int)
    else:
        _warn_once(("notable", group), "wc.%s not in this file: empty frame." % group)
        return _empty(leaves, WC_ROW_LEVELS)
    a = t.arrays([br[l] for l in have], library="np") if have else {}
    entry = np.repeat(np.arange(len(n)), n)
    row = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    cols = {l: (np.concatenate(a[br[l]]) if l in have and n.sum() else np.full(n.sum(), np.nan)) for l in leaves}
    return pd.DataFrame(cols, index=pd.MultiIndex.from_arrays([entry, row], names=WC_ROW_LEVELS))


def make_wc_rundf(f, leaves=wcrunbranches):
    return make_wc_tabledf(f, "Trun", leaves)


def make_wc_clusterdf(f, leaves=wcclusterbranches):
    return make_wc_tabledf(f, "T_cluster", leaves)


def make_wc_bundledf(f, leaves=wcbundlebranches):
    return make_wc_tabledf(f, "T_bundle", leaves)


def make_wc_segmentdf(f, leaves=wcsegmentbranches):
    return make_wc_tabledf(f, "T_segment", leaves)


def make_wc_chargedf(f, leaves=wcchargebranches):
    return make_wc_tabledf(f, "T_rec_charge", leaves)


def make_wc_flashdf(f, leaves=wcflashbranches):
    return make_wc_tabledf(f, "T_flash", leaves)


def make_wc_pfdf(f, leaves=wcpfbranches):
    return make_wc_tabledf(f, "T_pf", leaves)



# --- Per event and per candidate

def make_wc_evtdf(f):
    """One row per event: run, subrun, evt, valid, n_nu."""
    t = _wc_tree(f)
    if t is None:
        return _empty(WC_EVT_COLUMNS, ["entry"])
    names = {"wc.run": "run", "wc.subrun": "subrun", "wc.evt": "evt", "wc.valid": "valid",
             "wc.T_tagger..length": "n_nu"}
    df = t.arrays(list(names), library="pd").rename(columns=names)
    df.index.name = "entry"
    return df


def wc_tagger_leaves(f):
    """Every scalar T_tagger leaf."""
    t = _wc_tree(f)
    if t is None:
        return []
    keys = t.keys()
    head = "wc.T_tagger."
    nested = {k[len(head):].split("..")[0] for k in keys if k.startswith(head) and k.endswith("..idx")}
    return [k[len(head):] for k in keys
            if k.startswith(head) and ".." not in k and k[len(head):] not in nested]


def make_wc_taggerdf(f, leaves=wctaggerbranches):
    leaves = ["nu_index"] + [l for l in leaves if l != "nu_index"]
    return _index_by_nu(make_wc_tabledf(f, "T_tagger", leaves))


def make_wc_kinedf(f, leaves=wckinebranches):
    leaves = ["nu_index"] + [l for l in leaves if l != "nu_index"]
    return _index_by_nu(make_wc_tabledf(f, "T_kine", leaves))


def make_wc_kineparticledf(f, leaves=wckineparticlebranches):
    """One row per T_kine particle, index (entry, nu_index, kine_particle)."""
    levels = ["entry", "nu_index", "kine_particle"]
    t = _wc_tree(f)
    if t is None or "wc.T_kine.nu_index" not in t.keys():
        return _empty(leaves, levels)
    have = [l for l in leaves if "wc.T_kine.%s" % l in t.keys()]
    for l in leaves:
        if l not in have:
            _warn_once(("T_kine", l), "wc.T_kine.%s not in this file: NaN column." % l)
    if not have:
        return _empty(leaves, levels)
    # loadbranches reads one vector structure per call
    df = pd.concat([_nested_leaf(t, "T_kine", l, ["entry", "kine_row", "kine_particle"]) for l in have], axis=1)
    for l in leaves:
        if l not in have:
            df[l] = np.nan
    nu = loadbranches(t, ["wc.T_kine.nu_index"]).wc.T_kine.nu_index
    nu.index.names = ["entry", "kine_row"]
    df = df.join(nu, on=["entry", "kine_row"])
    df = df.reset_index(level="kine_row", drop=True).set_index("nu_index", append=True)
    return df.reorder_levels(levels)[leaves]


def make_wc_tmatchdf(f, level=3):
    """Best-matched true neutrino per candidate from T_match (MC only).

    tmatch_idx indexes rec.mc.nu (-1: no match); tmatch_iou_q / _n are the
    charge / point IoU. level 3 matches whole candidates.
    """
    t = _wc_tree(f)
    if t is None or "wc.T_match.level" not in t.keys():
        if t is not None:
            _warn_once("notmatch", "no wc.T_match in the file: empty truth-match frame.")
        return _empty(WC_TMATCH_COLUMNS, WC_NU_LEVELS)
    m = make_wc_tabledf(f, "T_match", ["level", "side", "obj", "nu_index", "truth_nu_idx"])
    m = m[m.level == level]
    reco = m[(m.side == 0) & (m.nu_index >= 0)]
    if not len(reco):
        return _empty(WC_TMATCH_COLUMNS, WC_NU_LEVELS)
    nested = pd.DataFrame({l: _nested_leaf(t, "T_match", l, ["entry", "row", "imatch"])
                           for l in ["match_obj", "match_iou_q", "match_iou_n"]})
    truth = m[m.side == 1].reset_index()[["entry", "obj", "truth_nu_idx"]]
    best = nested[nested.index.droplevel(-1).isin(reco.index)].xs(0, level="imatch")   # matches sorted by IoU

    out = reco[["nu_index"]].join(best)
    out = out.reset_index().merge(truth.rename(columns={"obj": "match_obj"}),
                                  on=["entry", "match_obj"], how="left")
    out = out.set_index(WC_NU_LEVELS)
    return pd.DataFrame({
        "tmatch_idx": out.truth_nu_idx.fillna(-1).astype(int),
        "tmatch_iou_q": out.match_iou_q,
        "tmatch_iou_n": out.match_iou_n,
    })


def _flash_both_tpc(f):
    """flash_both_tpc: 1 if the candidate's flash group has a flash in each TPC."""
    tag = make_wc_taggerdf(f, ["matched_flash_gid"])
    fl = make_wc_tabledf(f, "T_flash", ["gid", "tpc", "flash_group"]).reset_index("row", drop=True)
    if fl.flash_group.isna().all():
        return pd.DataFrame({"flash_both_tpc": np.full(len(tag), np.nan)}, index=tag.index)
    ntpc = fl.groupby(["entry", "flash_group"]).tpc.nunique().rename("ntpc")
    fl = fl.join(ntpc, on=["entry", "flash_group"]).set_index("gid", append=True)
    fl = fl[~fl.index.duplicated()]
    both = tag.join(fl.ntpc, on=["entry", "matched_flash_gid"]).ntpc
    return (both >= 2).astype(int).rename("flash_both_tpc").to_frame()


def _is_mc(f):
    try:
        return bool(loadbranches(f["recTree"], ["rec.hdr.ismc"]).rec.hdr.ismc.iloc[0])
    except Exception:
        return False


def make_wc_nudf(f, tagger_leaves=wctaggerbranches, kine_leaves=wckinebranches, include_tmatch=None):
    """T_tagger + T_kine + flash_both_tpc per candidate, plus the truth match on MC."""
    tag = make_wc_taggerdf(f, tagger_leaves).join(_flash_both_tpc(f))
    kine = make_wc_kinedf(f, kine_leaves)
    df = tag.join(kine.drop(columns=[c for c in kine.columns if c in tag.columns]), how="left")
    if include_tmatch is None:
        t = _wc_tree(f)
        include_tmatch = t is not None and _is_mc(f) and "wc.T_match.level" in t.keys()
    if include_tmatch:
        df = df.join(make_wc_tmatchdf(f), how="left")
        df["tmatch_idx"] = df.tmatch_idx.fillna(-1).astype(int)
    return df
