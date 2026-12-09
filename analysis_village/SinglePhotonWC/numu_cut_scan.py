#!/usr/bin/env python3
"""The coworker's numu CC selection (coworker_numucc.py) with our FV by default (10 cm, cathode 5 cm; --fv-margin 2
--cathode 4: theirs) and the numu_score cut loosened in
steps (--cuts; default 0.9, 0, -1, -3 and no cut): data / MC of the reco vertex z for each cut, and the data / MC
p-value as a function of the cut. Memory-light (stays well under 2 GB with the full MC): only the columns the selection
and the plots use are read, and the systematic weights are streamed in batches of files -- each batch's per-bin
per-universe sums are added for every cut and the batch dropped, so the weight matrix is never held whole.
  numu_cut_scan_nu_z.pdf        one coworker-style page (mimic) per cut, z 0-500 cm in 10 cm bins
  numu_cut_scan_nu_z_front.pdf  the same, z 0-60 cm in 2.5 cm bins
  numu_cut_scan_pvalues.png     p-value (statistics only and full flux + GENIE covariance) and data / prediction vs the cut
  numu_cut_scan.csv             the numbers
"No cut" (the last point) is the selection without any numu_score requirement.

  python analysis_village/SinglePhotonWC/numu_cut_scan.py --mc $MCDIR --onbeam $ONBEAMDIR --offbeam $OFFBEAMDIR \\
      -o numu_cut_scan/ [--pot-per-gate 4.814e12] [--cuts 0.9 0 -1 -3] [--flash-pe 0 2000 3000] [--contained] [--batch-files 25]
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
from analysis_village.SinglePhotonWC import cuts, cutflow, dfio, plot_data_mc as P  # noqa: E402
from analysis_village.SinglePhotonWC import coworker_numucc as CW  # noqa: E402

VARS = [("nu_z", "nu_z", np.arange(0.0, 510.0, 10.0), "Reco Neutrino Vertex z (cm)"),
        ("nu_z_front", "nu_z", np.arange(0.0, 60.1, 2.5), "Reco Neutrino Vertex z, front (cm)")]
WC_COLS = ["nu_x", "nu_y", "nu_z", "numu_score", "flash_time_us", "flash_pe", "match_isFC", "tmatch_idx"]
NU_COLS = ["true_E", "true_pdg", "true_isnc", "true_iscc", "true_vtx_x", "true_vtx_y", "true_vtx_z"]


def light_load(inputs, ismc, nproc):
    """(candidates with WC_COLS [+ NU_COLS truth], POT, off-beam gates): cutflow.load / plot_data_mc.load_data with only
    the columns used here, selected per file."""
    files = dfio.expand_inputs(inputs)
    keys = ["wc", "mcnu"] if ismc else ["wc", "hdr"]

    def select(k, d):
        if k == "wc":
            return d[[c for c in WC_COLS if c in d]]
        if k == "mcnu":
            return d[[c for c in NU_COLS if c in d]]
        return d
    fr, totals = dfio.load(files, keys=keys, nproc=nproc, select=select)
    w = fr["wc"]
    w["wc_valid"] = 1   # a candidate implies Wire-Cell output
    if ismc:
        m = fr["mcnu"]; m.index = m.index.set_names(cutflow.NU_KEY)
        w = w.join(m, on=cutflow.NU_KEY)
        return w, totals.pot.sum(), 0
    h = fr["hdr"]
    return (w, h.pot.sum(), h.noffbeambnb.sum()) if len(h) else (w, totals.pot.sum(), 0)


def weight_sums(inputs, mc, cut_masks, bin_of, nbins, batch, nproc):
    """{(cut index, variable): (per-bin per-universe sums, per-bin counts)} and the weight columns, streamed over the MC
    files batch by batch (rows of mc: its 'file' level = position in the file list)."""
    files = dfio.expand_inputs(inputs)
    key = next((k for k in cutflow.WEIGHT_KEYS if k in dfio.file_keys(files[0])), None)
    if key is None:
        return None, None
    fidx = mc.index.get_level_values("file").to_numpy()
    nukey = mc.reset_index()[cutflow.NU_KEY].fillna(-1).astype(int)
    acc, cols = {}, None
    for b0 in range(0, len(files), batch):
        rows = np.flatnonzero((fidx >= b0) & (fidx < b0 + batch))
        if not len(rows):
            continue
        keep = nukey.iloc[rows].copy(); keep["file"] -= b0   # batch-local file ids, as dfio.load numbers them

        def select(k, d, keep=pd.MultiIndex.from_frame(keep)):
            if k != key:
                return d
            d.index = d.index.set_names(cutflow.NU_KEY)
            d = d.loc[:, [cutflow.syst_group(n) in P.SYST for n in d.columns.get_level_values(0)]]
            return d[d.index.isin(keep)]
        fr, _ = dfio.load(files[b0:b0 + batch], keys=[key], nproc=nproc, select=select)
        wb = fr[key]
        if cols is None:
            cols = wb.columns
        Wb = wb.reindex(columns=cols).reindex(pd.MultiIndex.from_frame(keep)).fillna(1.0).to_numpy(np.float32)  # cosmics: 1
        del fr, wb
        for (ci, name), _ in [((ci, n), None) for ci in range(len(cut_masks)) for n, *_ in VARS]:
            b = np.where(cut_masks[ci][rows], bin_of[name][rows], -1)
            N, nom = cutflow.bin_sums(Wb, b, nbins[name])
            if (ci, name) in acc:
                acc[(ci, name)][0][:] += N; acc[(ci, name)][1][:] += nom
            else:
                acc[(ci, name)] = [N, nom]
        del Wb
        print("  weights: files %d-%d of %d" % (b0, min(b0 + batch, len(files)) - 1, len(files)))
    return acc, cols


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", nargs="+", required=True)
    ap.add_argument("--onbeam", nargs="+", required=True)
    ap.add_argument("--offbeam", nargs="+", required=True)
    ap.add_argument("-o", "--outdir", default="numu_cut_scan")
    ap.add_argument("--cuts", type=float, nargs="+", default=[0.9, 0.0, -1.0, -3.0], help="numu_score > cut; 'no cut' is always added")
    ap.add_argument("--fv-margin", type=float, default=cuts.FV_INSET, help="reco (and truth) FV margin from the walls [cm]; "
                    "default %g, our preselection's (the coworker's: 2)" % cuts.FV_INSET)
    ap.add_argument("--cathode", type=float, default=cuts.CATHODE_INSET, help="|x| > this [cm]; default %g, ours (the coworker's: 4)"
                    % cuts.CATHODE_INSET)
    ap.add_argument("--pot-per-gate", type=float, help="off-beam POT-equivalent per gate (coworker_numucc.py)")
    ap.add_argument("--batch-files", type=int, default=25, help="MC files per weight batch (memory vs speed)")
    ap.add_argument("--contained", action="store_true", help="+ Wire-Cell fully contained (match_isFC == 1) before the score cut")
    ap.add_argument("--flash-pe", type=float, nargs="+", default=[0.0], help="matched-flash PE > each value (0: none); every "
                    "numu_score cut is run at each, one line each in the summary")
    ap.add_argument("--no-dirt", action="store_true", help="no 100%% dirt normalisation uncertainty (the coworker's figure)")
    ap.add_argument("--no-syst", action="store_true")
    ap.add_argument("-j", "--nproc", type=int, default=2, help="reader processes (each holds a file; default 2 to keep memory low)")
    args = ap.parse_args()
    CW.FV_MARGIN, CW.CATHODE, CW.CONTAINED, CW.DIRT = args.fv_margin, args.cathode, args.contained, not (args.no_dirt or args.no_syst)
    os.makedirs(args.outdir, exist_ok=True)
    score_cuts = sorted(args.cuts, reverse=True) + [None]
    pes = sorted(set(args.flash_pe))
    combos = [(pe, c) for pe in pes for c in score_cuts]   # (flash PE cut, numu_score cut)

    mc, pot_mc, _ = light_load(args.mc, True, args.nproc)
    on, pot_on, _ = light_load(args.onbeam, False, args.nproc)
    off, _, gates = light_load(args.offbeam, False, args.nproc)
    if not (pot_on > 0 and gates > 0):
        sys.exit("no on-beam POT or off-beam gates in the hdr tables")
    sc_mc = pot_on / pot_mc
    pot_off = gates * (args.pot_per_gate or P.N_GATES_ON_PER_5E12POT * 5e12)
    sc_off = pot_on / pot_off
    print("MC POT %.4g, on-beam POT %.4g, off-beam %d gates = %.4g POT-equivalent" % (pot_mc, pot_on, gates, pot_off))
    # the selection without the score cut (the last CW stage is the score cut)
    mc, on, off = (d[CW.stages(d)[-2][1].to_numpy()] for d in (mc, on, off))   # every cut but the score cut
    print("selected without the score cut: MC %d, on-beam %d, off-beam %d candidates" % (len(mc), len(on), len(off)))

    masks = {k: [((d.numu_score > c).to_numpy() if c is not None else np.ones(len(d), bool)) & (d.flash_pe > pe).fillna(pe <= 0).to_numpy()
                 for pe, c in combos] for k, d in (("mc", mc), ("on", on), ("off", off))}
    bin_of, nbins = {}, {}
    for name, var, bins, _ in VARS:
        x = P.values(mc, var); nb = len(bins) - 1
        b = np.where(np.isfinite(x), np.searchsorted(bins, np.nan_to_num(x), "right") - 1, -1)
        bin_of[name], nbins[name] = np.where((b >= 0) & (b < nb), b, -1), nb
    acc, cols = (None, None) if args.no_syst else weight_sums(args.mc, mc, masks["mc"], bin_of, nbins, args.batch_files, args.nproc)

    rows = []
    pdfs = {name: PdfPages(os.path.join(args.outdir, "numu_cut_scan_%s.pdf" % name)) for name, *_ in VARS}
    for ci, (pe, c) in enumerate(combos):
        km, ko, kd = masks["mc"][ci], masks["off"][ci], masks["on"][ci]
        lab = ("numu_score > %g" % c if c is not None else "no numu_score cut") + (", flash PE > %g" % pe if pe > 0 else "")
        r = dict(flash_pe_cut=pe, cut=c if c is not None else np.nan, label=lab)
        for name, var, bins, xlabel in VARS:
            nb = nbins[name]
            cov = (sc_mc ** 2 * cutflow.cov_from_sums(*acc[(ci, name)], cols) if acc is not None else np.zeros((nb, nb)))
            cs, cf, ndf, nd, npred = CW.mimic(name, var, bins, xlabel, mc[km], off[ko], on[kd], sc_mc, sc_off, pot_on, pot_mc,
                                              pot_off, gates, None, args.outdir, pdf=pdfs[name],
                                              title="FV %g cm, cathode %g cm%s, %s" % (CW.FV_MARGIN, CW.CATHODE, ", fully contained" if CW.CONTAINED else "", lab), cov=cov)
            r.update({"%s_chi2_stat" % name: cs, "%s_chi2_full" % name: cf, "%s_ndf" % name: ndf,
                      "%s_p_stat" % name: stats.chi2.sf(cs, ndf), "%s_p_full" % name: stats.chi2.sf(cf, ndf),
                      "%s_data" % name: nd, "%s_pred" % name: npred, "%s_ratio" % name: nd / max(npred, 1e-9)})
        rows.append(r)
        print("%-42s full z: p %.3g (stat %.3g), data/pred %.3f | front: p %.3g (stat %.3g), data/pred %.3f" % (
            lab, r["nu_z_p_full"], r["nu_z_p_stat"], r["nu_z_ratio"], r["nu_z_front_p_full"], r["nu_z_front_p_stat"], r["nu_z_front_ratio"]))
    for p in pdfs.values():
        p.close()
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(args.outdir, "numu_cut_scan.csv"), index=False)

    # p-value and data / prediction vs the cut; "no cut" drawn one step below the loosest cut
    x = t.cut.to_numpy(float).copy()
    x[np.isnan(x)] = min(args.cuts) - 1.0
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 9), sharex=True, gridspec_kw=dict(height_ratios=[2, 1], hspace=0.06))
    shades = {"nu_z": ["#2a78d6", "#1a4f99", "#7fb0ea", "#0d2c57"], "nu_z_front": ["#eb6834", "#a8441d", "#f4a57f", "#6b2a10"]}
    for name, lab in (("nu_z", "z 0-500 cm"), ("nu_z_front", "z 0-60 cm (2.5 cm)")):
        for j, pe in enumerate(pes):
            k = (t.flash_pe_cut == pe).to_numpy(); col = shades[name][j % 4]
            tag = "%s%s" % (lab, ", PE > %g" % pe if pe > 0 else "")
            a.plot(x[k], t["%s_p_full" % name][k], "o-", color=col, label="%s: full cov." % tag)
            a.plot(x[k], t["%s_p_stat" % name][k], "o--", color=col, mfc="none", label="%s: stat. only" % tag)
            b.plot(x[k], t["%s_ratio" % name][k], "o-", color=col, label=tag)
    a.set_yscale("log")   # p-values span orders of magnitude
    a.axhline(0.05, color="#7a7974", lw=1, ls=":"); a.text(max(args.cuts), 0.05, " p = 0.05", va="bottom", ha="right", color="#7a7974")
    a.set_ylabel("data / MC p-value"); a.legend(fontsize=8.5, frameon=False, ncol=2); a.grid(alpha=0.3, ls=":")
    a.set_title("numu CC selection (FV %g cm, cathode %g cm%s): p-value vs the numu_score cut" % (CW.FV_MARGIN, CW.CATHODE, ", fully contained" if CW.CONTAINED else ""), loc="left", fontsize=12)
    b.axhline(1, color="k", lw=0.8); b.set_ylabel("data / pred. (total)"); b.grid(alpha=0.3, ls=":"); b.legend(fontsize=8.5, frameon=False, ncol=2)
    b.set_xlabel("numu_score > cut  (looser to the right; last point: no cut)")
    b.invert_xaxis()   # loosening to the right
    out = os.path.join(args.outdir, "numu_cut_scan_pvalues.png")
    fig.savefig(out, dpi=120, bbox_inches="tight"); plt.close(fig)
    print("wrote", out, "and the PDFs / CSV in", args.outdir)



if __name__ == "__main__":
    main()
