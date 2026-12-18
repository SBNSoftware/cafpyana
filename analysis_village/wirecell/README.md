# Wire-Cell dataframes

Dataframe makers for the SBND Wire-Cell reconstruction (`recTreeWireCell` in the flat CAFs) live in
`makedf/wirecell.py`. They are optional: no other `makedf` module imports them, so analyses that do not use
Wire-Cell are unaffected, and on a CAF without the Wire-Cell tree every maker returns an empty frame with the
usual columns (a one-time warning, no error), so configs with Wire-Cell makers also run on plain or mixed inputs.

## Makers

| maker | one row per | index |
|---|---|---|
| `make_wc_evtdf` | CAF event (run, subrun, evt, `valid`, `n_nu`) | entry |
| `make_wc_nudf` | neutrino candidate: `T_tagger` + `T_kine` + `flash_both_tpc` (+ truth match on MC) | entry, nu_index |
| `make_wc_taggerdf`, `make_wc_kinedf` | candidate (`wc_tagger_leaves(f)` lists every `T_tagger` leaf) | entry, nu_index |
| `make_wc_kineparticledf` | particle in a candidate's `T_kine` list | entry, nu_index, kine_particle |
| `make_wc_tmatchdf` | candidate: matched true neutrino (`tmatch_idx` indexes `rec.mc.nu`), MC only | entry, nu_index |
| `make_wc_rundf`, `make_wc_clusterdf`, `make_wc_bundledf`, `make_wc_flashdf` | row of `Trun`, `T_cluster`, `T_bundle`, `T_flash` | entry, row |
| `make_wc_segmentdf`, `make_wc_chargedf`, `make_wc_pfdf` | row of `T_segment`, `T_rec_charge`, `T_pf` (MC only) | entry, row |
| `make_wc_truthnudf`, `make_wc_truthtrackdf` | row of `T_truth_nu`, `T_truth_track` (MC only) | entry, row |
| `make_wc_tabledf(f, group, leaves)` | row of any `wc.<group>` tree | entry, row |

Each takes a list of leaves (defaults at the top of `makedf/wirecell.py`). Leaves missing from a file come out as
NaN columns with a warning, so frames from different productions concatenate. `entry` is the `recTree` entry.

## Running

    python run_df_maker.py -c configs/wirecell.py -o my_wc_df -i <CAF files>

`configs/wirecell.py` writes `hdr`, `mcnu`, `wcevt` and `wcnu`; copy it and add makers as needed.

## Tests

    python analysis_village/wirecell/test_wirecell.py --wc <Wire-Cell CAF(s)> --plain <CAF(s) without Wire-Cell> [--run-df-maker]

Checks that no other `makedf` module imports `wirecell`; that every maker returns a DataFrame; per Wire-Cell
file, the row counts against the tree (one `wcevt` row per `recTree` entry, `T_tagger` rows = sum of `n_nu`,
table rows = vector lengths), unique indices, candidates consistent between `T_tagger`, `T_kine` and the
particles, truth-match indices inside `rec.mc.nu`, and missing leaves / tables handled; on plain CAFs, that every
maker returns an empty frame with the same columns. `--run-df-maker` also runs `run_df_maker.py` with
`configs/wirecell.py` on all the files together (needs `makedf.makedf`, i.e. CVMFS; skipped otherwise). Exit
code 1 on any failure.
