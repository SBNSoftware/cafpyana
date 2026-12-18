# Wire-Cell dataframes

Makers for the SBND Wire-Cell reconstruction (`recTreeWireCell`) are in `makedf/wirecell.py`. No other `makedf`
module imports them, and on a CAF without the Wire-Cell tree they return empty frames, so non-Wire-Cell
analyses are unaffected.

## Makers

| maker | one row per | index |
|---|---|---|
| `make_wc_evtdf` | event (run, subrun, evt, `valid`, `n_nu`) | entry |
| `make_wc_nudf` | candidate: `T_tagger` + `T_kine` + `flash_both_tpc` (+ truth match on MC) | entry, nu_index |
| `make_wc_taggerdf`, `make_wc_kinedf` | candidate | entry, nu_index |
| `make_wc_kineparticledf` | particle in a candidate's `T_kine` list | entry, nu_index, kine_particle |
| `make_wc_tmatchdf` | candidate: matched `rec.mc.nu` index (MC only) | entry, nu_index |
| `make_wc_rundf`, `clusterdf`, `bundledf`, `flashdf`, `segmentdf`, `chargedf` | row of `Trun`, `T_cluster`, `T_bundle`, `T_flash`, `T_segment`, `T_rec_charge` | entry, row |
| `make_wc_pfdf` | row of `T_pf` (MC only) | entry, row |
| `make_wc_tabledf(f, group, leaves)` | row of any `wc.<group>` tree | entry, row |

Leaf lists default to those at the top of `makedf/wirecell.py`; missing leaves give NaN columns.

## Running

    python run_df_maker.py -c configs/wirecell.py -o my_wc_df -i <CAF files>

## Tests

    python analysis_village/wirecell/test_wirecell.py --wc <Wire-Cell CAFs> --plain <other CAFs> [--run-df-maker]

Checks isolation from the rest of `makedf`, row counts and indices against the tree on Wire-Cell files, and empty
frames with matching columns on plain CAFs. `--run-df-maker` also runs `configs/wirecell.py` (needs CVMFS).
