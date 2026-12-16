# Catalog: what was searched, what was found, what failed

Regenerated after every scan by `src/export_public.py`, from `scan/ledger.json` and the per-tile detection
lists in `scan/tiles/`. Everything here is CC BY 4.0.

Times are BTJD (BJD_TDB − 2457000) with MJD alongside. Positions are ICRS degrees. TESS pixels are 21″.
Detections are integer-pixel positions, so a position is good to about ±10″.

## `searched_tiles.csv`: one row per TESScut tile searched

Each tile is a 120 × 80-pixel TESScut cutout (about 0.70° × 0.47°). It is streamed from MAST, binned to 3 h,
then searched with time-reversed controls. Nothing raw is stored.

| column | meaning |
|---|---|
| `tile_id` | `sSSS_C C_col_row`: sector, camera, CCD, cutout centre column and row |
| `sector`, `camera`, `ccd`, `col_center`, `row_center` | TESS pointing and cutout centre on the CCD |
| `ra_center`, `dec_center`, `ecl_lon`, `ecl_lat` | tile centre (ICRS; geocentric true ecliptic) |
| `ra_c1..4`, `dec_c1..4` | footprint corners (pixel-edge corners, counter-clockwise from pixel (0,0)) |
| `purpose` | `field` (blind search), `followup` (predicted position of a candidate in another sector), `third_sector` |
| `reason` | the field number in `refs/scan_fields.json`, or which candidate or link the tile followed up |
| `tref_btjd`, `tref_mjd` | reference epoch of the stack; detection positions are at this time |
| `cadence_s` | FFI cadence: 1800 s (S1–26), 600 s (S27–55), 200 s (S56+) |
| `n_frames`, `n_bins_3h`, `span_days` | frames streamed, 3-h bins kept, time span covered |
| `slow_rate_*`, `fast_rate_*` | the sky-motion ranges searched, in px/day and arcsec/hr |
| `reflex_px_day_50au` | parallactic (reflex) rate of a body at 50 au on this tile; it sets which distances each rate range reaches |
| `dist_fast_au`, `dist_slow_au` | approximate distances reached by the fast and slow ranges (reflex motion only; an object's own orbital motion shifts this by tens of per cent). Near opposition the fast range reaches about 30–180 au and the slow range about 180–1200 au; far from opposition both reach much closer. These are reach in *rate*; depth falls at the slow end (an object at 0.15 px/d gives ~4.5× less S/N than at 0.5 px/d; see docs/EXPERIMENTS.md, experiment A), so for faint objects the slow range's real distance reach is smaller |
| `fast_searched` | 1 if the fast range was searched on this tile |
| `n_det_stored`, `n_det_pass` | detections kept (S/N ≳ 5.5, after merging) and those passing the per-segment consistency test |
| `n_ctrl_stored`, `n_ctrl_pass` | the same for the time-reversed control search (the false-alarm baseline) |
| `n_cand_sn7`, `max_sn`, `max_sn_control` | detections at S/N ≥ 7; highest S/N in the search and in the control |
| `mb_streamed`, `date_searched` | data volume streamed; date searched |

`searched_tiles.reg` has the same footprints as a DS9 region file.

24 Galactic-plane fields searched by experiment C on 2026-12-16 are not in these tables: they have their own, in the
same format, in [`results/expC/catalog/`](../results/expC/catalog/). The daily scan skips them.

**Reading a null.** A tile with no surviving candidate means there is no moving source above S/N 7 in the
searched rate ranges that also passes the consistency test. Read it as "nothing brighter than roughly V ≈ 21"
only with the caveats in the top-level README. Depth was measured once, in the pilot, and not tile by tile.

## `candidates.csv`: every detection with S/N ≥ 7, and what happened to it

| column | meaning |
|---|---|
| `cand_id`, `tile_id`, `sector`, `regime` | identifier; tile; `slow` (0.15–1 px/d) or `fast` (1–6 px/d) |
| `sn`, `ra`, `dec`, `epoch_btjd`, `epoch_mjd` | stacked S/N and position at the tile's reference epoch |
| `x_px`, `y_px`, `vx_px_day`, `vy_px_day` | position and rate in the tile's pixel frame |
| `rate_arcsec_hr`, `pa_deg` | the same rate on the sky, with position angle east of north |
| `n_plausible_states` | how many of 40 000 sampled (distance, radial velocity) states give a bound orbit with q > 15 au, e < 0.9, i ≤ 60° |
| `dist_min_au`, `dist_max_au` | distance range of those states |
| `status` | pipeline status (see below) |
| `final_status` | the same, except a link that later failed its third-sector test shows as `no_link` |
| `known_*` | SkyBoT match (name, class, V, separation) when `status = known` |
| `n_followup_tiles`, `followup_sectors` | tiles searched or planned in other sectors |
| `n_link_pairs`, `n_links`, `n_control_pairs`, `n_control_links` | follow-up linking: pairs tried and passed, for the search and the control |
| `notes` | reason a candidate was dropped by hand, or how a link failed |

Status values:

- `implausible`: no orbit consistent with a distant solar-system object reproduces the motion.
- `unpredictable`: plausible orbits exist, but no released sector can cover the predicted positions with 3 tiles or fewer.
- `known`: matches a catalogued object.
- `followup`: still queued.
- `no_link`: followed up, nothing links.
- `linked`: see `links.csv`.
- `dropped`: removed by hand; see `notes`.

## `links.csv`: cross-sector links

Two-sector Lambert links (χ² < 4) and the outcome of their three-sector test. The three-sector test
predicts a third sector, searches it, and requires a chain with χ² < 12.6 for 6 dof. Links that pass go to
Pan-STARRS1 archival recovery, where at least 5 nights on one orbit are required.

## `summary.json`

Totals, thresholds, the rate grid, the meaning of each status, and the depth note, in machine-readable form.

## Raw evidence

- `scan/tiles/<tile_id>.json`: every detection kept for that tile (search and control) with S/N, rates,
  χ² and segment flag, plus the tile's full WCS header. Every number in these tables can be recomputed from these files.
- `scan/ledger.json`: the scan's complete state (fields done, candidates, follow-up plans, links, runs).
- `scan/reports/*.md`: the human-readable report from each run.
