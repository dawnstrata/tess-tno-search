# Open TESS search for distant solar-system objects: coverage, candidates and null results

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25174858.svg)](https://doi.org/10.5281/zenodo.25174858)

A shift-and-stack search of public **TESS full-frame images** for trans-Neptunian objects (TNOs) and
more distant bodies. This repo records **every tile searched, every candidate above threshold, and what
happened to each one**, failures included. Anyone planning a similar search can see where we looked, how
deep, which signals turned out to be artifacts, and which methods saved time.

![coverage](catalog/coverage.png)

**Status as of 2026-12-14** (the catalog files update with every run; machine-readable totals in [`catalog/summary.json`](catalog/summary.json)):
- 133 TESScut tiles searched in Sectors 3–70 (78 blind fields, 55 follow-up tiles), about 43 deg².
- 132 candidates at S/N ≥ 7. None is a confirmed new object yet. Each candidate's outcome is in
  [`catalog/candidates.csv`](catalog/candidates.csv).
- Validation: the pipeline blindly re-found the dwarf-planet candidate **TESS TNO-2** (Han et al. 2026b).
  It recovered the object in Pan-STARRS1 archival data on 10–12 nights and fitted an orbit (a = 62.61 au,
  e = 0.450, i = 16.40°) matching the published one (62.645 au, 0.451, 16.400°).

## Using this if you are searching too

- **Avoid or deliberately re-search our fields.**
  - [`catalog/searched_tiles.csv`](catalog/searched_tiles.csv) and the DS9 file `searched_tiles.reg` give
    each tile's footprint, epoch, cadence, the rate ranges searched and the distances those reach.
  - A deeper or differently tuned search of the same tiles is a direct test of our nulls.
- **Check your candidates against ours.** Every S/N ≥ 7 detection is listed, including the ones we
  rejected, with position, epoch, sky rate and position angle.
- **Use our false-alarm baseline.**
  - Every tile was also searched with time reversed (a "control"), which no real moving object can pass.
  - Search and control counts are reported side by side, so you can see how often S/N ≥ 7 occurs by chance
    in TESS data.
- **Recompute anything.** `scan/tiles/*.json` holds every stored detection (S/N ≳ 5.5) for each tile,
  with its WCS header. The column definitions are in [`catalog/README.md`](catalog/README.md).

## What we learned that should make future searches faster

1. **Stream, bin and discard.** Each tile is streamed from MAST's TESScut, binned to 3 h in memory and
   searched. So far 74 GB has been streamed and 2.6 MB of results kept. A laptop can do this; you don't
   need disk for raw cutouts.
2. **Run a time-reversed control on every tile.**
   - In our data the controls produce about as many S/N ≥ 7 detections as the real search does
     (passing the consistency test: fast range 1639 control vs 1396 search; slow range 423 vs 373).
   - So at this depth a single-sector detection is weak evidence. The work that matters is linking
     detections across sectors.
3. **An orbit-plausibility cut is a sanity check, not a discriminator.**
   - It requires a bound orbit with q > 15 au, e < 0.9 and i ≤ 60° that reproduces the motion.
   - Search and control detections pass at similar rates (about 32% vs 39%).
4. **Rank fields by follow-up reach, not just by depth.**
   - A candidate can only be confirmed if another released sector re-observes its predicted position
     while the position is still tight.
   - Year-1 ecliptic fields mostly come back about 2 years later, by which time the predicted position
     has spread over about 2.6° × 1.5°.
   - Fields with a neighbouring sector within 60 days are the ones worth searching first (`plan()` in `src/scan.py`).
5. **Test a third sector before going to archival surveys.**
   - A two-sector link still leaves the orbit loose: about 3.5° of spread at the Pan-STARRS1 epoch.
   - That gives hundreds of thousands of Pan-STARRS1 transients and a linking step that never finishes.
   - A third TESS sector shrinks the spread to about 0.3°.
6. **Clusters of candidates in one tile are artifacts.**
   - One Sector 45 tile produced 9 slow candidates.
   - The top three all failed follow-up, so the rest were dropped (see `notes`).
   - A real S/N 14 object (C0118) would reappear in the adjacent sectors. It didn't.
7. **Match known objects before follow-up.** A SkyBoT query at the tile epoch (observatory code C57)
   identified the classical KBO Uni at S/N 42, plus several main-belt asteroids and a Jupiter Trojan.
8. **Practical points.**
   - Put a hard per-tile timeout on downloads and searches.
   - Don't let the laptop sleep mid-run; network reads hang after sleep.

## Method experiments

We also test ideas that might beat brute force, and publish the results whether or not they work:
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).
- **Experiment B (done): linking sub-threshold detections across sectors doesn't add depth.** TESS residual
  noise at S/N 5–7 is non-Gaussian, so a third-sector confirmation needs S/N ≈ 10. That's worse than the
  scan's single-sector threshold of 7.
- **Experiment A (done): comparing deep images between sectors to catch near-stationary objects only works for
  T ≲ 15.** Star-model and resampling residuals in a static TESS image are ~100× the photon noise and don't
  cancel between sectors, so nothing fainter than Pluto-class brightness can be found that way. By-product:
  the scan loses 1.7 mag of depth at its slowest rates (0.15 px/d) compared with 0.5 px/d.
- **Experiment C (done): Galactic-plane fields no TESS search had covered.** No new object in 24 fields, but
  plane fields are barely shallower (≤ 0.16 mag) with the Gaia star model and give 9× fewer false candidates, so
  they cost under half as much search time per field. The scan's zero weight for the plane is too harsh.

## Caveats

- **Depth.**
  - It was measured once, in the validation pilot: 50% recovery at V = 21.33 for injected sources
    (S/N ≥ 7 plus segment test) in one Sector 19 field.
  - Han et al. reach V ≈ 21.6 over all their fields.
  - Per-tile depth hasn't been measured, so read a null as "probably nothing brighter than V ≈ 21 in these
    rate ranges", not as a calibrated limit.
- **Precision.** Positions are integer pixels (21″), good to about ±10″.
- **Pipeline changes.**
  - The pipeline changed during the scan. One example: a frame error in the orbit-plausibility sampler
    was fixed on 2026-12-11.
  - Re-checks showed identical pass rates on the tiles searched before that, but candidates are not
    re-run when the code changes.
- **Known-object matching** only covers V < 22.5 within 60″.

## Repository layout

```
catalog/        public tables (CSV/JSON/DS9), regenerated each run; see catalog/README.md
scan/tiles/     per-tile detection lists + WCS (raw evidence)
scan/ledger.json, scan/reports/   full scan state and per-run reports
src/            pipeline: stream_cut, fastsearch, followup, link, scan, ps1_*, export_public, ...
results/        validation pilot outputs (known-object recoveries, injection-recovery, TNO-2 recovery)
refs/           field list (scan_fields.json), tile and region definitions
docs/NOTEBOOK.md   detailed lab notebook of the pilot and the scan's development
tools/          daily launcher (macOS launchd) and publish.sh, which pushes catalog/ + scan/ after every run
```

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/scan.py plan            # rank fields (writes refs/scan_fields.json)
.venv/bin/python src/scan.py run --hours 1   # search, follow up, link, report; updates catalog/
.venv/bin/python src/export_public.py        # rebuild catalog/ from scan/
```

Each run reads `scan/ledger.json` and continues where the last one stopped. Commits titled "Scan update …" come from that automatic publish step, so the git history is a dated log of the search. Pilot reproduction steps are
in `docs/NOTEBOOK.md`.

## Credit, license, citation

- Author: **Craig Walton** ([ORCID 0000-0003-2659-644X](https://orcid.org/0000-0003-2659-644X)). The
  pipeline was written with Claude (Anthropic).
- Method: follows the TESS shift-and-stack approach of Han et al. 2026b (arXiv:2611.18452).
- Code: MIT ([`LICENSE`](LICENSE)). Data products: CC BY 4.0 ([`LICENSE-DATA.md`](LICENSE-DATA.md)).
- Please cite using [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button). DOI for all versions
  (resolves to the latest): [10.5281/zenodo.25174858](https://doi.org/10.5281/zenodo.25174858); v0.1.0 itself:
  [10.5281/zenodo.25174859](https://doi.org/10.5281/zenodo.25174859).

Data: TESS full-frame images (NASA/MAST) via TESScut; Gaia DR3 (ESA); SkyBoT (IMCCE); Pan-STARRS1 (STScI/MAST).

Questions, independent checks, or a detection that matches one of ours: please open an issue.
