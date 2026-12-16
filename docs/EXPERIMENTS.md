# Method experiments: trying to beat brute force

The daily scan is a straightforward shift-and-stack search. Here we test three ideas that might find large,
distant objects more efficiently or more deeply. Each experiment is reported whether it works or not, with
the numbers needed to judge it and the code to rerun it.

| | Idea | Status |
|---|---|---|
| **B** | Link sub-threshold detections (S/N 5.5–7) across sectors, then confirm with a forced stack in a third sector | **Done (2026-12-14): doesn't add depth with the current noise model**; details below |
| **A** | Recover near-stationary objects (the most distant ones) that the per-pixel median subtraction erases, by comparing deep per-sector images | **Done (2026-12-16): works only for T ≲ 15, brighter than every known TNO but Pluto**; details below |
| **C** | Target Galactic-plane fields no TESS search has covered | **Done (2026-12-16): no new object in 24 fields; plane fields cost less than half as much per field as the scan's own**; details below |

---

## Experiment C: Galactic-plane gaps

**Idea.**
- Ground-based surveys avoid the Galactic plane because it is crowded, so TNOs there are under-discovered.
  With the Gaia star model, TESS stacks work in crowded fields (TNO-2, found blind in the pilot, is 5° from the plane).
- The scan's field ranking gives |b| < 10° zero weight, and Han et al. 2026b searched only 1–6 px/d within 32° of
  the ecliptic (they did search the plane there). That leaves two kinds of field no TESS search has covered:
  - **G1**, |b| < 10°, |β| < 20°: ecliptic crossings of the plane, at slow rates (0.15–1 px/d);
  - **G2**, |b| < 10°, |β| > 32°: plane at high ecliptic latitude, at both rate ranges.
- Question: is a field there worth as much search time as the scan's usual off-plane fields?

**Method** ([`src/expC.py`](../src/expC.py), [`src/expC_known.py`](../src/expC_known.py)).
- 12 fields per group, ranked by the scan's own value-per-cost with the plane penalty removed, at most one per
  5°×5° cell, all with a second sector within 60 days (so candidates can be followed up).
- G1 fields all sit at the anticentre crossing (RA 79–101°, Dec +22–25°): the Sagittarius crossing (RA ≈ 270°,
  Dec ≈ −23°) has no second sector close in time. G2 fields are in Perseus/Cassiopeia (RA 50–53°, Dec +53–57°),
  Monoceros/Puppis (RA 102–126°, Dec −10 to −21°) and Vulpecula (RA 304°).
- The scan's full pipeline, unchanged (stream, star model, both rate ranges, time-reversed control, orbit
  plausibility, follow-up, Lambert link, third sector), in a separate ledger (`results/expC/`).
- Sensitivity check: every known TNO, Centaur and Jupiter Trojan with V < 21.5 inside every searched field tile
  (SkyBoT, from TESS), main scan and experiment C alike.

**Result** (field tiles only; detections at S/N ≥ 7 that pass the consistency test):

| | fields | search | control | trial-map scatter, fast / slow | plausible candidates per field | search time per field, incl. follow-up |
|---|---|---|---|---|---|---|
| main scan (off-plane) | 88 | 163 | 177 | 1.21 / 0.94 | 0.73 | 6.1 min (16 follow-ups still queued) |
| G1 plane × ecliptic | 12 | 2 | 12 | 1.41 / 1.08 | 0.08 | } 2.6 min |
| G2 plane, high β | 12 | 17 | 22 | 1.21 / 0.78 | 0.08 | } |

- **No new object.** Two candidates had plausible orbits:
  - C0004 (S/N 7.3, slow, 16–62 au) didn't link (0 of 22 pairs; control 0 of 25).
  - C0017 (S/N 9.0, slow, 184–229 au) linked to an S/N 7.1 detection in Sector 7 (χ² 0.8), then failed its third
    sector, S34 (0 of 9 chains; control 0 of 9). The link has e pegged at the 0.9 prior limit, a = 1,474 au and
    i = 58°, and both detections sit at the same trial velocity: the usual signature of a chance link.
- **Plane fields are not much shallower.** The scatter of the trial maps, which sets how far S/N is deflated, is
  16% higher in G1 (≈ 0.16 mag shallower) and no higher in G2.
- **They produce far fewer false candidates.** Only 1 in 12 plane fields gave a candidate with plausible orbits,
  against 3 in 4 off-plane. Most of the scan's cost is follow-up of such candidates, so a plane field costs 2.6
  minutes in total against 6.1 for an off-plane one.
- G1 shows fewer search than control detections (2 against 12; binomial p ≈ 0.01), a hint that crowded-field
  residuals aren't time-symmetric. With 12 tiles that's a note, not a result.
- **Known objects can't calibrate this.** The 88 off-plane tiles hold just 2 known TNOs/Centaurs with V < 21.5
  (Uni, V = 19.9, recovered; 2020 PE75, V = 21.4, missed), and the 24 plane tiles hold none. At the off-plane
  density we'd expect 0.5, so their absence says nothing either way.

**What it means.**
- Searching the plane costs no more depth worth mentioning, and less than half the time per field, so the scan's
  rule that plane fields are worthless (its "depth factor" of 0 for |b| < 10°) is wrong for the slow range and for
  |β| > 32°. Whether they hold more undiscovered objects can't be settled with 24 fields: the expected number of
  detectable objects in any 24 fields is well below one.
- **Adopted (2026-12-16):** the scan's field ranking now gives plane fields full weight (`src/scan.py`, `plan()`),
  and the 24 fields searched here are marked done in its ledger.
- **Lesson for other searches:** with a Gaia forward model, crowding is not the reason to skip the Galactic plane in
  TESS. The real limit there is follow-up geometry: the Sagittarius crossing has no closely spaced second sector.

**Outputs.** `results/expC/`: ledger, tile detection lists, run report, public-format catalog of these fields,
`summary.json` (the table above), `known_in_tiles.json` (the SkyBoT census).

---

## Experiment A: the near-stationary blind spot

**Idea.**
- The scan subtracts each pixel's median over the sector, so anything moving less than about one PSF in
  27 days (rate < 0.15 px/d) is erased along with the stars. Depending on the tile that means objects beyond
  ~60 au (slowest-reflex tiles) to ~1,100 au (fastest).
- Skip the median subtraction. Make one deep, star-subtracted image per sector, find point sources, and keep
  those that are absent at the same sky position in another sector of the same field. A faint star missing
  from Gaia appears in every sector; a TNO out to ~500 au moves ≥ 4 px in a year and does not.

**Method** ([`src/stationary.py`](../src/stationary.py)).
- Per sector: Gaia forward star model subtracted from every 3-h bin, spatial high-pass only, sigma-clipped
  weighted mean over the sector (clipping removes asteroid passages), Gaussian matched filter. S/N is measured
  against the robust *spatial* scatter, so faint-star confusion counts as noise.
- Every peak at S/N ≥ 5 is measured (forced, in each sector's own pixel frame, no resampling) at the same sky
  position in every other sector. "Unique" = at least 5σ brighter there than in each other sector, and below
  2.5σ in each. It must also pass the scan's 6-segment consistency test within its own sector.
- Control: the same procedure on negative peaks (holes). Real objects are only positive; subtraction residuals
  give both signs.
- Test field: the TNO-2 field (RA 82.6–83.3°, Dec 38.7–39.1°, near the Galactic plane), covered by Sectors 19
  (two cutouts), 59 and 73.
- Depth comparison on the same S73 tile: point sources planted in the pixels (a) static, through this method;
  (b) moving at 0.03–0.5 px/d, through the scan's own preprocessing and stack, forced at the true velocity.

**Result 1: the deep images are dominated by static structure, and it doesn't cancel between sectors.**

| sector | spatial scatter of the deep image (e⁻/s) | photon-noise level (e⁻/s) |
|---|---|---|
| S19 (cutout 1) | 2.50 | 0.018 |
| S19 (cutout 2) | 2.01 | 0.016 |
| S59 | 3.29 | 0.021 |
| S73 | 1.98 | 0.016 |

- The scatter is over 100× the photon noise: Gaia-model residuals plus stars below Gaia's limit.
- Between sectors that structure barely correlates (r = 0.4–0.6), so subtracting one sector from another doesn't
  remove it (difference scatter 2.4–4.3 e⁻/s). Even two overlapping cutouts of the *same* sector, identical
  pixels, differ by 1.9 e⁻/s, because the star model is fitted separately to each.
- Classic image differencing instead of the star model (warp sector B onto A, fit a 7×7 PSF-matching kernel,
  subtract) is worse: 3.7 e⁻/s between sectors (0.84 within one sector). TESS's undersampled PSF can't be
  resampled across sectors and cameras cleanly enough.

**Result 2: candidates match the control.**
- 35 positive "unique" sources passing the segment test against 29 negative ones. Requiring the source to be
  absent but not *negative* in the other sectors: 14 against 14. No excess; all are subtraction residuals.

**Result 3: depth.** TESS magnitude T from 15,000 e⁻/s at T = 10.

| method, motion | S/N per injected e⁻/s | flux for detection | T limit |
|---|---|---|---|
| this method, static (S/N 6 peak: 17/20 found) | 0.071 | 85 e⁻/s | 15.6 |
| this method, static (flagged unique: 16/20 at S/N 10, 19/20 at S/N 20) | 0.071 | 141 e⁻/s | 15.1 |
| scan stack, 0.5 px/d (S/N 7) | 2.17 | 3.2 e⁻/s | 19.2 |
| scan stack, 0.15 px/d (slow-regime lower edge) | 0.48 | 15 e⁻/s | 17.5 |
| scan stack, 0.10 px/d | 0.23 | 30 e⁻/s | 16.8 |
| scan stack, 0.06 px/d | 0.074 | 95 e⁻/s | 15.5 |
| scan stack, 0.03 px/d | 0.007 | 1,000 e⁻/s | 12.9 |

(Crowded tile near the Galactic plane, so all limits are shallower than in a typical field.)

**What it means.**
- The stationary method only beats the scan's own stack below ~0.06 px/d, and only for objects brighter than
  T ≈ 15. Every known TNO except Pluto is fainter than that (Makemake, the brightest after Pluto, is V ≈ 17).
  On this tile 0.06 px/d corresponds to ~2,900 au; nothing plausible that far is that bright.
- So experiment A cannot find anything new, and we did not run it beyond the test field.
- **A by-product for the scan itself:** the median subtraction costs depth well before 0.15 px/d. At the
  slow regime's lower edge an object gives 4.5× less S/N than at 0.5 px/d (1.7 mag shallower). The scan's
  `dist_slow_au` column is the distance reach for *bright* objects; for faint ones it is closer to the
  distance at ~0.3–0.5 px/d.
- **Lesson for other searches:** in TESS full-frame images, a static-sky template from other sectors is
  ~100× noisier than photon noise, because of star-model and resampling residuals. Searches for very distant,
  near-stationary objects in TESS need a within-sector method (motion is the only clean discriminant), and
  physics caps that: the signal of a 1–4 px drift scales roughly with the drift.

**Cost.** About 1 minute per sector per tile (star model + deep image) on 8 cores, no extra downloads beyond
the scan's own; the four-sector test field took 3.7 minutes.

**Outputs.**
- `results/stationary/tno2_field.json`: every peak, both signs, with forced fluxes in the other sectors.
- `results/stationary/tno2_field_deep.npz`: the deep images and masks.
- `results/stationary/inject_static.json`: injection recovery for this method.
- `results/stationary/scan_depth_s073.json`: the scan stack's S/N against drift rate.

---

## Experiment B: sub-threshold linking plus a third-sector forced stack

**Idea.**
- The scan keeps every detection down to S/N ≈ 5.5, but only follows up detections at S/N ≥ 7.
- An object at S/N 6 in each of two sectors is invisible to the scan, yet its two detections combined reach S/N ≈ 8.5.
- With Gaussian noise, linking two sectors and checking a third should gain about 0.4–0.6 mag of depth. That's
  roughly V ≈ 21.8–22, beyond Han et al.'s V ≈ 21.6.

**Method.**
- **Stage 1, catalog only** ([`src/subthresh.py`](../src/subthresh.py)):
  - For every stored detection with plausible orbits, sample those orbits and predict where they fall at the
    epoch of every later-sector tile.
  - Lambert-link it with each detection in the tiles the prediction lands on, using the same χ² < 4 and orbit
    priors as the scan.
  - Run the identical procedure with time-reversed control detections. Their links are false by
    construction, so they give the chance-link rate.
- **Stage 2, pixels** ([`src/subthresh_force.py`](../src/subthresh_force.py)):
  - For each link, sample the orbits consistent with it (Δχ² < 4) and choose the released sector where they
    fit on one tile.
  - Stream that tile and take the best stacked S/N along the predicted paths, within 1.5 px.
  - Mask bright-star residuals, and require the same 6-segment consistency test the scan uses.
  - Calibrate empirically: run the same statistic, with the same rules, at 300 random offsets in the same
    tile. p = (1 + number of offsets at least as high) / 301.
  - Measure detection efficiency by injecting sources along sampled orbits at a known stacked S/N.

**Stage 1 result** (150 tiles, Sectors 3–70):

| | detections (S/N ≥ 5.5, consistency test passed) | with plausible orbits | pairs tried | links | links per pair |
|---|---|---|---|---|---|
| search | 1,984 | 727 | 7,374 | 16 | 0.0022 |
| control | 2,258 | 820 | 4,918 | 5 | 0.0010 |

- **The apparent excess comes from one tile.** At the control rate we'd expect 7.5 search links; we see 16
  (Poisson P = 0.005).
  - Half of them come from one tile, `s004_13_1473_193`. It has four S/N 5.5–6.2 detections at four
    different places, all moving at the reflex rate of a ~45 au body. They link to each other combinatorially.
  - A single real object would be one source seen twice, not four sources pairing up.
  - Without that tile: 8 search links against 6.8 expected (P = 0.37). No excess.
- **No known TNOs among the endpoints.** None of the link endpoints is within 3′ of a known TNO in SkyBoT
  (V < 23.5). Several are within 1–2′ of main-belt asteroids, and so are the control links' endpoints.
- **Pegged eccentricity marks chance links.** 13 of 21 links have e at the 0.9 prior limit. Chance pairings
  are typically stretched to the most eccentric orbit allowed. The scan's one link (C0068), which failed its
  third-sector test, shows the same pattern.

**Stage 2 result** (best link: S4 + S31 → forced stack in S44; predicted position known to 0.03°):

- **At the prediction:** forced S/N 4.39, p = 0.43. No object.
- **False-alarm distribution:** across 300 offsets, median 4.0, 95th percentile 7.8, 99th percentile 10.0.
  This is with bright-star residuals masked (15% of the tile) and the consistency test applied.
- **Detection efficiency** (4 injection positions per level; 54 S/N per e⁻/s in this tile):

| injected stacked S/N | forced S/N recovered | recovered at p < 0.05 |
|---|---|---|
| 6 | 4.1, 4.2, 5.0, 6.7 | 0 / 4 |
| 8 | 4.1, 5.6, 5.7, 8.3 | 1 / 4 |
| 10 | 5.8, 7.6, 9.8, 10.1 | 2 / 4 |

- The other well-fitting links are in the table at the end of this section.

**Why it doesn't work, and what that implies.**
- The √N gain assumes Gaussian noise. TESS residuals at S/N 5–7 aren't Gaussian.
  - The time-reversed control finds as many detections as the real search at every S/N (across the scan, the
    fast range has 1,639 control vs 1,396 search detections passing the consistency test).
  - In a forced test with only a few hundred effective trials, the 99th percentile is already S/N 10.
- So a third-sector confirmation at p ≈ 0.01 needs S/N ≈ 10 in that sector. That's harder than the scan's
  own single-sector threshold. A real object at S/N 6 per sector can't be confirmed this way.
- The 6-segment consistency test also loses real sources at S/N ≈ 10: it rejected 2 of 4 injections.
- **Lesson for other searches:** at TESS depths, the limit on faint detection is non-Gaussian residual noise
  (star residuals, scattered light, asteroid trails), not the number of sectors combined. Effort is better
  spent cleaning each sector's residuals than stacking more sectors. A deeper multi-sector search would need
  a noise model that makes the control distribution Gaussian first.

**Cost.**
- Stage 1: 5 minutes on 8 cores for all 4,242 stored detections, with no downloads. It's cheap enough to run
  after every scan, and it does reproduce the scan's own link (C0068) from the catalog alone.
- Stage 2: about 2.5 minutes per link (one tile streamed), and about 10 minutes with the injection ladder.

**Outputs.**
- `results/subthresh/stage1.json`: every detection, pairs tried and links, search and control.
- `results/subthresh/stage2*.jsonl` and `stage2_injection_s044.json`: forced-stack results and the injection ladder.
- `stage2_v0_unmasked.jsonl`: the first version without star masking or the consistency test, kept to show
  why both were needed (its 99th percentile was 53).

### Stage 2 on every well-fitting link

All 8 links with e below the prior limit (7 search, 1 control), each tested in the released sector where its
predicted position is tightest. The random-offset percentiles are measured per tile, because the noise varies
from tile to tile.

| link (A → B) | type | 3rd sector | position spread | forced S/N | p | null 95th / 99th pct |
|---|---|---|---|---|---|---|
| s004_13_1473_193 (29,18) → s031_13_1776_247 | search | S44 | 0.03° | 4.39 | 0.43 | 7.8 / 10.0 |
| s004_13_1473_193 (25,74) → s031_13_1766_283 | search | S44 | 0.04° | 5.89 | 0.083 | 6.3 / 7.0 |
| s004_13_1473_193 (25,74) → s031_13_1776_247 | search | S44 | 0.01° | (prediction on a masked star residual) | 1 | 5.9 / 6.8 |
| s004_13_1473_193 (48,77) → s042_42_1355_1194 | search | S43 | 0.01° | 2.64 | 0.55 | 4.2 / 4.9 |
| s004_13_1297_194 → s042_42_1452_1657 | search | S43 | 0.01° | 3.23 | 0.54 | 5.6 / 7.6 |
| s004_13_1119_194 (Uni) → s042_42_1452_1657 | search | S43 | <0.01° | 2.48 | 0.56 | 5.0 / 6.0 |
| s043_11_2014_1071 → s070_22_105_443 | search | S42 | <0.01° | 4.00 | 0.053 | 4.0 / 4.7 |
| s004_13_1999_192 → s042_42_1414_1711 | **control** | S43 | 0.01° | 7.80 | 0.083 | 9.0 / 11.0 |

- **No link is confirmed.** None reaches p < 0.05.
- **The best search link is no better than the control.** The highest search p-values (0.053 and 0.083) are
  matched by the control link (0.083), which is false by construction.
- **Uni's chance link fails, as it should.** Uni's link to an unrelated S/N 5.8 blip predicts a position in
  S43 where nothing is found.
- **Experiment B therefore found no new object.** Combined with the injection ladder above, it would only have
  confirmed objects bright enough (S/N ≳ 10 in the third sector) for the regular scan to catch.
