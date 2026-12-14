# Method experiments: trying to beat brute force

The daily scan is a straightforward shift-and-stack search. Here we test three ideas that might find large,
distant objects more efficiently or more deeply. Each experiment is reported whether it works or not, with
the numbers needed to judge it and the code to rerun it.

| | Idea | Status |
|---|---|---|
| **B** | Link sub-threshold detections (S/N 5.5–7) across sectors, then confirm with a forced stack in a third sector | **Done (2026-12-14): doesn't add depth with the current noise model**; details below |
| A | Recover near-stationary objects (the most distant ones) that the per-pixel median subtraction erases, by comparing deep per-sector images | planned |
| C | Target fields earlier surveys left uncovered (ecliptic crossings of the Galactic plane) with a bright-object sweep | planned |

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
