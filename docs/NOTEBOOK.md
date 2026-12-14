# TESS archival TNO search — validation pilot (2026-12-09/10: Gaia star model, cross-sector linking, Pan-STARRS1 recovery)

**Goal.** Before searching public data for new distant objects, build a shift-and-stack pipeline and
prove it works. That means recovering *known* TNOs blind in TESS full-frame images, measuring how
often it raises false alarms, and measuring how faint it can see. This follows the method behind the
Dec 2026 Claude / MIT dwarf-planet candidate "TESS TNO-2" (Han et al. 2026b, arXiv:2611.18452; Anthropic
blog "new-dwarf-planet-hidden-in-public-data"). (The paper is not redistributed here; see arXiv.)

![summary](../results/pilot_summary.png)

## Results (after the Gaia/TGLC upgrade, same day)

The default preprocessing now subtracts a **Gaia DR3 forward model of every star with G<20**, a
TGLC-style shared oversampled ePSF fitted per 3-h bin (`src/starmodel.py`). It also masks pixels
around saturated stars. The old donut-median pipeline is kept as `--baseline`.

| Test | Pilot (donut + PCA) | **Gaia model + PCA (default)** |
|---|---|---|
| Blind 2003 VS2, V=19.6 (S19 1-4, b=−1.2°) | #1 after vetting, S/N 19.5; best control 6.0 | **#1, S/N 29.4; best control 6.1** |
| Blind Chaos, V=20.8 (S19 1-4, b=−0.3°) | #1, S/N 8.5; best control **8.0** | **#1, S/N 10.3; best control 6.2** |
| TNO-2 field (b≈+3°), no known object | best control 6.5 | nothing ≥7 in search; best control **8.5** (variable stars) |
| Injection-recovery V₅₀ (S/N≥7 + segment test, 84 sources) | 20.68 | **21.33** (58% at V=21.28) |
| Han et al. 2026b (all fields) | | 21.57 |

The gap to the MIT search shrinks from ~0.9 mag to **~0.25 mag**. The Gaia model alone gives about
+50% S/N on 2003 VS2.

Other things found while testing variants:
- **Keeping the donut median after the Gaia model does not help.** It gives V₅₀ 21.28 (21.09 at
  S/N≥8) against 21.33 without it. Without the donut, the median-subtracted residual keeps more of
  a slow mover's flux. The cost is that variable stars survive: in the TNO-2 field the
  best passing control rises to 8.5 (6.5 for the baseline).
- **Masking around saturated stars is required with the Gaia model.** The model cannot fit
  saturated stars. A T=4.9 star in the Chaos field left residual streaks at S/N 20–34 that
  hid Chaos entirely. Masking discs of radius 3+2.5·(8−T) px plus the bleed column of each T<7 star
  costs 5–6% of pixels and restores Chaos at S/N 10.3.
- **Non-maximum suppression bug (fixed).** `stack_search` kept only the single best pixel per
  velocity, so a brighter artefact anywhere in the tile hid a real object. It now keeps the top 6 local
  maxima (5×5 NMS) per velocity.
- Bright-end completeness plateaus at ~75–83%. About 1 in 5 injections lands on a residual or a masked
  star and fails the segment test. This is a real loss of sky area in the galactic plane.

**What this means.**
1. The method works end-to-end. It finds real TNOs blind in some of the most crowded TESS fields, and
   with the Gaia model it now sits **~0.25 mag** shallower than the MIT search.
2. That is still not deep enough to beat MIT on their own fields. Their new objects are V=20.8–22.1,
   and our 50% point is 21.3. New finds would have to come from fields or rates they did not search,
   or from combining sectors (see below).
3. **A single-sector detection cannot be trusted in the galactic plane.** Control false alarms reach
   S/N 8.5. Anything real must link across ≥2 sectors and be recovered in ground archives.
4. The pilot's unexplained S/N 9.1 detection in the 2003 VS2 cutout falls to S/N 6.7 with the Gaia
   model. It was a star residual, not a candidate. The new #2 in that cutout (S/N 8.2, v=(−3.1, −0.9) px/d)
   is a trial track that crosses 2003 VS2's track at t≈+8.5 d. It is a partial alias of VS2, not a new object.

## Cross-sector linking (`src/link.py`, `src/run_link.py`)

The linker follows Han et al. 2026b §2.4. Each detection gives a position at its sector's reference epoch and the
mean pixel motion of its track. For a pair of detections in two sectors, the linker varies the two
observer-to-object distances (8–400 au). For each pair of distances it solves Lambert's problem (short way,
barycentric, light-time included, observer at Earth's centre). The resulting orbit predicts the four motion
components, which are compared with the measured ones at σ=0.05 px/d. A pair links if χ²<4 and the orbit is
bound and prograde, with e<0.9, q>15 au and i≤60°. Both members need S/N≥5.5 and one needs S/N≥6.5.

Every accepted pair link is then tried against **every detection in a third sector**, using one orbit through
all three. The fit has 2 free distances and 8 observables (6 motion components plus the 2-D position in the
middle sector, σ=0.4 px), so 6 degrees of freedom; a chain is accepted if χ²<12.6 (p=0.05).
Pair-level links are not reliable enough on their own (below), so the triplet stage is needed.

**Test on exact ephemerides (`src/test_link.py`).** Feeding in Horizons positions and rates for 2003 VS2
and Chaos in S19, S45 and S73 returns their distances to 0.01 au and χ²<0.1. The three-sector orbits
reproduce JPL's: VS2 a=39.41, e=0.076, i=14.79°; Chaos a=45.75, e=0.104, i=12.04°.

**Blind test: 7 tiles in S19, S45 (Nov 2021, 10-min cadence) and S73 (Dec 2023, 200-s cadence).**
Each sector has one tile along each object's track; S19 also has the TNO-2 field tile.

| | Result |
|---|---|
| Single-sector recovery | VS2 is #1 in S19 and S73 (S/N 29, 27). In S45 it is at S/N 26 but **fails the segment test** (χ²=2.8 against a 2.5 limit). Chaos is #1, #2 and #1 (S/N 10.3, 7.2, 8.3). |
| Pair links among search detections | 4 of 1,441 pairs. Chaos S19↔S45 χ²=0.30. VS2 S19↔S73 χ²=1.65, **a=39.8, e=0.07, i=14.8**, which is right from two sectors alone. Two links are spurious: VS2 paired with an S/N 5.7 noise detection 19 px away. |
| Same-object pairs linked | 2 of 4. Chaos S19↔S73 and S45↔S73 miss at χ²=5.5 and 5.4, because its S73 rate is 0.12 px/d off (Han et al. link 79%). |
| Pair links involving a control detection | 4 of 2,224, i.e. **1.8×10⁻³ per pair** (Han et al.: 1×10⁻⁴). Every one pairs a real or strong detection with an S/N 5.6–8.9 partner. |
| **Three-sector chains** | **1 accepted out of 417: Chaos S19→S45→S73, χ²=6.0 (6 dof), a=45.0, e=0.13, i=12.1°, q=39.2, middle-sector position predicted to 0.07 px.** Next best χ²=92. **0 of 272 chains containing a control detection pass.** The spurious VS2 pair chains reach χ²≥218. |

What this means:
- Pairs alone are not trustworthy when one member is a real object. A real detection has a physically consistent rate,
  so any weak detection with a compatible rate links to it, and two sectors put almost no constraint on position. Broken
  down by pair type:

  | Pair type | Pairs | Chance links | Rate per pair |
  |---|---|---|---|
  | real object × control | 269 | 3 | 1.1×10⁻² |
  | noise × control | 1,955 | 1 | 5×10⁻⁴ (95% Poisson 1×10⁻⁵–3×10⁻³) |
  | noise × noise (search) | 1,117 | 0 | <1×10⁻³ |

  The blended 1.8×10⁻³ is high because these 7 tiles are dominated by two bright known TNOs. The like-for-like
  noise rate is consistent with Han et al.'s 1×10⁻⁴: at their rate, ≥1 link is expected 18% of the time.
  A real object linked to a wrong partner gets a wrong orbit. It does not create a fake object, and the triplet stage
  rejects it here.
- **Local S/N** (`src/local_sn.py`, `run_link.py --local`) renormalises each detection by the robust scatter of paths
  within 50 px (Han et al. §2.3). On 120×80-px tiles it barely matters: local/tile noise has a median of 1.00–1.05 and a range of 0.89–1.10.
  Han et al.'s 0.84 factor is relative to a whole 2048² CCD. With it, pairs tried drop from 3,665 to 2,273 and control links
  from 4 to 2 (rate 1.5×10⁻³), while the real links and the accepted chain are unchanged. It will matter once whole CCDs are
  processed as one field, and should be the default there.
- A third sector separates real objects cleanly, with a χ² gap of more than 15×. Any candidate from this pipeline should be a
  three-sector chain, then confirmed in ground archives.
- Losses come from the segment test (VS2 in S45) and rate errors on S/N≈8 detections. These cost completeness, not purity.

## Recovery of TESS TNO-2, the Claude/MIT dwarf-planet candidate (2026-12-10)

This is the validation gate. The pipeline must recover the object it is modelled on before any null result elsewhere means anything.

**Where to look (`src/tno2_region.py`).** Han et al. publish a, e, i, q, the r and Δ in each sector (0.1 au precision) and the
CCDs (S19 1-4, S59 1-4, S73 1-3). They do not publish the three angles that place the object on the sky, and neither do Wikipedia,
Anthropic's article or Scientific American, and there is no MPC designation yet. I gridded the 2019 sky position, solved the angles
at each node from the r values, and kept nodes whose orbit reproduces Δ, all three CCDs, and the clue "5° from the Galactic plane
at declination +39°". That leaves two compact regions, depending on the epoch the clue refers to:
- RA 81.4–82.9°, Dec 38.8–39.4° (if it refers to a TESS-era epoch);
- RA 77.3–79.1°, Dec 38.8–39.4° (if it refers to 2026).

Both were covered with eight S19 tiles (`src/get_tiles.py`). Every allowed orbit moves 3.02° over 2019–2023, consistent with Anthropic's "seven Moon widths".

**Blind recovery (standard search, 11,450 velocities, no prior on rate):**

| Sector | Detection | Check |
|---|---|---|
| S19 (2019 Dec) | **#1 passing detection** in tile (381,1739), S/N 7.9, v=(−2.64,+0.04) px/d | Predicted rate (−2.63,−0.02); max control in tile 6.3 |
| S59 (2022 Dec) | **#1**, S/N 8.2 | 1.0 px and 0.06 px/d from the position predicted by the S19 detection alone |
| S73 (2023 Dec) | **#2**, S/N 7.4 | 0.1 px and 0.06 px/d from prediction |

The S19 detection alone predicts camera 1 CCD 4 with Δ=55.74 au in S59, and CCD 3 with Δ=55.34 au in S73, matching
Han et al.'s Table 2 (1-4, 55.7; 1-3, 55.3). Our S/N values are ~0.8× MIT's local S/N (10.1, 9.7, 8.8), as expected from our ~0.25 mag shallower depth.

**Blind linking over all ten tiles (`run_link.py`):**
- Pairs: 3 of 911 search pairs link, all three of them TNO-2 pairs; 0 of 2,187 control pairs link.
- **Exactly one three-sector chain is accepted:** χ²=8.8 for 6 dof, middle-sector position predicted to 0.8 px. The next best has χ²=58.
- Its TESS-only orbit is **a=63.1, e=0.455, i=16.38°, q=34.38 au**, against Han et al.'s final 62.645 / 0.45106 / 16.40040 / 34.388.

**Pan-STARRS1 recovery from the TESS-only orbit (`ps1_search.py tno2 tno2`, `ps1_link.py tno2 tno2`):**
- Search: 39 PS1 nights; 35,926 transients returned, 7,760 inside the posterior.
- **One chain: 10 detections on 10 nights (2010 Nov 10 – 2013 Jan 18), 0.20″ rms.**
- Colours are consistent: g=21.7, r=21.3–21.4, i=21.1, z=20.4–20.9.
- Refined orbit **a=62.61, e=0.451, i=16.40°, q=34.40 au**, matching Han et al.'s final orbit within about 2σ of their errors.
- Includes their first PS1 night (2010 Nov 17). They required within-night pairs and kept 8 positions on 3 nights; we also accept single detections.
- Their 2014 Dec 3 night was not found, because our visit probes missed it.
- The next-best chain reaches 4 nights.

Caveat: the search *region* used the paper's published constraints. Detection, vetting and linking within that region
were blind, and the later-sector tiles were placed using our own S19 detection.

## Archival recovery in Pan-STARRS1 (`src/archival.py`, `ps1_search.py`, `ps1_link.py`, `fit_orbit.py`)

This follows Han et al. 2026b §2.5. Starting from a TESS link alone:
1. **Orbit posterior.** A parametric bootstrap perturbs every TESS motion component by 0.05 px/d and every position by 0.4 px, then refits the link 60 times.
   - Chaos (3-sector chain): the 2010 position is uncertain by 450″ along-track and 31″ across.
   - 2003 VS2 (2-sector pair): it is uncertain by 3,900″ (about 1°) along-track and 39″ across.
   - JPL's true positions lie 2.2σ and 0.5σ from the cloud centres respectively, along the long axis.
2. **Where to look.** Detection-table probes along the predicted track find PS1's observing nights. For each night, MAST
   returns short-lived PS1 objects (nDetections≤4, epochMean on that night) in 0.15° cones covering the error ellipse.
3. **Linking.** Across all nights, the posterior is a 4-D linear family: four SVD components reproduce every night to
   ≤1.4″. Each PS1 transient conditions that Gaussian. Detections from other nights are added greedily while within 3σ, then
   a least-squares orbit is fitted to TESS (positions and motions) plus PS1 positions (two-body, 0.5″ floor). The fit is "grown" by
   absorbing every transient within 1″ and refitting. The score is the number of distinct nights within 0.7″.
4. **Control.** Each transient keeps its offset from the predicted track but is moved to a random other night. This keeps the
   density of transients and destroys any real object.

**Chaos, blind:**
- **Search:** 31 PS1 nights; 64,218 transients returned; 15,908 inside the clouds (the galactic plane is dense with faint
  stars and artefacts).
- **Recovered:** **13 detections on 9 nights (2010 Sep – 2014 Dec)**, 0.23″ rms. That is every PS1 detection
  of Chaos in the data (checked afterwards against JPL), with no false additions.
- **Orbit:** a=45.73, e=0.103, i=12.04°, q=41.01 au, matching the two-body fit to JPL's exact ephemeris (45.75/0.104/12.04/41.0).
- **Controls:** the best of 30 chains across 5 scrambled controls reaches **4 nights**, and most reach 0–3.
- **Caveat:** greedy chains alone reach 8–10 nights even in controls; only the orbit fit plus grow step separates them.
- **Threshold:** require ≥6 nights.

## Pipeline (`src/pipeline.py`, `src/starmodel.py`)
3-h bins of TESScut 30-min FFIs → **Gaia DR3 ePSF forward model subtracted per bin** (G<20 via the CfA
VizieR mirror, proper motions to the sector epoch, T from G and BP−RP; shared 2×-oversampled 11-px ePSF
+ 3-term background; |I|^−0.8 weights; TGLC edge prior; dense `gelsy` lstsq, 0.19 s per bin) →
whole-sector median removed → PCA regression on the 12 leading modes of the brightest *static* pixels → 15-px
spatial high-pass + row/column medians → saturated-star mask → soft inverse-variance weights →
Gaussian matched filter (σ=0.8 px) → integer-shift stacking along ~11,450 straight paths (1–6 px/d,
±30° of reflex, 0.04 px/d steps), keeping the top 6 local maxima per path. A time-reversed control
search runs on the same grid, and every detection gets the 6-segment χ²/drop-one test. Variants:
`--baseline` (donut + PCA, the pilot) and `--gaia-donut`.

Forced S/N on the known tracks (`src/bench_tglc.py`, fixed comparison tracks, `results/bench_tglc.log`):

| Preprocessing | 2003 VS2 | Chaos |
|---|---|---|
| Donut only | 15 | 4 |
| Donut + star-basis PCA(12) + high-pass 15 (pilot) | 20.8 | 9.3 |
| Gaia + donut + PCA12 | 27.2 | 7.9 |
| **Gaia + PCA12, no donut (default)** | **31.7** | **10.5** |

Choices that were checked against the data, not assumed:
- **Straight tracks are adequate** near opposition. Horizons tracks deviate <0.5 px over the sector,
  and the residual is TESS's 13.7-d orbital parallax. A curved `ReflexTrack` model exists but is unused.
- **The injection PRF is a Gaussian with σ=0.5 px**, calibrated so that an injected V=19.64 source
  matches the real 2003 VS2 amplitude (ratio 0.93–1.14).
- **Flux scale is TESS zero point T=20.44 at 1 e⁻/s, with V−T=0.45.** The real 2003 VS2 measures
  3.14 e⁻/s against 3.16 predicted.

## Daily scan (`src/scan.py`, `stream_cut.py`, `fastsearch.py`, `followup.py`) — 2026-12-10

A lean, daily search of the sky and rate space MIT left alone. It aims at slow movers (0.15–1 px/d, beyond
~150 au) everywhere, and at 1–6 px/d at |β| > 32° (Han et al. 2026b only searched CCDs within ~30° of the ecliptic).
It writes **nothing raw to disk**: about 20 KB of detections per tile plus a daily report in `scan/reports/`.

| Piece | What it does | Measured |
|---|---|---|
| `stream_cut.py` | Streams a TESScut tile (stored zip → FITS rows) and bins it to 3 h on the fly. | Matches the stored bins to 2×10⁻⁷. 30-min sectors: 222 MB in ~12 s. 200-s sectors: ~2 GB in ~85 s. Never on disk. |
| `fastsearch.py` | Slice-based shift-and-stack, ~3 ms per velocity. Fast regime: coarse grid (0.12 px/d) seeds at S/N ≥ 4.5, then a 0.04 px/d refine. Slow regime: full 0.04 grid on 12-h groups. Each regime also runs a time-reversed control. | 90–220 s per tile, against 600–1200 s before (≈8×). Recovers TNO-2, Chaos and VS2 at the old S/N (±0.6), with two weak (6.5–6.7) old detections lost. |
| Field ranking (`scan.py plan`) | 1° ecliptic grid, Dec > −30°, ≥ 2 released sectors. Value is a latitude prior per regime × Galactic depth; cost is CPU + MB of the cheapest sector. | 22,616 fields in `refs/scan_fields.json` (5.7 MB). |
| Plausibility (`followup.py`) | Samples D (8–2500 au) and v_r (±6 km/s) for each detection and keeps bound, prior-passing orbits (e < 0.9, q > 15 au, i ≤ 60°). A candidate needs S/N ≥ 7, the segment test and ≥ 20 surviving states. | TNO-2 detections leave ~420 states; about 60% of control detections leave 0. |
| Follow-up | Propagates the states to other sectors and covers the cloud with ≤ 3 tiles. The candidate is then Lambert-linked against every passing detection there, search and control. | TNO-2 S59 → S73: 92% of states on 3 tiles. |
| **Third sector** | A two-sector link is too loose for Pan-STARRS1: C0001 spread 3.5° at 2012.5, with 349k transients, and the PS1 linker is O(N²). The link's own posterior is predicted into another sector (≤ 2 tiles, ≥ 80% covered, earliest first), and a three-sector orbit (χ² < 12.6, 6 dof) is required. | C0001: S19, 1 tile, spread 0.34°. Then 1 of 18 chains pass, control 0 of 19. The PS1 spread drops to 0.31°. |
| Pan-STARRS1 | Archival posterior → `ps1_search` → `ps1_link`, only for three-sector links with spread ≤ 0.5° at 2012.5. | |

**Gate: blind end-to-end recovery of TESS TNO-2 from a single S59 tile**
(`SCAN_DIR=results/scan_gate scan.py gate 59 82.090553 38.870447`; log `results/scan_gate.log`)
- **Stage 1:** S59 tile streamed (2.1 GB, 100 s) and searched (176 s). TNO-2 is candidate C0001 (S/N 8.3, D 52–60 au).
- **Follow-up:** S73 (3 tiles), giving 2 links out of 62 pairs, both TNO-2; control 0 of 47.
  The other plausible candidate (C0003, S/N 7.0) got 0 links from 108 pairs.
- **Third sector:** S19 (1 tile per link), giving χ² 7.0 and 7.3 and a = 63.2, e = 0.45, i = 16.38°.
- **Pan-STARRS1:** 12 nights (and 10 from the other link), rms 0.19″. Orbit **a = 62.61, e = 0.450, i = 16.40°, q = 34.40 au**,
  against Han et al. 62.645 / 0.451 / 16.400 / 34.388.
- **Cost:** about 25 min of follow-up tiles per candidate (200-s sectors dominate), about 7 min for the third sector,
  and 5 min per link for Pan-STARRS1.

**Caveats**
- The strict segment test rejects Chaos in S19 (χ² 2.69 against a 2.5 limit). A 9-neighbour tolerant version
  fixes that, but it inflates control passes too much.
- First real batch (2026-12-10, sector 3 ecliptic fields): 12 tiles in 40 min. 27 candidates at S/N ≥ 7 were all
  rejected as implausible orbits or uncoverable (asteroid-rich fields; one tile gave 11 near-parallel fast candidates).
  On the 13th tile the search then spun for 4 h. Re-run alone, the same tile finishes in 101 s, so the cause is
  unknown. Each tile now has a hard 15-min cap (`TILE_TIMEOUT_S`); a tile that hits it is logged as failed and skipped.
- **Known objects (added 2026-12-11).** Every plausible candidate goes through a SkyBoT cone search at the tile
  epoch, as seen from TESS (C57). A known object with V < 22.5 within 60″ marks the candidate `known`, and it gets
  no follow-up. On the first full run (25 ecliptic fields in S3–S4):
  - the S/N 41.7 candidate is the classical KBO **Uni**, 16″ away, recovered blind;
  - three candidates are the bright main-belt asteroid Landgraf (V 15.5), 47″ away.
- **Follow-up reach.** The planner now considers every released sector within ±3 yr, not just the field's own sectors.
  This gained nothing on the existing candidates. Near-ecliptic fields from year 1 return about 2 yr later, when a
  one-sector cloud is ~2.6° × 1.5° (≈15 tiles, about 10 GB); adjacent sectors pin it to 0.04°, but it falls in camera
  gaps there. So 15 of 20 plausible ecliptic candidates so far were uncheckable.
- **Re-ranked for follow-up reach (2026-12-11).** A field gets full value only if its stage-1 sector has another
  released sector covering it within 60 days; otherwise its value is ×0.3. The stage-1 sector is the cheapest one that
  has such a neighbour.
  - 10,322 of 22,616 fields qualify.
  - The old top 200 all used year-1 sectors with no neighbour. The new top 200 all have one, and are near-ecliptic
    fields in S42–45.
  - 35 of the 41 fields already searched had a later sector with a neighbour; the old ranking simply picked the
    cheapest year-1 one.
  - Test with synthetic circular orbits planted in the new top field (S42): 40, 100 and 250 au objects are all 100%
    coverable in S43 with ≤ 3 tiles. In the old S4 field a 40 au object was not coverable in any sector.
- **Bug fixed (2026-12-11):** the plausibility sampler (`followup.sample_states`) drew v_r within ±6 km/s relative
  to TESS, not the Sun. Away from opposition, Earth's line-of-sight motion (up to ~30 km/s) made real objects look
  implausible; a 40 au circular orbit in S42 has −18 km/s. On the tiles searched so far (all near opposition) pass
  rates are unchanged: 24/74 search and 35/90 control detections at S/N ≥ 7 plausible, and TNO-2 still passes.
  The plausibility filter is a sanity cut, not a discriminator. Linking and the third sector do the discriminating.
- The CfA VizieR mirror was down on 2026-12-10. `starmodel.query_gaia` now falls back to ESA's Gaia TAP (same DR3 table).

```bash
.venv/bin/python src/scan.py run --hours 1      # daily batch: pending follow-ups, new fields, third sectors, PS1
.venv/bin/python src/scan.py status
```

## Reproduce
```bash
cd tess_tno_search
.venv/bin/python src/get_known.py 19 2019-11-27 2019-12-24 84922 19521   # Horizons + cutouts
.venv/bin/python src/bench_known.py                                       # preprocessing benchmark
.venv/bin/python src/run_search.py data/<cutout>.fits results/<name>      # blind + control, Gaia default (~30 min/cutout, 2 jobs sharing CPU)
.venv/bin/python src/bench_tglc.py                                        # forced S/N, preprocessing variants
.venv/bin/python src/injrec.py data/<cutout>.fits results/injrec.json 5.5 --gaia --nodonut
.venv/bin/python src/make_summary_fig.py
.venv/bin/python src/get_known.py 45 2021-11-07 2021-12-02 84922 19521    # later sectors (S73 likewise)
.venv/bin/python src/test_link.py                                         # linker on exact ephemerides
.venv/bin/python src/local_sn.py results/<run>.json                       # adds sn_local in place (then run_link --local)
.venv/bin/python src/ps1_search.py chaos 19521                            # PS1 transients in the TESS posterior (~2 min)
.venv/bin/python src/ps1_link.py chaos 19521 [--scramble k]               # linking + orbit fit (control with --scramble)
.venv/bin/python src/run_link.py results/link.json results/s19_*_gaiaM.json results/s45_*_gaiaM.json results/s73_*_gaiaM.json
                                                                          # pairs ~4 min, triplets ~10 min; --pairs <json> reuses pairs
```
`src/fit_tno2.py` reconstructs TESS TNO-2's missing orbital angles (Ω, ω, M) from the published
a, e, i, the r values in Table 2 and the position read off Fig. 1. The reconstruction is good to ~1°,
and tess-point confirms it lands on the published CCDs (S19 1-4, S59 1-4, S73 1-3).

Environment: `.venv` (Python 3.11 from conda env `ool`, x86/Rosetta), with numpy, scipy, astropy,
astroquery, matplotlib, tess-point and pypdf. numba and pymupdf do not build here.

## What a real search would need (in order)
1. ~~Gaia-model star subtraction~~ **done** (V₅₀ 20.7 → 21.3). The last ~0.25 mag probably needs
   per-star flux refitting for variables (TGLC fits only the ePSF and fixes Gaia fluxes), a better
   saturated-star model than masking, and more than one test field. The injection test so far covers one b≈+3° tile.
2. ~~Cross-sector linking~~ **done** for pairs and three-sector chains; it has been validated on two known TNOs over
   2019–2023. Local S/N is implemented (`--local`). Still needed: "geometric compatibility"
   pre-selection, and chance-rate statistics from many noise-only tiles rather than 7 tiles holding known objects. At survey scale, the triplet stage must move from Python Nelder–Mead to a vectorised fit (it now takes ~1.4 s per chain).
3. ~~Archival recovery~~ **Pan-STARRS1 done and validated** (Chaos recovered on 9 nights; controls ≤4). Still to add: ZTF difference-image
   stacks, NOIRLab DECam, CFHT SSOIS.
4. **Compute and data.** This Mac runs ~13 CPU-min per 120×80-px tile, which is ~95 CPU-h per CCD-sector.
   A CCD-sector of FFIs is ~20 GB, and only ~13 GB of disk is free. Stream tiles (download → bin →
   delete; ~7 MB per binned tile) or move to a GPU. MIT reports 90 s per CCD-sector on one H200.
5. **Target selection.** MIT has already searched 572 CCD-fields (95 sectors) at ecliptic latitudes
   up to ~30°. Remaining room is mainly:
   - deeper than V≈21.6, by combining sectors on orbit hypotheses rather than linking single-sector detections;
   - very slow movers (<1 px/d, ≳150 au), outside MIT's searched range of rates;
   - high-inclination fields beyond their CCD selection.

   Check every candidate against MIT's 11 TNOs and 8 candidates (`refs/han2026b.txt`, Table 1) and
   against JPL sb_ident before going further.
