"""Daily, space- and compute-lean TNO scan of little-searched TESS sky / rate space.

What is new relative to Han et al. 2026b (who searched 1-6 px/d on CCDs near the ecliptic):
  * slow movers, 0.15-1 px/d (beyond ~150 au near opposition), on every field;
  * the 1-6 px/d range at |ecliptic latitude| > 32 deg, CCDs they did not search.

Sample efficiency (cheap evidence first, expensive evidence only where it pays):
  1. Fields are a 1-deg sample of the sky (each a 120x80-px TESScut tile, ~1/3 of its 1-deg cell), ranked by
     prior value / cost: a latitude prior for each population x a Galactic-latitude depth factor, over the cost
     of the cheapest released sector (30-min sectors stream 9x fewer bytes than 200-s ones). Fields need >= 2
     sectors (follow-up possible) and Dec > -30 (Pan-STARRS1 can confirm).
  2. Stage 1: one sector per field, streamed and binned in memory (stream_cut.py), searched by fastsearch.py
     (both rate regimes + time-reversed control).
  3. Stage 2: a candidate (S/N >= CAND_SN, passes the segment test) is followed up only in sectors where its
     sampled orbits land on <= 3 tiles (followup.py); that tile set is searched and Lambert-linked to it.
     Real x control links of the same tiles give the chance-link rate.
  3b. A two-sector link is extended to a third sector its own posterior lands on (<= 2 tiles) and must fit one
     orbit there (chi2 < TRI_MAX); two-sector orbits are too loose to search Pan-STARRS1 a decade earlier.
  4. Stage 3: three-sector links go to Pan-STARRS1 (archival posterior -> ps1_search -> ps1_link).
Disk: only per-tile detection lists (~20 KB) and reports are written; nothing raw is stored. The run stops if
free disk < MIN_FREE_GB or scan/ exceeds MAX_SCAN_MB.

usage:
  python src/scan.py plan                       # rank fields (refs/scan_fields.json, once)
  python src/scan.py run [--hours 2] [--fields N] [--no-followup]
  python src/scan.py status
  python src/scan.py tile <sector> <ra> <dec>   # one tile, for tests
  SCAN_DIR=results/scan_gate python src/scan.py gate <sector> <ra> <dec>   # end-to-end test from one tile
"""
import sys, os, json, time, shutil, datetime, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SCAN = os.environ.get('SCAN_DIR', 'scan')
FIELDS = os.environ.get('SCAN_FIELDS', 'refs/scan_fields.json')
LEDGER = f'{SCAN}/ledger.json'
MIN_FREE_GB, MAX_SCAN_MB = 5.0, 300.0
CAND_SN = 7.0
MIN_STATES = 20                    # of 40000 sampled (D, v_r): candidate needs bound, prior-passing orbits
FOLLOWUP_FRAC = 0.5                # share of a day's time budget follow-ups may use
FAST_SEARCHED_BETA = 32.0          # Han et al.: CCDs with >= 1/5 of their area within 30 deg of the ecliptic
DMAX_SCAN = 2500.0
MAX_TRIES = 3                      # a tile/field that fails this many runs is given up (and flagged)
TILE_TIMEOUT_S = 900                # stream + search of one tile (normal: 2-4 min)
NB_DAYS, NO_NB_FACTOR = 60, 0.3     # field ranking: another sector within NB_DAYS, else value x 0.3
FU_WINDOW_D = 1100                 # follow-up sectors within ~3 yr (beyond, clouds outgrow 3 tiles)
KNOWN_R_ARCSEC, KNOWN_VMAX = 60.0, 22.5
TRI_MAX = 12.6                     # three-sector chi2, 6 dof, p = 0.05
EXT_MAX_TILES, EXT_MIN_COVER = 2, 0.8
PS1_MAX_SPREAD = 0.5               # deg: posterior spread at 2012.5 above which PS1 linking is not attempted
MB_PER_TILE = lambda s: 222 if s <= 26 else (650 if s <= 55 else 2000)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ------------------------------------------------------------------ bookkeeping
def load_ledger():
    if os.path.exists(LEDGER):
        return json.load(open(LEDGER))
    return dict(fields_done=[], tiles={}, candidates=[], followups=[], links=[], runs=[])


def save_ledger(L):
    tmp = LEDGER + '.tmp'; json.dump(L, open(tmp, 'w'), indent=1); os.replace(tmp, LEDGER)


def disk_ok():
    free = shutil.disk_usage('/').free / 1e9
    used = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(SCAN) for f in fs) / 1e6 if os.path.exists(SCAN) else 0
    return free >= MIN_FREE_GB and used <= MAX_SCAN_MB, free, used


def released_sectors():
    import tess_stars2px as T
    p = T.TESS_Spacecraft_Pointing_Data()
    now = 2440587.5 + time.time() / 86400
    return {int(s): float(m) for s, m in zip(p.sectors, p.midtimes) if s < 1000 and m < now - 25}


# ------------------------------------------------------------------ stage 0: field ranking
def plan():
    from tess_stars2px import tess_stars2px_function_entry as f2p
    from astropy.coordinates import SkyCoord, GeocentricTrueEcliptic
    import astropy.units as u
    rel = released_sectors()
    pts = []
    for b in np.arange(-60, 60.1, 1.0):
        step = 1.0 / max(np.cos(np.radians(b)), 0.2)
        for l in np.arange(0, 360, step):
            pts.append((l, b))
    pts = np.array(pts)
    c = SkyCoord(pts[:, 0] * u.deg, pts[:, 1] * u.deg, frame=GeocentricTrueEcliptic(equinox='J2000')).icrs
    keep = c.dec.deg > -30
    pts, c = pts[keep], c[keep]
    gl = c.galactic.b.deg
    log(f'{len(pts)} grid points with Dec > -30; running tess-point')
    r = f2p(np.arange(len(pts)), c.ra.deg, c.dec.deg)
    ids, sec, cam, ccd, col, row = r[0], r[3], r[4], r[5], r[6], r[7]
    from collections import defaultdict
    on_by = defaultdict(set)
    for i_, s_ in zip(ids, sec):
        if int(s_) in rel:
            on_by[int(i_)].add(int(s_))
    fields = []
    for i in range(len(pts)):
        m = (ids == i) & np.isin(sec, list(rel))
        ss = [dict(sector=int(s), cam=int(a), ccd=int(b_), col=float(x), row=float(y))
              for s, a, b_, x, y in zip(sec[m], cam[m], ccd[m], col[m], row[m])
              if 45 + 60 <= x <= 2092 - 60 and 1 + 40 <= y <= 2048 - 40]          # whole tile on silicon
        if len(ss) < 2:
            continue
        beta, b = pts[i, 1], gl[i]
        w_slow = np.exp(-beta ** 2 / (2 * 20.0 ** 2))
        w_fast = 0.5 * np.exp(-(abs(beta) - FAST_SEARCHED_BETA) / 15.0) if abs(beta) > FAST_SEARCHED_BETA else 0.0
        # Galactic-plane depth factor. Until 2026-12-16 this was 0 for |b| < 10, rising to 1 at |b| = 25 (crowding
        # assumed fatal). Experiment C (docs/EXPERIMENTS.md) measured, with the Gaia star model: trial-map scatter <= 16%
        # higher at |b| < 10 (<= 0.16 mag shallower, i.e. up to ~25% fewer objects in reach) but 9x fewer false
        # candidates, so 2.3x less search time per field including follow-up. Value per hour is at least equal: 1.
        depth = 1.0
        # follow-up reach: a candidate can only be followed up cheaply if the field is observed again within
        # NB_DAYS (its orbit cloud is then ~0.05-0.15 deg); otherwise the next look is often ~2 yr later and the
        # cloud is degrees wide (2026-12-11: 15 of 20 plausible S3-S4 candidates uncheckable)
        on = on_by[i]
        nb = lambda s: any(t != s and abs(rel[t] - rel[s]) <= NB_DAYS for t in on)
        with_nb = [s for s in ss if nb(s['sector'])]
        reach = 1.0 if with_nb else NO_NB_FACTOR
        cheapest = min(with_nb or ss, key=lambda s: (MB_PER_TILE(s['sector']), s['sector']))
        cost = 90 + MB_PER_TILE(cheapest['sector']) / 20.0                              # s: CPU + streaming
        fields.append(dict(fid=i, ra=float(c.ra.deg[i]), dec=float(c.dec.deg[i]), elon=float(pts[i, 0]), elat=float(beta),
                           glat=float(b), w_slow=float(w_slow), w_fast=float(w_fast), depth=depth, cost=cost, reach=reach,
                           s1=cheapest['sector'], priority=float((w_slow + w_fast) * depth * reach / cost * 100), sectors=ss))
    fields.sort(key=lambda f: -f['priority'])
    for f in fields:                                     # compact: rounded numbers, sectors as [sector, cam, ccd, col, row]
        for k in ('ra', 'dec', 'elon', 'elat', 'glat', 'w_slow', 'w_fast', 'depth', 'cost', 'reach', 'priority'):
            f[k] = round(f[k], 4)
        f['sectors'] = [[s['sector'], s['cam'], s['ccd'], round(s['col'], 1), round(s['row'], 1)] for s in f['sectors']]
    json.dump(dict(made=time.strftime('%Y-%m-%d'), released_max=max(rel), fields=fields), open(FIELDS, 'w'), separators=(',', ':'))
    log(f'{len(fields)} fields ranked; top priority {fields[0]["priority"]:.3f}; '
        f'{sum(f["priority"] > 0 for f in fields)} with nonzero priority; file {os.path.getsize(FIELDS) / 1e6:.1f} MB')


# ------------------------------------------------------------------ one tile
class TileTimeout(Exception):
    """Not a TimeoutError: that is socket.timeout, which urllib3/requests turn into a retryable read timeout."""


def tile_key(t):
    return f"s{t['sector']:03d}_{t['cam']}{t['ccd']}_{t['col']:.0f}_{t['row']:.0f}"


def run_tile(t, L, why):
    """Stream, bin, search one tile; store its compact detection list. t: dict(sector, cam, ccd, col, row, ra, dec)."""
    import stream_cut as SC, fastsearch as FS
    from astropy.wcs import WCS
    key = tile_key(t)
    out = f'{SCAN}/tiles/{key}.json'
    if os.path.exists(out):
        return json.load(open(out))
    log(f'tile {key} ({why}) ra {t["ra"]:.3f} dec {t["dec"]:+.3f}')
    import signal
    def _timeout(*_):
        raise TileTimeout(f'tile exceeded {TILE_TIMEOUT_S} s')
    # repeats every 30 s after the first firing, in case library code swallows one
    old_h = signal.signal(signal.SIGALRM, _timeout); signal.setitimer(signal.ITIMER_REAL, TILE_TIMEOUT_S, 30)
    try:            # one tile once spun for 4 h (2026-12-10, s003 field 7669; not reproducible alone): hard cap per tile
        d = SC.fetch(t['sector'], t['ra'], t['dec'])
        wcs = WCS(d['hdr2'])
        res = FS.search_tile(d['t'], d['flux'], wcs, d['hdr0'], path_for_cache=None, verbose=False)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old_h)
    keep = lambda ds: [x for x in ds if x['seg_ok'] and x['sn'] >= 5.5]
    res.update(key=key, why=why, tile=t, wcs_hdr=d['hdr2'].tostring(), mb_streamed=round(d['bytes'] / 1e6, 1),
               t_stream_s=round(d['seconds'], 1), nframes=int(d['nframes']), date=time.strftime('%Y-%m-%d'))
    res['search'], res['control'] = keep(res['search']), keep(res['control'])
    os.makedirs(f'{SCAN}/tiles', exist_ok=True)
    json.dump(res, open(out, 'w'))
    L['tiles'][key] = dict(why=why, date=res['date'], mb=res['mb_streamed'], runtime_s=res['runtime_s'] + res['t_stream_s'],
                           n_pass=len(res['search']), n_ctrl_pass=len(res['control']),
                           regimes={k: dict(n_search_pass=v['n_search_pass'], n_control_pass=v['n_control_pass'])
                                    for k, v in res['regimes'].items()})
    rg = res['regimes']
    log(f'  {res["mb_streamed"]:.0f} MB in {res["t_stream_s"]:.0f} s, search {res["runtime_s"]:.0f} s; passing dets (search/control) '
        + ', '.join(f'{k} {v["n_search_pass"]}/{v["n_control_pass"]}' for k, v in rg.items()))
    return res


# ------------------------------------------------------------------ stage 2/3
def candidates_of(res, thr=CAND_SN):
    return [d for d in res['search'] if d['sn'] >= thr]


def known_match(res, det):
    """SkyBoT (IMCCE) cone search at the tile epoch from TESS (MPC code C57). Returns the closest known object with
    V < KNOWN_VMAX within KNOWN_R_ARCSEC (det positions are integer-pixel, 21" px), else None; 'error' on failure."""
    from astroquery.imcce import Skybot
    from astropy.time import Time
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    jd = json.load(open(f'{SCAN}/tiles/{res["key"]}.json'))['tref_btjd'] + 2457000
    try:
        r = Skybot.cone_search(SkyCoord(det['ra'] * u.deg, det['dec'] * u.deg), 3 * u.arcmin, Time(jd, format='jd'), location='C57')
    except Exception as e:
        return None if 'No solar system object' in str(e) else dict(error=repr(e)[:120])
    hits = [dict(name=str(x['Name']), type=str(x['Type']), V=float(x['V']), sep=float(x['centerdist'].to(u.arcsec).value))
            for x in r if float(x['V']) < KNOWN_VMAX and float(x['centerdist'].to(u.arcsec).value) < KNOWN_R_ARCSEC]
    return min(hits, key=lambda h: h['sep']) if hits else None


def plan_candidate(res, det, rel):
    import link as L_, followup as FU
    L_.DMAX = DMAX_SCAN
    S = L_.Sector(f'{SCAN}/tiles/{res["key"]}.json')
    d = next(x for x in S.dets if all(abs(x[c] - det[c]) < 1e-6 for c in ('x0', 'y0', 'vx', 'vy')))
    from tess_stars2px import tess_stars2px_function_entry as f2p
    r = f2p(1, det['ra'], det['dec'])
    # every released sector within FU_WINDOW_D of this one: the object moves, so the field's own sectors are not the
    # only ones it can land on (2026-12-11: most plausible ~40 au candidates found no coverable sector that way)
    jd0 = json.load(open(f'{SCAN}/tiles/{res["key"]}.json'))['tref_btjd'] + 2457000
    near = sorted(s for s, jd in rel.items() if s != res['sector'] and abs(jd - jd0) < FU_WINDOW_D)
    if len(FU.sample_states(d, S, dmax=DMAX_SCAN)[0]) < MIN_STATES:
        return dict(tile=res['key'], det={k: det[k] for k in ('x0', 'y0', 'vx', 'vy', 'sn', 'ra', 'dec', 'regime')},
                    n_states=0, D_range=None, coverable={}, followup=[], implausible=True)
    pl = FU.plan_followup(d, S, {s: rel[s] for s in near}, dmax=DMAX_SCAN)
    ok = {s: p for s, p in pl['plans'].items() if p['ok']}
    best = sorted(ok, key=lambda s: (len(ok[s]['tiles']) * MB_PER_TILE(s), -ok[s]['cover']))[:2]
    return dict(tile=res['key'], det={k: det[k] for k in ('x0', 'y0', 'vx', 'vy', 'sn', 'ra', 'dec', 'regime')},
                n_states=pl['n_states'], D_range=pl['D_range'],
                coverable={str(s): dict(n_tiles=len(p['tiles']), cover=round(p['cover'], 2), spread_deg=round(p['spread_deg'], 2))
                           for s, p in pl['plans'].items()},
                followup=[t for s in best for t in ok[s]['tiles']])


def link_candidate(cand, L):
    """Lambert-link the candidate with all passing detections of its follow-up tiles (search and control)."""
    import link as L_
    L_.DMAX = DMAX_SCAN
    SA = L_.Sector(f'{SCAN}/tiles/{cand["tile"]}.json')
    dA = next(x for x in SA.dets if all(abs(x[c] - cand['det'][c]) < 1e-6 for c in ('x0', 'y0', 'vx', 'vy')))
    out = dict(n_pairs=0, n_ctrl_pairs=0, links=[], ctrl_links=0)
    for t in cand['followup']:
        fn = f'{SCAN}/tiles/{tile_key(t)}.json'
        if not os.path.exists(fn):
            continue
        for which in ('search', 'control'):
            SB = L_.Sector(fn, which=which)
            for dB in SB.dets:
                first, second = ((dA, SA), (dB, SB)) if SA.jd < SB.jd else ((dB, SB), (dA, SA))
                r = L_.link_pair(first[0], first[1], second[0], second[1])
                if which == 'search':
                    out['n_pairs'] += 1
                else:
                    out['n_ctrl_pairs'] += 1
                if r['chi2'] < 4:
                    if which == 'control':
                        out['ctrl_links'] += 1
                    else:
                        out['links'].append(dict(tile=tile_key(t), det={k: dB[k] for k in ('x0', 'y0', 'vx', 'vy', 'sn', 'ra', 'dec')},
                                                 **{k: r[k] for k in r if k in ('chi2', 'D1', 'D2', 'a', 'e', 'i', 'q')}))
    # the same object seen in overlapping follow-up tiles links more than once: keep the best chi2 per sky position
    uniq = []
    for l in sorted(out['links'], key=lambda l: l['chi2']):
        if not any(abs(l['det']['dec'] - u['det']['dec']) < 0.02 and
                   abs((l['det']['ra'] - u['det']['ra']) * np.cos(np.radians(u['det']['dec']))) < 0.02 for u in uniq):
            uniq.append(l)
    out['n_links_raw'], out['links'] = len(out['links']), uniq
    return out


def ps1_check(link_id, keys, outdir=f'{SCAN}/ps1'):
    """Archival posterior from the TESS link, then Pan-STARRS1 transients and orbit-consistent clusters."""
    import pickle, subprocess, archival as A, link as L_, ps1_search as PS
    L_.DMAX = DMAX_SCAN
    os.makedirs(outdir, exist_ok=True)
    post = f'{outdir}/posterior.pkl'
    P = pickle.load(open(post, 'rb')) if os.path.exists(post) else {}
    dets, secs = A.load_link(keys)
    nom, states, chis = A.posterior(dets, secs, 60)
    P[link_id] = dict(nom=nom, states=states, chi=chis, keys=keys)
    pickle.dump(P, open(post, 'wb'))
    rd = A.cloud(states, np.array([2456110.5]))[:, 0, :]                     # 2012.5, mid Pan-STARRS1 3pi
    spread = float(max(np.ptp(rd[:, 0]) * np.cos(np.radians(rd[:, 1].mean())), np.ptp(rd[:, 1])))
    if spread > PS1_MAX_SPREAD:
        raise RuntimeError(f'posterior spread {spread:.2f} deg at 2012.5 > {PS1_MAX_SPREAD}: PS1 linking not attempted')
    log(f'  PS1 {link_id}: posterior spread {spread:.3f} deg at 2012.5')
    PS.main(link_id, link_id, post=post, outdir=outdir)
    subprocess.run([sys.executable, 'src/ps1_link.py', link_id, link_id, '--post', post, '--outdir', outdir], check=False)
    raw = f'{outdir}/ps1_{link_id}_raw.pkl'
    if os.path.exists(raw):
        os.remove(raw)                       # our own query cache (re-queryable); the JSON of candidates is kept
    cl = f'{outdir}/ps1_{link_id}_clusters.json'
    return json.load(open(cl)) if os.path.exists(cl) else []


# ------------------------------------------------------------------ stage 2b: third sector
# A two-sector link spans ~1 yr; projected back to Pan-STARRS1 (2010-14) its orbit is uncertain by degrees, which
# floods PS1 with transients (C0001: 3.5 deg, 349k transients, linker O(N^2)). Its own posterior, though, lands on
# one or two tiles in most other TESS sectors (C0001: 0.06 deg in S45, 0.34 deg in S19). So: predict, search those
# tiles, and require a three-sector orbit (chi2 < TRI_MAX, 6 dof; 0 of 272 control chains passed in the pilot)
# before spending Pan-STARRS1 time. That three-sector orbit is what recovered TESS TNO-2 originally.
def _sector_of(fn):
    return int(os.path.basename(fn)[1:4])


def _arr(states):
    return (np.array([s[0] for s in states]), np.array([s[1] for s in states]), np.array([s[2] for s in states]), None)


def plan_extension(link, rel):
    import archival as A, link as L_, followup as FU
    L_.DMAX = DMAX_SCAN
    dets, secs = A.load_link(link['keys'])
    nom, st, chis = A.posterior(dets, secs, 60)
    if len(st) < 10:
        return dict(ok=False, why=f'posterior has {len(st)} samples')
    st = _arr(st); have = {_sector_of(k[0]) for k in link['keys']}
    jds = [S.jd for S in secs]
    opts = []
    for s, jd in rel.items():
        if s in have:
            continue
        rd = FU.predict(st, jd)
        tiles, frac = FU.tile_cover(rd, s, EXT_MAX_TILES)
        if tiles and frac >= EXT_MIN_COVER:
            cd = np.cos(np.radians(rd[:, 1].mean()))
            opts.append(dict(sector=int(s), tiles=tiles, cover=round(float(frac), 2), lever_d=float(min(abs(jd - j) for j in jds)),
                             spread_deg=round(float(max(np.ptp(rd[:, 0]) * cd, np.ptp(rd[:, 1]))), 3), early=jd < min(jds)))
    if not opts:
        return dict(ok=False, why='no coverable sector')
    # earliest coverable sector: longest lever arm back toward the Pan-STARRS1 epochs; cost breaks ties
    best = min(opts, key=lambda o: (not o['early'], -o['lever_d'] if o['early'] else o['lever_d'], len(o['tiles'])))
    return dict(ok=True, **best, options={o['sector']: dict(n_tiles=len(o['tiles']), cover=o['cover'], spread_deg=o['spread_deg'])
                                          for o in opts})


def link_extension(link):
    """Three-sector chains: the two linked detections x every passing detection (search, control) of the new tiles."""
    import archival as A, link as L_
    L_.DMAX = DMAX_SCAN
    dets, secs = A.load_link(link['keys'])
    out = dict(n_chains=0, n_ctrl_chains=0, triplets=[], ctrl_pass=0)
    for t in link['ext']['tiles']:
        fn = f'{SCAN}/tiles/{tile_key(t)}.json'
        if not os.path.exists(fn):
            continue
        for which in ('search', 'control'):
            SC_ = L_.Sector(fn, which=which)
            for k, dC in enumerate(SC_.dets):
                trio = sorted(zip(dets + [dC], secs + [SC_], [None, None, (fn, k)]), key=lambda p: p[1].jd)
                r = L_.link_triplet(trio[0][0], trio[0][1], trio[1][0], trio[1][1], trio[2][0], trio[2][1])
                out['n_chains' if which == 'search' else 'n_ctrl_chains'] += 1
                if r['chi2'] < TRI_MAX:
                    if which == 'control':
                        out['ctrl_pass'] += 1
                    else:
                        out['triplets'].append(dict(tile=tile_key(t), det={c: dC[c] for c in ('x0', 'y0', 'vx', 'vy', 'sn', 'ra', 'dec')},
                                                    chi2=float(r['chi2']), **{c: float(r[c]) for c in ('a', 'e', 'i', 'q') if c in r},
                                                    order=[_sector_of(p[1].label) for p in trio]))
    return out


def do_extend(L, day, stop):
    rel = released_sectors()
    for l in [l for l in L['links'] if len(l['keys']) == 2 and 'ext' not in l]:
        if stop():
            break
        try:
            l['ext'] = plan_extension(l, rel)
        except Exception as e:
            l['ext'] = dict(ok=False, why=repr(e))
        e = l['ext']
        log(f'extend {l["id"]}: ' + (f'S{e["sector"]}, {len(e["tiles"])} tiles, cover {e["cover"]}, spread {e["spread_deg"]} deg'
                                     if e['ok'] else e['why']))
        save_ledger(L)
    for l in [l for l in L['links'] if l.get('ext', {}).get('ok') and 'result' not in l['ext']]:
        for t in l['ext']['tiles']:
            if stop():
                return
            if tile_key(t) not in L['tiles']:
                try:
                    run_tile(t, L, f'third sector of {l["id"]}')
                except Exception as e:
                    if failed_for_good(L, f'tile {tile_key(t)}', e):
                        L['tiles'][tile_key(t)] = dict(failed=repr(e), why='third sector', mb=0,
                                                       runtime_s=0, regimes={}, n_pass=0, n_ctrl_pass=0)
                    save_ledger(L); continue
                day['tiles'].append(tile_key(t)); day['followup_tiles'] += 1; save_ledger(L)
        if all(tile_key(t) in L['tiles'] for t in l['ext']['tiles']):
            r = link_extension(l); l['ext']['result'] = r
            log(f'three-sector {l["id"]}: {len(r["triplets"])} of {r["n_chains"]} chains pass; control {r["ctrl_pass"]} of {r["n_ctrl_chains"]}')
            for k, tr in enumerate(sorted(r['triplets'], key=lambda x: x['chi2'])[:3]):
                keys = sorted(l['keys'] + [[f'{SCAN}/tiles/{tr["tile"]}.json', tr['det']]], key=lambda kk: _sector_of(kk[0]))
                L['links'].append(dict(id=f'{l["id"]}_T{k}', cand=l['cand'], chi2=tr['chi2'], keys=keys,
                                       orbit={c: tr.get(c) for c in ('a', 'e', 'i', 'q')}))
                day['links'] += 1
            save_ledger(L)


# ------------------------------------------------------------------ daily run
def failed_for_good(L, what, e):
    """Count a failure of a tile or field. Below MAX_TRIES it is retried next run (and must not be read as a null)."""
    n = L.setdefault('failures', {}).get(what, 0) + 1
    L['failures'][what] = n
    log(f'  {what} failed ({n}/{MAX_TRIES}): {e!r}')
    return n >= MAX_TRIES


def do_followups(L, day, stop):
    for c in sorted([c for c in L['candidates'] if c['status'] == 'followup'], key=lambda c: -c['det']['sn']):
        if stop():
            break
        for t in c['followup']:
            if stop():
                break
            if tile_key(t) not in L['tiles']:
                try:
                    run_tile(t, L, f'followup of {c["id"]}')
                except Exception as e:
                    if not failed_for_good(L, f'tile {tile_key(t)}', e):
                        save_ledger(L); continue             # retried next run; the candidate stays queued
                    L['tiles'][tile_key(t)] = dict(failed=repr(e), why='followup', mb=0,
                                                   runtime_s=0, regimes={}, n_pass=0, n_ctrl_pass=0)
                day['tiles'].append(tile_key(t)); day['followup_tiles'] += 1
                save_ledger(L)
        if all(tile_key(t) in L['tiles'] for t in c['followup']):
            lk = link_candidate(c, L)
            nbad = sum(bool(L['tiles'][tile_key(t)].get('failed')) for t in c['followup'])
            c.update(status='linked' if lk['links'] else 'no_link', link=lk)
            if nbad:
                c['why'] = f'{nbad} of {len(c["followup"])} follow-up tiles could not be searched (failed {MAX_TRIES} times); null is partial'
            log(f'candidate {c["id"]}: {len(lk["links"])} links of {lk["n_pairs"]} pairs; control {lk["ctrl_links"]} of {lk["n_ctrl_pairs"]}')
            for k, l in enumerate(lk['links']):
                lid = f'{c["id"]}_L{k}'
                first, second = sorted([(c['tile'], c['det']), (l['tile'], l['det'])], key=lambda p: p[0][1:4])
                L['links'].append(dict(id=lid, cand=c['id'], chi2=l['chi2'], orbit={k_: l.get(k_) for k_ in ('a', 'e', 'i', 'q', 'D1', 'D2')},
                                       keys=[(f'{SCAN}/tiles/{first[0]}.json', first[1]), (f'{SCAN}/tiles/{second[0]}.json', second[1])]))
                day['links'] += 1
            save_ledger(L)


def new_candidates(res, L, day, rel, field):
    for det in candidates_of(res):
        try:
            c = plan_candidate(res, det, rel)
        except Exception as e:
            log(f'  follow-up planning failed: {e!r}'); continue
        status = 'implausible' if c.get('implausible') else ('followup' if c['followup'] else 'unpredictable')
        if status != 'implausible':
            k = known_match(res, det)
            c['known'] = k
            if k and 'error' not in k:
                status = 'known'
                log(f'  known object: {k["name"]} ({k["type"]}, V {k["V"]:.1f}) {k["sep"]:.0f}" away')
        c.update(id=f'C{len(L["candidates"]) + 1:04d}', field=field, date=time.strftime('%Y-%m-%d'), status=status)
        L['candidates'].append(c); day['new_candidates'] += 1
        log(f'  candidate {c["id"]} S/N {det["sn"]:.1f} {det["regime"]} v=({det["vx"]:+.2f},{det["vy"]:+.2f}) '
            f'D {c["D_range"]} -> {len(c["followup"])} follow-up tiles ({status})')
    save_ledger(L)


def do_ps1(L, day, stop):
    for l in [l for l in L['links'] if 'ps1' not in l and len(l['keys']) == 3]:
        if stop():
            break
        try:
            cl = ps1_check(l['id'], l['keys'])
            best = max(cl, key=lambda c: c['nights']) if cl else None
            l['ps1'] = dict(best_nights=best['nights'] if best else 0, rms=best['rms'] if best else None,
                            orbit=best['fit'] if best else None)
        except Exception as e:
            l['ps1'] = dict(error=repr(e))
        log(f'PS1 for {l["id"]}: {l["ps1"]}')
        day['ps1'].append(dict(id=l['id'], **{k: v for k, v in l['ps1'].items() if k != 'orbit'})); save_ledger(L)


def new_day():
    return dict(date=time.strftime('%Y-%m-%d %H:%M'), tiles=[], new_candidates=0, followup_tiles=0, links=0, ps1=[])


def finish(L, day):
    ok, free, used = disk_ok()
    day.update(free_gb=round(free, 1), scan_mb=round(used, 1), stopped_for_disk=not ok)
    L['runs'].append(day); save_ledger(L)
    report(L, day)
    try:                                            # public tables in catalog/ (src/export_public.py)
        import export_public; export_public.main()
    except Exception as e:
        log(f'catalog export failed: {e!r}')
    if SCAN == 'scan' and os.environ.get('SCAN_PUBLISH', '1') == '1':   # push catalog/ + scan/ to GitHub
        import subprocess
        try:
            r = subprocess.run(['zsh', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools', 'publish.sh')],
                               capture_output=True, text=True, timeout=300)
            log((r.stdout + r.stderr).strip() or 'publish: no output')
        except Exception as e:
            log(f'publish failed: {e!r}')


def run(hours=2.0, nfields=None, followup=True):
    os.makedirs(SCAN, exist_ok=True)
    L = load_ledger()
    F = json.load(open(FIELDS))['fields']
    rel = released_sectors()
    t0 = time.time(); t_end = t0 + hours * 3600
    day = new_day()
    stop = lambda: time.time() > t_end or not disk_ok()[0]
    if followup:                                    # pending follow-ups first, capped at FOLLOWUP_FRAC of the day
        do_followups(L, day, lambda: stop() or time.time() > t0 + FOLLOWUP_FRAC * hours * 3600)
    from tess_stars2px import tess_stars2px_reverse_function_entry as rev
    done = set(L['fields_done']); n = 0
    for f in F:
        if stop() or (nfields is not None and n >= nfields):
            break
        if f['fid'] in done:
            continue
        ss = [dict(zip(('sector', 'cam', 'ccd', 'col', 'row'), x)) if isinstance(x, list) else x for x in f['sectors']]
        ss = [s for s in ss if s['sector'] in rel]
        if not ss:
            continue
        s = next((x for x in ss if x['sector'] == f.get('s1')), None) or min(ss, key=lambda s: (MB_PER_TILE(s['sector']), s['sector']))
        col = float(np.clip(s['col'], 45 + 60, 2092 - 60)); row = float(np.clip(s['row'], 1 + 40, 2048 - 40))
        ra, dec, _ = rev(s['sector'], s['cam'], s['ccd'], col, row)
        t = dict(sector=s['sector'], cam=s['cam'], ccd=s['ccd'], col=col, row=row, ra=float(ra), dec=float(dec))
        try:
            res = run_tile(t, L, f'field {f["fid"]}')
        except Exception as e:
            if failed_for_good(L, f'field {f["fid"]}', e):
                L.setdefault('failed', []).append(dict(fid=f['fid'], err=repr(e))); L['fields_done'].append(f['fid'])
            save_ledger(L); continue
        L['fields_done'].append(f['fid']); day['tiles'].append(tile_key(t)); n += 1
        if followup:
            new_candidates(res, L, day, rel, f['fid'])
        save_ledger(L)
    if followup:
        do_followups(L, day, stop)                  # today's candidates, with whatever time is left
        do_extend(L, day, stop)
        do_ps1(L, day, stop)
    finish(L, day)


def gate(sector, ra, dec):
    """End-to-end test on one chosen tile: stage 1 -> follow-up -> link -> Pan-STARRS1, no time limit."""
    from tess_stars2px import tess_stars2px_function_entry as f2p
    os.makedirs(SCAN, exist_ok=True)
    L = load_ledger(); rel = released_sectors(); day = new_day()
    r = f2p(1, ra, dec, trySector=sector)
    t = dict(sector=sector, cam=int(r[4][0]), ccd=int(r[5][0]), col=float(r[6][0]), row=float(r[7][0]), ra=ra, dec=dec)
    res = run_tile(t, L, 'gate'); day['tiles'].append(tile_key(t))
    if not any(c['tile'] == res['key'] for c in L['candidates']):
        new_candidates(res, L, day, rel, 'gate')
    never = lambda: False
    do_followups(L, day, never); do_extend(L, day, never); do_ps1(L, day, never); finish(L, day)


def report(L, day):
    os.makedirs(f'{SCAN}/reports', exist_ok=True)
    tiles = L['tiles']
    fn = f"{SCAN}/reports/{day['date'].replace(' ', '_').replace(':', '')}.md"  # date_HHMM: several runs a day
    tot = lambda reg, k: sum(t['regimes'].get(reg, {}).get(k, 0) for t in tiles.values())
    lines = [f'# TESS TNO scan: {day["date"]}', '',
             f'Today: {len(day["tiles"])} tiles ({day["followup_tiles"]} follow-up), {day["new_candidates"]} new candidates, '
             f'{day["links"]} new links. Disk free {day["free_gb"]} GB; scan/ uses {day["scan_mb"]} MB.', '',
             f'Cumulative: {len(L["fields_done"])} fields, {len(tiles)} tiles, '
             f'{sum(t["mb"] for t in tiles.values()) / 1e3:.1f} GB streamed (none stored).', '',
             '| regime | passing detections, search | passing detections, control |', '|---|---|---|',
             f'| fast (1-6 px/d) | {tot("fast", "n_search_pass")} | {tot("fast", "n_control_pass")} |',
             f'| slow (0.15-1 px/d) | {tot("slow", "n_search_pass")} | {tot("slow", "n_control_pass")} |', '',
             '## Candidates (S/N >= %.1f)' % CAND_SN, '',
             '| id | tile | regime | S/N | status | follow-up tiles | links (control) |', '|---|---|---|---|---|---|---|']
    for c in L['candidates'][-60:]:
        lk = c.get('link', {})
        lines.append(f"| {c['id']} | {c['tile']} | {c['det']['regime']} | {c['det']['sn']:.1f} | {c['status']} | {len(c['followup'])} | "
                     + (f"{len(lk.get('links', []))}/{lk.get('n_pairs', 0)} ({lk.get('ctrl_links', 0)}/{lk.get('n_ctrl_pairs', 0)})" if lk else '') + ' |')
    lines += ['', '## Links and Pan-STARRS1', '']
    for l in L['links']:
        p = l.get('ps1', {})
        lines.append(f"- {l['id']}: chi2 {l['chi2']:.1f}, a {l['orbit'].get('a') or float('nan'):.1f} e {l['orbit'].get('e') or float('nan'):.2f} "
                     f"i {l['orbit'].get('i') or float('nan'):.1f}; PS1: {p.get('best_nights', 'pending')} nights"
                     + (f", rms {p['rms']:.2f}\"" if p.get('rms') else '') + (f" ERROR {p['error']}" if 'error' in p else ''))
    if not L['links']:
        lines.append('None yet.')
    lines += ['', 'A real object needs: a TESS link (chi2 < 4) and >= 5 Pan-STARRS1 nights on one orbit (controls reach <= 4).']
    open(fn, 'w').write('\n'.join(lines) + '\n')
    log(f'report: {fn}')


def status():
    L = load_ledger(); ok, free, used = disk_ok()
    print(f'fields done {len(L["fields_done"])}, tiles {len(L["tiles"])}, candidates {len(L["candidates"])}, links {len(L["links"])}; '
          f'free {free:.1f} GB, scan/ {used:.1f} MB')
    for r in L['runs'][-5:]:
        print(' ', {k: v for k, v in r.items() if k != 'tiles'}, len(r['tiles']), 'tiles')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'plan':
        plan()
    elif a[0] == 'run':
        hours = float(a[a.index('--hours') + 1]) if '--hours' in a else 2.0
        nf = int(a[a.index('--fields') + 1]) if '--fields' in a else None
        run(hours, nf, followup='--no-followup' not in a)
    elif a[0] == 'gate':
        gate(int(a[1]), float(a[2]), float(a[3]))
    elif a[0] == 'status':
        status()
    elif a[0] == 'tile':
        from tess_stars2px import tess_stars2px_function_entry as f2p
        sec, ra, dec = int(a[1]), float(a[2]), float(a[3])
        r = f2p(1, ra, dec, trySector=sec)
        t = dict(sector=sec, cam=int(r[4][0]), ccd=int(r[5][0]), col=float(r[6][0]), row=float(r[7][0]), ra=ra, dec=dec)
        L = load_ledger(); res = run_tile(t, L, 'manual'); save_ledger(L)
        for d in res['search'][:10]:
            print(' ', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()})
