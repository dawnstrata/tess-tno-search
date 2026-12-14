"""Stage-2 of the scan: where could a single-sector candidate be in another sector?

A detection gives a sky position and a 2-D apparent rate at one epoch; distance D and radial velocity are
unknown. Sample D log-uniform in [DMIN, DMAX] and v_r uniform in +-6 km/s, perturb the rate by its 0.05 px/d
error, form the barycentric state (r = r_obs + D u, v = v_obs + D du/dt + v_r u), keep samples whose orbits pass
the linker's priors (bound, e < 0.9, q > 15 au, i <= 60 deg), propagate two-body (light time included) to the
target epoch and map onto the target sector's CCDs with tess-point. A sector is worth fetching only if <= MAX_TILES
TESScut tiles (120 x 80 px) cover >= MIN_COVER of the cloud: slow (distant) candidates are predictable years
ahead, fast ones only in adjacent/overlapping sectors. This is the sample-efficiency step: candidates whose
future positions are unpredictable cost nothing more.
"""
import numpy as np
import link as L

KMS = 1.0 / 1731.456836805555          # au/day per km/s
TILE_W, TILE_H = 120, 80
CORE_W, CORE_H = 50, 30                 # +-px from tile centre counted as covered (track must stay on chip)
MAX_TILES, MIN_COVER = 3, 0.6


def det_sky_rate(det):
    """3-D du/dt (rad/day) of a detection with its pixel Jacobian J."""
    w = det['J'] @ np.array([det['vx'], det['vy']])
    ra, dec = np.radians(det['ra']), np.radians(det['dec'])
    ea = np.array([-np.sin(ra), np.cos(ra), 0.0])
    ed = np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
    return w[0] * ea + w[1] * ed, ea, ed


def sample_states(det, S, n=40000, dmin=8.0, dmax=2500.0, vr_kms=6.0, rng=None):
    """Barycentric states at the detection's emission epoch that pass the linker's orbit priors."""
    rng = rng or np.random.default_rng(0)
    D = np.exp(rng.uniform(np.log(dmin), np.log(dmax), n))
    vr = rng.uniform(-vr_kms, vr_kms, n) * KMS
    pert = rng.normal(0, L.SIG, (n, 2))
    u = det['u']
    _, ea, ed = det_sky_rate(det)
    w2 = (det['J'] @ (np.array([det['vx'], det['vy']])[:, None] + pert.T)).T          # (n, 2) rad/day
    w3 = w2[:, :1] * ea + w2[:, 1:] * ed
    r = S.robs + D[:, None] * u
    # vr is the object's own (barycentric) radial velocity; the observer's line-of-sight motion (up to ~30 km/s
    # away from opposition) is removed. Bug to 2026-12-11: vr was topocentric, so off-opposition objects were
    # wrongly rejected (a 40 au circular orbit in S42 has -18 km/s topocentric).
    v = S.vobs - np.dot(S.vobs, u) * u + D[:, None] * w3 + vr[:, None] * u
    a, e, inc, q = L.elements(r, v)
    ok = (a > 0) & (e < 0.9) & (q > 15) & (inc <= 60)
    t_emit = S.jd - D / L.C_AUD
    return r[ok], v[ok], t_emit[ok], D[ok]


def predict(states, jd):
    """Geocentric RA, Dec (deg) of each sampled state at epoch jd (light time included)."""
    r0s, v0s, t0s, _ = states
    robs, _ = L.observer(jd)
    out = np.empty((len(r0s), 2))
    for k, (r0, v0, t0) in enumerate(zip(r0s, v0s, t0s)):
        D = np.linalg.norm(r0 - robs)
        for _ in range(2):
            r, _v = L.propagate(r0, v0, jd - D / L.C_AUD - t0)
            d = r - robs; D = np.linalg.norm(d)
        out[k] = np.degrees(np.arctan2(d[1], d[0])) % 360, np.degrees(np.arcsin(d[2] / D))
    return out


def tile_cover(radec, sector, max_tiles=MAX_TILES):
    """Greedy cover of the predicted cloud by TESScut tiles in `sector`. Returns tiles and covered fraction."""
    from tess_stars2px import tess_stars2px_function_entry as f2p
    from tess_stars2px import tess_stars2px_reverse_function_entry as rev
    n = len(radec)
    r = f2p(np.arange(n), radec[:, 0], radec[:, 1], trySector=int(sector))
    ids, sec, cam, ccd, col, row = r[0], r[3], r[4], r[5], r[6], r[7]
    m = sec == sector
    ids, cam, ccd, col, row = ids[m], cam[m], ccd[m], col[m], row[m]
    left = np.ones(len(ids), bool); tiles = []; covered = set()
    for _ in range(max_tiles):
        if not left.any():
            break
        best, bk = None, -1
        idx = np.where(left)[0]
        cand = idx if len(idx) <= 400 else np.random.default_rng(0).choice(idx, 400, replace=False)
        for j in cand:          # tile centred on a cloud point; count others it covers on the same CCD
            inside = left & (cam == cam[j]) & (ccd == ccd[j]) & (np.abs(col - col[j]) <= CORE_W) & (np.abs(row - row[j]) <= CORE_H)
            if inside.sum() > bk:
                bk, best = inside.sum(), (j, inside)
        j, inside = best
        # centre the tile on the covered points' median, keep it on silicon (cols 45..2092, rows 1..2048 science area)
        cc = float(np.clip(np.median(col[inside]), 45 + TILE_W / 2, 2092 - TILE_W / 2))
        rr = float(np.clip(np.median(row[inside]), 1 + TILE_H / 2, 2048 - TILE_H / 2))
        inside = left & (cam == cam[j]) & (ccd == ccd[j]) & (np.abs(col - cc) <= CORE_W) & (np.abs(row - rr) <= CORE_H)
        ra, dec, _ = rev(int(sector), int(cam[j]), int(ccd[j]), cc, rr)
        tiles.append(dict(sector=int(sector), cam=int(cam[j]), ccd=int(ccd[j]), col=cc, row=rr, ra=float(ra), dec=float(dec),
                          frac=float(inside.sum() / n)))
        covered |= set(ids[inside].tolist()); left &= ~inside
    return tiles, len(covered) / max(n, 1)


def plan_followup(det, S, sectors_jd, max_tiles=MAX_TILES, min_cover=MIN_COVER, nsub=300, dmax=2500.0):
    """For each candidate target sector (dict sector -> mid jd) return tiles if the cloud is coverable."""
    st = sample_states(det, S, dmax=dmax)
    if len(st[0]) == 0:
        return dict(n_states=0, D_range=None, plans={})
    rng = np.random.default_rng(1)
    k = rng.choice(len(st[0]), min(nsub, len(st[0])), replace=False)
    sub = tuple(x[k] for x in st)
    plans = {}
    for sec, jd in sectors_jd.items():
        rd = predict(sub, jd)
        tiles, frac = tile_cover(rd, sec, max_tiles)
        plans[int(sec)] = dict(tiles=tiles, cover=frac, ok=bool(frac >= min_cover and len(tiles) > 0),
                               spread_deg=float(np.hypot(np.std(rd[:, 0]) * np.cos(np.radians(np.mean(rd[:, 1]))), np.std(rd[:, 1]))))
    return dict(n_states=int(len(st[0])), D_range=[float(np.percentile(st[3], 2.5)), float(np.percentile(st[3], 97.5))], plans=plans)
