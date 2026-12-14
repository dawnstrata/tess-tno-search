"""Archival recovery of TESS-linked objects (after Han et al. 2026b, Sec. 2.5).

1. Orbit posterior from the TESS link: parametric bootstrap. Each sample perturbs every detection's motion by
   N(0, 0.05 px/d) per component and its reference position by N(0, 0.4 px) per axis, then refits the
   link (triplet or pair). Returns barycentric states at the first detection's emission epoch.
2. Ephemeris of every sample at arbitrary epochs (two-body, light-time, geocentric; topocentric parallax at
   >30 au is <0.3 arcsec and is ignored at this stage).
3. Pan-STARRS1 DR2 single-epoch detections (MAST catalogs API) inside the predicted cloud, requiring
   within-night pairs that move as the orbit does (stars do not move).
"""
import sys, json, copy, numpy as np
sys.path.insert(0, 'src'); import link as L

RNG = np.random.default_rng(1)


def _perturb(d, rng, sig_v=L.SIG, sig_p=L.SIG_POS):
    d = dict(d)
    d['vx'] = d['vx'] + rng.normal(0, sig_v); d['vy'] = d['vy'] + rng.normal(0, sig_v)
    dpix = rng.normal(0, sig_p, 2)
    dra, ddec = d['J'] @ dpix                                     # rad (RA*cosDec, Dec)
    d['ra'] = d['ra'] + np.degrees(dra) / np.cos(np.radians(d['dec'])); d['dec'] = d['dec'] + np.degrees(ddec)
    d['u'] = L.unit(d['ra'], d['dec'])
    return d


def state_from_DA_DC(dA, SA, dC, SC, DA, DC):
    rA = SA.robs + DA * dA['u']; rC = SC.robs + DC * dC['u']
    tA = SA.jd - DA / L.C_AUD; tC = SC.jd - DC / L.C_AUD
    vA, _ = L.lambert(rA[None], rC[None], np.array([tC - tA]))
    return rA, vA[0], tA


def posterior(dets, sectors, n=100, rng=RNG):
    """dets/sectors: 2 or 3 linked detections in time order. Returns list of (r, v, t_emit) and chi2s."""
    out, chis = [], []
    nominal = fit(dets, sectors)
    for k in range(n):
        pd = [_perturb(d, rng) for d in dets]
        r = fit(pd, sectors, x0=np.log([nominal['DA'], nominal['DC']]))
        if not np.isfinite(r['chi2']) or r['chi2'] >= 1e8:
            continue
        out.append(state_from_DA_DC(pd[0], sectors[0], pd[-1], sectors[-1], r['DA'], r['DC'])); chis.append(r['chi2'])
    return nominal, out, np.array(chis)


def fit(dets, sectors, x0=None):
    if len(dets) == 3:
        return L.link_triplet(dets[0], sectors[0], dets[1], sectors[1], dets[2], sectors[2], x0=x0)
    r = L.link_pair(dets[0], sectors[0], dets[1], sectors[1])
    return dict(r, DA=r.get('D1', np.nan), DC=r.get('D2', np.nan))


def radec_at(state, jd):
    """Geocentric astrometric RA, Dec (deg) and distance of one sample at epochs jd (TDB)."""
    r0, v0, t0 = state
    jd = np.atleast_1d(jd)
    robs, _ = L.observer(jd)
    robs = np.atleast_2d(robs.T) if robs.ndim == 2 else robs[None]
    out = np.empty((len(jd), 3))
    for k, t in enumerate(jd):
        D = np.linalg.norm(r0 - robs[k])
        for _ in range(3):
            r, _v = L.propagate(r0, v0, t - D / L.C_AUD - t0)
            d = r - robs[k]; D = np.linalg.norm(d)
        out[k] = np.degrees(np.arctan2(d[1], d[0])) % 360, np.degrees(np.arcsin(d[2] / D)), D
    return out


def cloud(states, jd):
    """(n_samples, n_epochs, 3) predicted RA, Dec, Delta."""
    return np.array([radec_at(s, jd) for s in states])


def load_link(keys, local=False):
    """keys: [(results_json_basename, index_in_passing_list), ...] in time order -> dets, sectors."""
    dets, secs = [], []
    for fn, i in keys:
        S = L.Sector(fn if '/' in fn else f'results/{fn}.json', local=local)
        if isinstance(i, dict):         # scan links identify the detection by its (x0, y0, vx, vy)
            i = next(k for k, d in enumerate(S.dets) if all(abs(d[c] - i[c]) < 1e-6 for c in ('x0', 'y0', 'vx', 'vy')))
        dets.append(S.dets[i]); secs.append(S)
    return dets, secs
