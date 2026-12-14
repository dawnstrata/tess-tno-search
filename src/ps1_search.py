"""Search Pan-STARRS1 DR2 for a TESS-linked object inside its orbit posterior (Han et al. 2026b, Sec. 2.5).

The TESS posterior is effectively a one-parameter family (along-track coordinates of the samples correlate at
>0.998 between 2010 and 2015). So each night's prediction is a thin ellipse, and a real object has the same
standardised along-track coordinate z on every night. Steps:
  1. PS1 visit nights near the predicted track: detection-table probes at 3 points along each month's ellipse.
  2. For each night, short-lived PS1 objects (nDetections <= 4, epochMean on that night) in 0.15-deg cones
     covering that night's ellipse (|z| < 4, cross-track < 5 sigma + 20").
  3. Candidates (z, cross-track) per night; groups on >= 2 nights with matching z are object hypotheses,
     verified by an orbit fit to TESS + PS1 (fit_orbit.py).
usage: python src/ps1_search.py <name> <posterior.pkl key> [mjd_min mjd_max]
"""
import sys, os, json, pickle, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'src'); import archival as A
from astroquery.mast import Catalogs

ZMAX, XMAX, RC = 4.0, 5.0, 0.15


def stats(C):
    """Cloud (n_samples, 3) -> mean (ra, dec), principal axes (unit vectors in arcsec frame), sigmas."""
    ra0, dec0 = np.mean(C[:, 0]), np.mean(C[:, 1]); cd = np.cos(np.radians(dec0))
    X = np.vstack([(C[:, 0] - ra0) * cd * 3600, (C[:, 1] - dec0) * 3600])
    w, V = np.linalg.eigh(np.cov(X))
    return dict(ra=ra0, dec=dec0, cd=cd, vmaj=V[:, 1], vmin=V[:, 0], smaj=np.sqrt(w[1]), smin=np.sqrt(w[0]))


def project(st, ra, dec):
    d = np.vstack([(np.asarray(ra) - st['ra']) * st['cd'] * 3600, (np.asarray(dec) - st['dec']) * 3600])
    z, x = st['vmaj'] @ d / st['smaj'], st['vmin'] @ d                       # z (sigma), cross-track (arcsec)
    return (z.item(), x.item()) if z.size == 1 else (z, x)


def along_axis(st, z):
    p = st['vmaj'] * z * st['smaj']
    return st['ra'] + p[0] / 3600 / st['cd'], st['dec'] + p[1] / 3600


def q(kind, ra, dec, r, **kw):
    for attempt in range(4):
        try:
            if kind == 'det':
                return Catalogs.query_criteria(coordinates=f'{ra} {dec}', radius=r, catalog='PANSTARRS', table='detection',
                                               data_release='dr2', columns=['objID', 'obsTime'], **kw)
            return Catalogs.query_criteria(coordinates=f'{ra} {dec}', radius=r, catalog='PANSTARRS', table='mean',
                                           data_release='dr2', nDetections=[('lte', 4)],
                                           columns=['objID', 'raMean', 'decMean', 'nDetections', 'epochMean',
                                                    'gMeanPSFMag', 'rMeanPSFMag', 'iMeanPSFMag', 'zMeanPSFMag', 'qualityFlag'], **kw)
        except Exception as e:
            err = e; time.sleep(5 * (attempt + 1))
    print('query failed', kind, ra, dec, err); return None


def main(name, key, mjd0=55000, mjd1=57200, post='results/posterior_tess.pkl', outdir='results'):
    res = pickle.load(open(post, 'rb'))[key]
    states = res['states']
    # 1. visit nights: monthly probes along the ellipse
    tm = np.arange(mjd0, mjd1, 30.0)
    Cm = A.cloud(states, tm + 2400000.5)
    probes = []
    for k, t in enumerate(tm):
        st = stats(Cm[:, k])
        for z in (-2, 0, 2):
            probes.append((t, *along_axis(st, z)))
    with ThreadPoolExecutor(4) as ex:
        dets = list(ex.map(lambda p: q('det', p[1], p[2], 0.02), probes))
    nights = set()
    for (t, ra, dec), d in zip(probes, dets):
        if d is None or len(d) == 0:
            continue
        n = np.unique(np.floor(np.array(d['obsTime']) - 0.3))           # Hawaii night label
        nights |= set(int(x) for x in n if abs(x - t) <= 15.5)
    nights = sorted(nights)
    print(f'{name}: {len(probes)} probes -> {len(nights)} PS1 nights')
    # 2. transients per night
    Cn = A.cloud(states, np.array(nights) + 0.8 + 2400000.5)              # ~10 UT, mid-night in Hawaii
    Cn2 = A.cloud(states, np.array(nights) + 0.9 + 2400000.5)
    jobs = []
    for k, n in enumerate(nights):
        st = stats(Cn[:, k]); st2 = stats(Cn2[:, k])
        rate = np.array([(st2['ra'] - st['ra']) * st['cd'] * 3600, (st2['dec'] - st['dec']) * 3600]) / 0.1   # "/day
        L = ZMAX * st['smaj'] / 3600
        nc = max(1, int(np.ceil(2 * L / (1.6 * RC))))
        for z in np.linspace(-ZMAX, ZMAX, nc) if nc > 1 else [0.0]:
            ra, dec = along_axis(st, z)
            jobs.append((n, k, ra, dec, st, rate))
    print(f'{len(jobs)} cone-night queries')
    t0 = time.time(); cache = f'{outdir}/ps1_{name}_raw.pkl'
    if os.path.exists(cache) and pickle.load(open(cache, 'rb'))[0] == [(j[0], j[2], j[3]) for j in jobs]:
        out = pickle.load(open(cache, 'rb'))[1]
    else:
        with ThreadPoolExecutor(4) as ex:
            out = list(ex.map(lambda j: q('mean', j[2], j[3], RC, epochMean=[('gte', j[0] + 0.3), ('lte', j[0] + 1.3)]), jobs))
        pickle.dump(([(j[0], j[2], j[3]) for j in jobs], out), open(cache, 'wb'))
    print(f'queries done in {time.time() - t0:.0f} s')
    cand, seen = [], set()
    for (n, k, ra, dec, st, rate), tab in zip(jobs, out):
        if tab is None:
            continue
        for row in tab:
            if row['objID'] in seen:
                continue
            seen.add(row['objID'])
            dt = row['epochMean'] - (n + 0.8)
            ra_c = row['raMean'] - rate[0] * dt / 3600 / st['cd']; dec_c = row['decMean'] - rate[1] * dt / 3600
            z, x = project(st, ra_c, dec_c)
            if abs(z) < ZMAX and abs(x) < XMAX * st['smin'] + 20:
                cand.append(dict(objID=int(row['objID']), night=n, mjd=float(row['epochMean']), ra=float(row['raMean']),
                                 dec=float(row['decMean']), nDet=int(row['nDetections']), z=float(z), x=float(x),
                                 smaj=float(st['smaj']), smin=float(st['smin']),
                                 mag={b: (float(row[f'{b}MeanPSFMag']) if row[f'{b}MeanPSFMag'] is not np.ma.masked else None) for b in 'griz'}))
    print(f'{len(seen)} transients returned, {len(cand)} inside the clouds')
    json.dump(dict(name=name, nights=nights, candidates=cand), open(f'{outdir}/ps1_{name}.json', 'w'), indent=1)
    # 3. groups: same z (within dz) on >= 2 nights
    cand.sort(key=lambda c: c['z'])
    dz = 0.05
    groups = []
    for c in cand:
        g = [d for d in cand if abs(d['z'] - c['z']) < dz and abs(d['x']) < 3 * d['smin'] + 5]
        if len({d['night'] for d in g}) >= 2:
            groups.append((len({d['night'] for d in g}), c['z'], g))
    groups.sort(key=lambda g: -g[0])
    shown = set()
    for nn, z, g in groups[:30]:
        k = round(z, 1)
        if k in shown:
            continue
        shown.add(k)
        print(f'  z={z:+.3f}: {nn} nights  ' + ', '.join(f"{d['night']}({d['x']:+.0f}\")" for d in sorted(g, key=lambda d: d['night'])))


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], a[1], *(map(float, a[2:4]) if len(a) > 2 else ()))
