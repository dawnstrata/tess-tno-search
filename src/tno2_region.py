"""Where can TESS TNO-2 be? Map every 2019 sky position consistent with all published constraints.

Han et al. 2026b give a, e, i, q (exact), r and Delta in S19/S59/S73 (0.1 au), the CCDs (S19 1-4, S59 1-4,
S73 1-3), "57 au ... 5 deg from the Galactic plane at declination +39 deg"; Anthropic's article says it moved
~7 Moon widths (~3.5 deg) in ~4 years. The three missing angles are fixed by the 2019 sky position plus the r
values, so we grid the 2019 position, solve (Omega, omega, M) at each node, and test everything else.
"""
import sys, json, numpy as np
sys.path.insert(0, 'src')
from orbit import helio_xyz, radec
from scipy.optimize import least_squares
from astropy.time import Time
from astropy.coordinates import SkyCoord
import astropy.units as u
from tess_stars2px import tess_stars2px_function_entry as f2p

a, e, inc, ep = 62.645, 0.45106, 16.40040, 2460000.5
mids = Time(['2019-12-10', '2022-12-10', '2023-12-20'], scale='tdb').jd
sec = [19, 59, 73]; ccd = [(1, 4), (1, 4), (1, 3)]
r_obs = np.array([57.8, 56.7, 56.3]); d_obs = np.array([56.9, 55.7, 55.3])


def solve(ra, dec, x0):
    def res(p):
        pos = helio_xyz(a, e, inc, *p, ep, mids); r = np.linalg.norm(pos, axis=0)
        rr, dd, _ = radec(a, e, inc, *p, ep, mids[0])[0]
        return np.concatenate([(r - r_obs) / 0.05, [((rr - ra + 180) % 360 - 180) * np.cos(np.radians(dec)) / 0.002, (dd - dec) / 0.002]])
    s = least_squares(res, x0)
    return s.x % 360, s


x0 = np.load('refs/tno2_elements.npy')[3:6]
ra0, dec0 = radec(a, e, inc, *x0, ep, mids[0])[0][:2]
rows = []
grid = [(ra0 + dx / np.cos(np.radians(dec0)), dec0 + dy) for dy in np.arange(-3, 3.01, 0.2) for dx in np.arange(-7, 1.01, 0.2)]
warm = {}
for ra, dec in grid:
    key = (round(dec, 2))
    p, s = solve(ra, dec, warm.get(key, x0))
    warm[key] = p
    P = radec(a, e, inc, *p, ep, mids)
    r = np.linalg.norm(helio_xyz(a, e, inc, *p, ep, mids), axis=0)
    okr = np.all(np.abs(r - r_obs) <= 0.051); okd = np.all(np.abs(P[:, 2] - d_obs) <= 0.051)
    on = []
    for k in range(3):
        o = f2p(1, P[k, 0], P[k, 1])
        on.append(any(s_ == sec[k] and (c_, k_) == ccd[k] for s_, c_, k_ in zip(o[3], o[4], o[5])))
    g = SkyCoord(P[0, 0] * u.deg, P[0, 1] * u.deg).galactic
    move = SkyCoord(P[0, 0] * u.deg, P[0, 1] * u.deg).separation(SkyCoord(P[2, 0] * u.deg, P[2, 1] * u.deg)).deg
    rows.append(dict(ra=float(ra), dec=float(dec), Om=float(p[0]), w=float(p[1]), M=float(p[2]), okr=bool(okr), okd=bool(okd),
                     ccd=on, b=float(g.b.deg), l=float(g.l.deg), move=float(move),
                     pos=[[float(x) for x in q] for q in P]))
json.dump(rows, open('refs/tno2_region.json', 'w'))
R = rows
print(f'{len(R)} trial positions around RA {ra0:.2f} Dec {dec0:.2f}')
for lab, f in [('r fits (0.05 au)', lambda q: q['okr']), ('+ Delta fits', lambda q: q['okr'] and q['okd']),
               ('+ CCDs S19 1-4, S59 1-4, S73 1-3', lambda q: q['okr'] and q['okd'] and all(q['ccd'])),
               ('+ |b| 4-6 deg', lambda q: q['okr'] and q['okd'] and all(q['ccd']) and 4 <= abs(q['b']) <= 6),
               ('+ Dec 38.5-39.5 (2019)', lambda q: q['okr'] and q['okd'] and all(q['ccd']) and 4 <= abs(q['b']) <= 6 and 38.5 <= q['dec'] <= 39.5)]:
    S = [q for q in R if f(q)]
    print(f'{lab:36s}: {len(S):4d}', (f"RA {min(q['ra'] for q in S):.2f}-{max(q['ra'] for q in S):.2f}  Dec {min(q['dec'] for q in S):.2f}-{max(q['dec'] for q in S):.2f}  "
                                    f"b {min(q['b'] for q in S):+.1f}..{max(q['b'] for q in S):+.1f}  move {min(q['move'] for q in S):.2f}-{max(q['move'] for q in S):.2f} deg") if S else '')
