"""Fit TNO-2's three unknown angles to a candidate S19 detection (position + rate) plus the published r values,
then predict its S59 and S73 positions with uncertainties (Monte Carlo over the measurement errors)."""
import sys, json, numpy as np
sys.path.insert(0, 'src'); import pipeline as P
from orbit import radec, helio_xyz
from scipy.optimize import least_squares
from astropy.time import Time
from tess_stars2px import tess_stars2px_function_entry as f2p

a, e, inc, ep = 62.645, 0.45106, 16.40040, 2460000.5
res_file, xdet, ydet, vx, vy = sys.argv[1], *map(float, sys.argv[2:6])
d = json.load(open(res_file)); w = P.cutout_wcs(d['file']); jd = d['tref_btjd'] + 2457000
mids = Time(['2019-12-10', '2022-12-10', '2023-12-20'], scale='tdb').jd
r_obs = np.array([57.8, 56.7, 56.3])
targets = {59: Time(['2022-11-27', '2022-12-23'], scale='tdb').jd.mean(), 73: Time(['2023-12-07', '2024-01-03'], scale='tdb').jd.mean()}

def model(p, jdl):
    return radec(a, e, inc, *p, ep, jdl)

def fit(x, y, vxx, vyy, r):
    def res(p):
        P3 = model(p, [jd - 1, jd, jd + 1]); px, py = w.world_to_pixel_values(P3[:, 0], P3[:, 1])
        rr = np.linalg.norm(helio_xyz(a, e, inc, *p, ep, mids), axis=0)
        return np.concatenate([[(px[1] - x) / 0.4, (py[1] - y) / 0.4, ((px[2] - px[0]) / 2 - vxx) / 0.05, ((py[2] - py[0]) / 2 - vyy) / 0.05],
                               (rr - r) / 0.03])
    best = None
    for q in json.load(open('refs/tno2_region_B.json')) + json.load(open('refs/tno2_region_A.json')):
        s = least_squares(res, [q['Om'], q['w'], q['M']])
        if best is None or s.cost < best.cost:
            best = s
    return best

b = fit(xdet, ydet, vx, vy, r_obs)
print('best fit: Omega %.3f omega %.3f M %.3f  chi2 %.2f' % (*(b.x % 360), 2 * b.cost), ' resid', np.round(b.fun, 2))
rng = np.random.default_rng(0); samples = []
for k in range(40):
    s = least_squares(lambda p: 0, b.x) if False else None
    bb = fit(xdet + rng.normal(0, 0.4), ydet + rng.normal(0, 0.4), vx + rng.normal(0, 0.05), vy + rng.normal(0, 0.05),
             r_obs + rng.uniform(-0.05, 0.05, 3))
    samples.append(bb.x)
out = {}
for sec, tj in targets.items():
    pts = np.array([model(p, tj)[0] for p in [b.x] + samples])
    pix = []
    for ra, dec, D in pts:
        o = f2p(1, ra, dec); pix += [(s_, c, k, x, y) for s_, c, k, x, y in zip(o[3], o[4], o[5], o[6], o[7]) if s_ == sec]
    pix = np.array(pix)
    print(f'S{sec}: RA {pts[0,0]:.4f} Dec {pts[0,1]:.4f} Delta {pts[0,2]:.2f}; spread RA {np.ptp(pts[:,0])*3600*np.cos(np.radians(pts[0,1])):.0f}" Dec {np.ptp(pts[:,1])*3600:.0f}";'
          f' CCDs {sorted(set(map(tuple, pix[:, 1:3].astype(int))))}; col {pix[:,3].min():.0f}-{pix[:,3].max():.0f} row {pix[:,4].min():.0f}-{pix[:,4].max():.0f}')
    out[sec] = dict(ra=float(pts[0, 0]), dec=float(pts[0, 1]), col=float(np.median(pix[:, 3])), row=float(np.median(pix[:, 4])),
                    cam=int(pix[0, 1]), ccd=int(pix[0, 2]))
json.dump(dict(angles=list(b.x % 360), pred=out), open('refs/tno2_candidate_pred.json', 'w'), indent=1)
