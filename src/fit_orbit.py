"""Least-squares orbit from TESS detections (reference positions + mean motions) plus ground-based positions.

State: barycentric (r, v) at the first TESS detection's emission epoch. Two-body (Sun + planets' mass),
light time, geocentric observer. Ground positions get an error floor `floor` (arcsec) that covers the
two-body approximation and topocentric parallax (~0.2" at 40 au); TESS uses sigma = 0.05 px/d and 0.4 px.
"""
import sys, numpy as np
sys.path.insert(0, 'src'); import link as L, archival as A
from scipy.optimize import least_squares

ARC = np.radians(1 / 3600)


def tess_resid(state, d, S):
    r0, v0, t0 = state
    D = np.linalg.norm(r0 - S.robs)
    for _ in range(3):
        r, v = L.propagate(r0, v0, S.jd - D / L.C_AUD - t0); D = np.linalg.norm(r - S.robs)
    p = L.predicted_pix_rate(r[None], v[None], S.robs, S.vobs, d['u'], d['Jinv'])[0]
    u = (r - S.robs) / D
    ra, dec = np.radians(d['ra']), np.radians(d['dec'])
    ea = np.array([-np.sin(ra), np.cos(ra), 0]); ed = np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
    dpix = d['Jinv'] @ np.array([np.dot(u - d['u'], ea), np.dot(u - d['u'], ed)])
    return np.concatenate([(p - [d['vx'], d['vy']]) / L.SIG, dpix / L.SIG_POS])


def ground_resid(state, obs, floor):
    """obs: list of dict(jd, ra, dec, sig) -> residuals in units of sigma (RA*cosDec, Dec)."""
    out = []
    for o in obs:
        ra, dec, _ = A.radec_at(state, o['jd'])[0]
        s = np.hypot(o.get('sig', 0.1), floor)
        dra = ((ra - o['ra'] + 180) % 360 - 180) * np.cos(np.radians(o['dec'])) * 3600
        out += [dra / s, (dec - o['dec']) * 3600 / s]
    return np.array(out)


def fit(dets, secs, ground, state0, floor=1.0):
    r0, v0, t0 = state0
    x0 = np.concatenate([r0, v0 * 100])
    def f(x):
        st = (x[:3], x[3:] / 100, t0)
        return np.concatenate([tess_resid(st, d, S) for d, S in zip(dets, secs)] + [ground_resid(st, ground, floor)])
    res = least_squares(f, x0, x_scale='jac', method='lm')
    st = (res.x[:3], res.x[3:] / 100, t0)
    a, e, i, qq = L.elements(st[0][None], st[1][None])
    nt = 4 * len(dets)
    return dict(state=st, chi2=float(np.sum(res.fun ** 2)), chi2_tess=float(np.sum(res.fun[:nt] ** 2)),
                resid_ground=res.fun[nt:].reshape(-1, 2) * np.hypot(0.1, floor) if len(ground) else np.zeros((0, 2)),
                a=float(a[0]), e=float(e[0]), i=float(i[0]), q=float(qq[0]), n=len(res.fun))
