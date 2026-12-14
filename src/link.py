"""Cross-sector linking of single-sector detections by Lambert's problem (after Han et al. 2026b, Sec. 2.4).

A detection supplies a sky position at its sector's reference epoch and the mean pixel-frame motion of its
track. For a pair of detections in two sectors we vary the two observer-to-object distances (D1, D2); the
two barycentric positions and the time between them fix a unique short-way two-body orbit (Lambert), which
predicts the four motion components. Accept if chi2 < 4 with sigma = 0.05 px/d per component, for a bound
prograde orbit with e < 0.9, q > 15 au, i <= 60 deg (ecliptic), distances 8-400 au.

Frames: barycentric ICRS, observer = Earth's centre (TESS's ~0.003 au orbit averages out of a 27-d
straight-line fit to <~0.5 px), light-time included, GM = Sun + planets (barycentric two-body).
"""
import json, numpy as np
from astropy.time import Time
from astropy.coordinates import get_body_barycentric_posvel
from astropy.io import fits
from astropy.wcs import WCS
import astropy.units as u
from scipy.optimize import minimize

GM = 0.01720209895 ** 2 * 1.00134          # au^3/d^2, Sun + planets
C_AUD = 173.144632674                        # speed of light, au/day
OBL = np.radians(23.43928)
SIG = 0.05                                   # px/day per motion component (Han et al.)
DMIN, DMAX = 8.0, 400.0                      # au; the scan's slow-mover regime raises DMAX (scan.py)


# ---------------------------------------------------------------- Lambert (universal variables, short way)
def _stumpff(z):
    z = np.asarray(z, float)
    S = np.empty_like(z); C = np.empty_like(z)
    sm = np.abs(z) < 1e-3; p = z > 1e-3; n = z < -1e-3
    zs = z[sm]; S[sm] = 1 / 6 - zs / 120 + zs ** 2 / 5040; C[sm] = 0.5 - zs / 24 + zs ** 2 / 720
    s = np.sqrt(z[p]); S[p] = (s - np.sin(s)) / s ** 3; C[p] = (1 - np.cos(s)) / z[p]
    s = np.sqrt(-z[n]); S[n] = (np.sinh(s) - s) / s ** 3; C[n] = (np.cosh(s) - 1) / (-z[n])
    return S, C


def lambert(r1, r2, tof, mu=GM):
    """Vectorised short-way zero-revolution Lambert. r1, r2: (...,3) au; tof: (...) days. Returns v1, v2."""
    R1 = np.linalg.norm(r1, axis=-1); R2 = np.linalg.norm(r2, axis=-1)
    cth = np.clip(np.sum(r1 * r2, -1) / (R1 * R2), -1, 1); th = np.arccos(cth)     # short way: th in [0, pi]
    A = np.sin(th) * np.sqrt(R1 * R2 / (1 - cth))
    def F(z):
        S, C = _stumpff(z)
        y = R1 + R2 + A * (z * S - 1) / np.sqrt(C)
        ok = y > 0
        yp = np.where(ok, y, 1e-30)
        f = (yp / C) ** 1.5 * S + A * np.sqrt(yp) - np.sqrt(mu) * tof
        return np.where(ok, f, -np.inf), y
    lo = np.full(np.shape(tof), -50.0); hi = np.full(np.shape(tof), 4 * np.pi ** 2 - 1e-6)
    for _ in range(70):                                  # F increases with z: bisection
        mid = 0.5 * (lo + hi); f, _ = F(mid)
        lo = np.where(f < 0, mid, lo); hi = np.where(f >= 0, mid, hi)
    z = 0.5 * (lo + hi); _, y = F(z)
    f = 1 - y / R1; g = A * np.sqrt(np.maximum(y, 0) / mu); gd = 1 - y / R2
    v1 = (r2 - f[..., None] * r1) / g[..., None]
    v2 = (gd[..., None] * r2 - r1) / g[..., None]
    return v1, v2


def elements(r, v, mu=GM):
    """a, e, i(ecliptic, deg), q from equatorial barycentric state."""
    rot = np.array([[1, 0, 0], [0, np.cos(OBL), np.sin(OBL)], [0, -np.sin(OBL), np.cos(OBL)]])
    r = r @ rot.T; v = v @ rot.T
    R = np.linalg.norm(r, axis=-1); V2 = np.sum(v * v, -1)
    h = np.cross(r, v); H = np.linalg.norm(h, axis=-1)
    a = 1 / (2 / R - V2 / mu)
    evec = np.cross(v, h) / mu - r / R[..., None]; e = np.linalg.norm(evec, axis=-1)
    inc = np.degrees(np.arccos(np.clip(h[..., 2] / H, -1, 1)))
    return a, e, inc, a * (1 - e)


# ---------------------------------------------------------------- detections
def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def observer(jd):
    p, v = get_body_barycentric_posvel('earth', Time(jd, format='jd', scale='tdb'))
    return p.xyz.to(u.au).value, v.xyz.to(u.au / u.day).value


def pix_jacobian(wcs, x, y, h=0.5):
    """2x2 matrix mapping pixel velocity (vx, vy) -> sky velocity (dRA*cosDec, dDec) in rad/px."""
    ra0, dec0 = wcs.pixel_to_world_values(x, y)
    J = np.zeros((2, 2))
    for k, (dx, dy) in enumerate(((h, 0), (0, h))):
        r1, d1 = wcs.pixel_to_world_values(x + dx, y + dy); r0, d0 = wcs.pixel_to_world_values(x - dx, y - dy)
        dra = ((r1 - r0 + 180) % 360 - 180) * np.cos(np.radians(dec0))
        J[:, k] = np.radians([dra, d1 - d0]) / (2 * h)
    return J


class Sector:
    """Detections of one search run (results/<name>.json) with everything the linker needs."""
    def __init__(self, fn, min_sn=5.5, which='search', label=None, local=False):
        d = json.load(open(fn))
        if local:                       # Han et al.'s local S/N (src/local_sn.py); tile-wide value kept as sn_tile
            for s in d[which]:
                s['sn_tile'] = s['sn']; s['sn'] = s['sn_local']
        self.label = label or fn; self.jd = d['tref_btjd'] + 2457000.0
        if 'wcs_hdr' in d:              # scan results carry their WCS (no cutout kept on disk)
            self.wcs = WCS(fits.Header.fromstring(d['wcs_hdr']))
        else:
            import pipeline as P; self.wcs = P.cutout_wcs(d['file'])
        dets = [s for s in d[which] if s['seg_ok'] and s['sn'] >= min_sn]
        if which == 'control':          # a time-reversed path is a false detection moving along +v
            dets = [dict(s, vx=-s['vx'], vy=-s['vy']) for s in dets]
        self.dets = dets; self.kind = which
        self.robs, self.vobs = observer(self.jd)
        for s in dets:
            s['u'] = unit(s['ra'], s['dec']); s['J'] = pix_jacobian(self.wcs, s['x0'], s['y0'])
            s['Jinv'] = np.linalg.inv(s['J'])


def predicted_pix_rate(r_obj, v_obj, robs, vobs, uvec, Jinv):
    """Pixel-frame apparent motion (px/day) of an object with barycentric state at emission."""
    d = r_obj - robs; D = np.linalg.norm(d, axis=-1)[..., None]; uu = d / D
    w = (v_obj - vobs - uu * np.sum(uu * (v_obj - vobs), -1)[..., None]) / D        # du/dt
    ra = np.arctan2(uu[..., 1], uu[..., 0]); dec = np.arcsin(uu[..., 2])
    ea = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], -1)
    ed = np.stack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], -1)
    sky = np.stack([np.sum(w * ea, -1), np.sum(w * ed, -1)], -1)                         # rad/day
    return sky @ Jinv.T


def link_pair(s1, S1, s2, S2, Dgrid=None, full=False):
    """Best chi2 over (D1, D2) for detections s1 (sector S1) and s2 (sector S2, later)."""
    def chi2_of(D1, D2):
        D1 = np.asarray(D1, float); D2 = np.asarray(D2, float)
        r1 = S1.robs + D1[..., None] * s1['u']; r2 = S2.robs + D2[..., None] * s2['u']
        t1 = S1.jd - D1 / C_AUD; t2 = S2.jd - D2 / C_AUD                  # emission epochs
        v1, v2 = lambert(r1, r2, t2 - t1)
        p1 = predicted_pix_rate(r1, v1, S1.robs, S1.vobs, s1['u'], s1['Jinv'])
        p2 = predicted_pix_rate(r2, v2, S2.robs, S2.vobs, s2['u'], s2['Jinv'])
        c = (np.sum((p1 - [s1['vx'], s1['vy']]) ** 2, -1) + np.sum((p2 - [s2['vx'], s2['vy']]) ** 2, -1)) / SIG ** 2
        return c, r1, v1
    if Dgrid is None:
        Dgrid = np.geomspace(DMIN, DMAX, int(round(80 * np.log(DMAX / DMIN) / np.log(50))))
    G1, G2 = np.meshgrid(Dgrid, Dgrid, indexing='ij')
    c, r1, v1 = chi2_of(G1, G2)
    a, e, inc, q = elements(r1, v1)
    good = (e < 0.9) & (q > 15) & (inc <= 60) & (a > 0)
    c = np.where(np.isfinite(c), c, np.inf)
    cg = np.where(good, c, np.inf)
    if not np.isfinite(cg).any():
        return dict(chi2=np.inf, chi2_any=float(np.nanmin(c)))
    k = np.unravel_index(np.argmin(cg), cg.shape)
    if cg[k] > 60:                     # grid step (5% in D) can't hide a link this bad: skip refinement
        return dict(chi2=float(cg[k]), D1=float(G1[k]), D2=float(G2[k]))
    x0 = np.log([G1[k], G2[k]])
    def obj(x):
        D1, D2 = np.exp(x)
        if not (DMIN <= D1 <= DMAX and DMIN <= D2 <= DMAX):
            return 1e9
        cc, rr, vv = chi2_of(np.array([D1]), np.array([D2]))
        aa, ee, ii, qq = elements(rr, vv)
        if not (ee[0] < 0.9 and qq[0] > 15 and ii[0] <= 60 and aa[0] > 0):
            return 1e9
        return float(cc[0])
    res = minimize(obj, x0, method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-4))
    D1, D2 = np.exp(res.x)
    cc, rr, vv = chi2_of(np.array([D1]), np.array([D2]))
    aa, ee, ii, qq = elements(rr, vv)
    out = dict(chi2=float(min(res.fun, cg[k])), D1=float(D1), D2=float(D2),
               a=float(aa[0]), e=float(ee[0]), i=float(ii[0]), q=float(qq[0]),
               r1=float(np.linalg.norm(rr[0])))
    return out


# ---------------------------------------------------------------- three-sector consistency
def propagate(r, v, dt, mu=GM):
    """Two-body propagation by universal-variable Kepler (f, g functions); dt in days, scalar."""
    R0 = np.linalg.norm(r); vr0 = np.dot(r, v) / R0; alpha = 2 / R0 - np.dot(v, v) / mu
    sm = np.sqrt(mu); X = sm * abs(alpha) * dt
    for _ in range(60):
        z = alpha * X * X; S, C = _stumpff(np.array([z]))
        S, C = S[0], C[0]
        F = R0 * vr0 / sm * X * X * C + (1 - alpha * R0) * X ** 3 * S + R0 * X - sm * dt
        dF = R0 * vr0 / sm * X * (1 - alpha * X * X * S) + (1 - alpha * R0) * X * X * C + R0
        dX = F / dF; X -= dX
        if abs(dX) < 1e-12:
            break
    z = alpha * X * X; S, C = _stumpff(np.array([z])); S, C = S[0], C[0]
    f = 1 - X * X / R0 * C; g = dt - X ** 3 / sm * S
    r1 = f * r + g * v; R1 = np.linalg.norm(r1)
    fd = sm / (R1 * R0) * (alpha * X ** 3 * S - X); gd = 1 - X * X / R1 * C
    return r1, fd * r + gd * v


SIG_POS = 0.4                                   # px, integer-pixel reference position


def link_triplet(dA, SA, dB, SB, dC, SC, x0=None):
    """One orbit through three sectors: Lambert A->C over (D_A, D_C), propagated to B. Observables: 6 motion
    components + the 2-D position at B (8), parameters 2 -> 6 dof. Returns chi2 and the orbit."""
    def model(x):
        DA, DC = np.exp(x)
        rA = SA.robs + DA * dA['u']; rC = SC.robs + DC * dC['u']
        tA = SA.jd - DA / C_AUD; tC = SC.jd - DC / C_AUD
        vA, vC = lambert(rA[None], rC[None], np.array([tC - tA])); vA = vA[0]; vC = vC[0]
        DB = np.linalg.norm(rA - SB.robs)
        for _ in range(3):                                         # light time at B
            rB, vB = propagate(rA, vA, SB.jd - DB / C_AUD - tA)
            DB = np.linalg.norm(rB - SB.robs)
        return rA, vA, rB, vB, rC, vC
    def chi2(x):
        D = np.exp(x)
        if not np.all((D >= DMIN) & (D <= DMAX)):
            return 1e9, None
        rA, vA, rB, vB, rC, vC = model(x)
        a, e, inc, q = elements(rA[None], vA[None])
        if not (e[0] < 0.9 and q[0] > 15 and inc[0] <= 60 and a[0] > 0):
            return 1e9, None
        c = 0.0
        for d, S, rr, vv in ((dA, SA, rA, vA), (dB, SB, rB, vB), (dC, SC, rC, vC)):
            p = predicted_pix_rate(rr[None], vv[None], S.robs, S.vobs, d['u'], d['Jinv'])[0]
            c += np.sum((p - [d['vx'], d['vy']]) ** 2) / SIG ** 2
        uB = (rB - SB.robs) / np.linalg.norm(rB - SB.robs)
        ra, dec = np.radians(dB['ra']), np.radians(dB['dec'])
        ea = np.array([-np.sin(ra), np.cos(ra), 0]); ed = np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
        dpix = dB['Jinv'] @ np.array([np.dot(uB - dB['u'], ea), np.dot(uB - dB['u'], ed)])
        c += np.sum(dpix ** 2) / SIG_POS ** 2
        return c, (rA, vA, dpix)
    if x0 is None:
        r = link_pair(dA, SA, dC, SC)
        if not np.isfinite(r['chi2']):
            return dict(chi2=np.inf)
        x0 = np.log([r['D1'], r['D2']])
    best = None
    for start in (x0, x0 + [0.05, 0.05], x0 - [0.05, 0.05]):
        res = minimize(lambda x: chi2(x)[0], start, method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-5))
        if best is None or res.fun < best.fun:
            best = res
    c, extra = chi2(best.x)
    if extra is None:
        return dict(chi2=float(c))
    rA, vA, dpix = extra
    a, e, inc, q = elements(rA[None], vA[None])
    DA, DC = np.exp(best.x)
    return dict(chi2=float(c), DA=float(DA), DC=float(DC), a=float(a[0]), e=float(e[0]), i=float(inc[0]),
                q=float(q[0]), dposB=[float(dpix[0]), float(dpix[1])])
