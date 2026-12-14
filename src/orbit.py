"""Minimal two-body orbit tools (heliocentric, ecliptic J2000) for TNO track prediction."""
import numpy as np
from astropy.time import Time
from astropy.coordinates import get_body_barycentric, SkyCoord, GeocentricTrueEcliptic, HeliocentricMeanEcliptic, CartesianRepresentation
import astropy.units as u

GM = 0.01720209895**2  # au^3/day^2
OBL = np.deg2rad(23.43928)

def kepler_E(M, e):
    E = M.copy() if np.ndim(M) else M
    for _ in range(50):
        E = E - (E - e*np.sin(E) - M)/(1 - e*np.cos(E))
    return E

def helio_xyz(a, e, i, Om, w, M0, epoch_jd, jd):
    """Heliocentric ecliptic position (au). angles in degrees."""
    i, Om, w, M0 = map(np.deg2rad, (i, Om, w, M0))
    n = np.sqrt(GM/a**3)
    M = M0 + n*(np.asarray(jd) - epoch_jd)
    E = kepler_E(np.asarray(M, float), e)
    xo = a*(np.cos(E) - e); yo = a*np.sqrt(1-e*e)*np.sin(E)
    cO, sO, ci, si, cw, sw = np.cos(Om), np.sin(Om), np.cos(i), np.sin(i), np.cos(w), np.sin(w)
    x = (cO*cw - sO*sw*ci)*xo + (-cO*sw - sO*cw*ci)*yo
    y = (sO*cw + cO*sw*ci)*xo + (-sO*sw + cO*cw*ci)*yo
    z = (sw*si)*xo + (cw*si)*yo
    return np.array([x, y, z])

def ecl_to_eq(v):
    x, y, z = v
    return np.array([x, y*np.cos(OBL) - z*np.sin(OBL), y*np.sin(OBL) + z*np.cos(OBL)])

def radec(a, e, i, Om, w, M0, epoch_jd, jd, observer='earth'):
    """Astrometric RA/Dec (deg) seen from Earth's centre. TESS is <~0.003 au from Earth, so the
    parallax at 55 au is <~10 arcsec (<0.5 px) -- fine for cutouts, NOT for final astrometry."""
    jd = np.atleast_1d(jd)
    t = Time(jd, format='jd', scale='tdb')
    sun = get_body_barycentric('sun', t).xyz.to(u.au).value
    obs = get_body_barycentric(observer, t).xyz.to(u.au).value
    out = []
    for k in range(len(jd)):
        # light-time iteration
        tt = jd[k]
        for _ in range(3):
            p = ecl_to_eq(helio_xyz(a, e, i, Om, w, M0, epoch_jd, tt)) + sun[:, k]
            d = p - obs[:, k]
            tt = jd[k] - np.linalg.norm(d)*499.004784/86400
        ra = np.degrees(np.arctan2(d[1], d[0])) % 360
        dec = np.degrees(np.arcsin(d[2]/np.linalg.norm(d)))
        out.append((ra, dec, np.linalg.norm(d)))
    return np.array(out)
