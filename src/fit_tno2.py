"""Reconstruct the missing angles of TESS TNO-2 (Han et al. 2026b) from published a,e,i,
heliocentric distances r at three TESS sectors (Table 2) and the heliocentric position read off Fig 1."""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from orbit import helio_xyz, radec
from scipy.optimize import least_squares
from astropy.time import Time

a, e, inc = 62.645, 0.45106, 16.40040
ep = 2460000.5
mids = Time(['2019-12-10', '2022-12-10', '2023-12-21'], scale='tdb').jd
r_obs = np.array([57.8, 56.7, 56.3])
xyz19 = np.array([5.5, 54.0, 15.0])     # read from Fig. 1a/b (first dot of TNO-2), +-1.5 au

def resid(p):
    Om, w, M0 = p
    pos = helio_xyz(a, e, inc, Om, w, M0, ep, mids)
    r = np.linalg.norm(pos, axis=0)
    return np.concatenate([(r - r_obs)/0.1, (pos[:, 0] - xyz19)/1.5])

best = None
for Om in range(0, 360, 30):
    for w in range(0, 360, 30):
        for M0 in range(0, 360, 30):
            s = least_squares(resid, [Om, w, M0])
            if best is None or s.cost < best.cost: best = s
Om, w, M0 = best.x % 360
print(f"Omega={Om:.2f} omega={w:.2f} M(JD{ep})={M0:.2f}  cost={best.cost:.3f}")
print("resid:", np.round(resid(best.x), 2))
for name, jd in zip(['S19', 'S59', 'S73'], mids):
    ra, dec, d = radec(a, e, inc, Om, w, M0, ep, jd)[0]
    print(f"{name} JD{jd:.1f}: RA={ra:.3f} Dec={dec:.3f} Delta={d:.2f}")
np.save(__file__.rsplit('/', 2)[0] + '/refs/tno2_elements.npy', np.array([a, e, inc, Om, w, M0, ep]))
