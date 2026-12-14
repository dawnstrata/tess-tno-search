"""Horizons ephemerides (observer = TESS, -95) + TESScut cutouts for known-object validation."""
import sys, json, numpy as np
from astroquery.jplhorizons import Horizons
from astroquery.mast import Tesscut
from astropy.coordinates import SkyCoord; import astropy.units as u
from tess_stars2px import tess_stars2px_function_entry as f2p
sector, start, stop = int(sys.argv[1]), sys.argv[2], sys.argv[3]
objs = sys.argv[4:]
out = {}
for o in objs:
    eph = Horizons(id=o, location='500@-95', epochs={'start': start, 'stop': stop, 'step': '6h'}).ephemerides()
    ra, dec, jd = np.array(eph['RA']), np.array(eph['DEC']), np.array(eph['datetime_jd'])
    np.save(f'refs/eph_{o.replace(" ","_")}_s{sector}.npy', np.column_stack([jd, ra, dec, np.array(eph['V']), np.array(eph['delta'])]))
    pix = [f2p(1, r, d) for r, d in zip(ra[[0, len(ra)//2, -1]], dec[[0, len(ra)//2, -1]])]
    pix = [[(c, k, round(x), round(y)) for s, c, k, x, y in zip(p[3], p[4], p[5], p[6], p[7]) if s == sector] for p in pix]
    print(o, 'V', eph['V'][len(ra)//2], 'delta', eph['delta'][len(ra)//2], 'pix start/mid/end', pix)
    dx = abs(pix[0][0][2] - pix[2][0][2]); dy = abs(pix[0][0][3] - pix[2][0][3])
    size = [80, 120] if dx >= dy else [120, 80]       # [rows, cols]
    c = SkyCoord(ra[len(ra)//2] * u.deg, dec[len(ra)//2] * u.deg)
    m = Tesscut.download_cutouts(coordinates=c, size=size, sector=sector, path='data', timeout=1200)
    out[o] = str(m['Local Path'][0])
json.dump(out, open(f'refs/known_s{sector}.json', 'w'), indent=1); print(out)
