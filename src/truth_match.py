"""Where a known object should be in a search run: Horizons (TESS-centred) position at tref + pixel rate."""
import sys, json, numpy as np
from astroquery.jplhorizons import Horizons
from astropy.io import fits; from astropy.wcs import WCS
def truth(fn, obj):
    d = json.load(open(fn)); import pipeline as P; w = P.cutout_wcs(d['file']); jd = d['tref_btjd'] + 2457000
    e = Horizons(id=obj, location='500', epochs=[jd - 1, jd, jd + 1]).ephemerides()
    x, y = w.world_to_pixel_values(np.array(e['RA']), np.array(e['DEC']))
    return float(x[1]), float(y[1]), (x[2] - x[0]) / 2, (y[2] - y[0]) / 2, float(e['V'][1])
def match(fn, obj, which='search'):
    x, y, vx, vy, V = truth(fn, obj); d = json.load(open(fn))
    m = [s for s in d[which] if abs(s['x0'] - x) < 3 and abs(s['y0'] - y) < 3 and np.hypot(s['vx'] - vx, s['vy'] - vy) < 0.5]
    b = max(m, key=lambda s: s['sn']) if m else None
    sp = sorted([s for s in d['search'] if s['seg_ok']], key=lambda s: -s['sn'])
    cp = sorted([s for s in d['control'] if s['seg_ok']], key=lambda s: -s['sn'])
    rank = (1 + sum(s['sn'] > b['sn'] for s in sp)) if b else None
    return dict(truth=(round(x, 1), round(y, 1), round(vx, 2), round(vy, 2)), V=V,
                found=b and dict(sn=round(b['sn'], 1), seg_ok=b['seg_ok'], x0=b['x0'], y0=b['y0'], vx=b['vx'], vy=b['vy']), rank=rank,
                top=[round(s['sn'], 1) for s in sp[:5]], ctl=[round(s['sn'], 1) for s in cp[:3]])
if __name__ == '__main__':
    for fn, o in zip(sys.argv[1::2], sys.argv[2::2]):
        print(fn, o, match(fn, o))
