"""Download TESScut tiles centred on given CCD pixel positions (rows x cols = 80 x 120).
usage: python src/get_tiles.py <sector> <camera> <ccd> col,row [col,row ...]
Prints the local paths; writes refs/tiles_s<sector>.json (appends)."""
import sys, os, json
from tess_stars2px import tess_stars2px_reverse_function_entry as rev
from astroquery.mast import Tesscut
from astropy.coordinates import SkyCoord
import astropy.units as u

sector, cam, ccd = map(int, sys.argv[1:4])
out = json.load(open(f'refs/tiles_s{sector}.json')) if os.path.exists(f'refs/tiles_s{sector}.json') else {}
for cr in sys.argv[4:]:
    col, row = map(float, cr.split(','))
    ra, dec, _ = rev(sector, cam, ccd, col, row)
    m = Tesscut.download_cutouts(coordinates=SkyCoord(ra * u.deg, dec * u.deg), size=[80, 120], sector=sector,
                                 path='data', timeout=1200)
    p = str(m['Local Path'][0]); out[cr] = dict(path=p, ra=ra, dec=dec, cam=cam, ccd=ccd)
    print(cr, f'{ra:.4f} {dec:+.4f}', p, flush=True)
json.dump(out, open(f'refs/tiles_s{sector}.json', 'w'), indent=1)
