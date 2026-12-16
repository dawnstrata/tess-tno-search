"""Experiment C: known distant objects (SkyBoT, from TESS = C57) inside each searched field tile, and whether the
scan recovered them. Tests whether 'no known objects recovered' in plane fields means low sensitivity or few objects.
usage: python src/expC_known.py  -> results/expC/known_in_tiles.json"""
import os, sys, json, time
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from astroquery.imcce import Skybot
from astropy.time import Time
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.wcs import WCS
from astropy.io import fits
VMAX = 21.5
DISTANT = ('KBO', 'Centaur', 'Trojan', 'Hilda', 'Comet')   # slow movers the search could catch (Jupiter Trojans too)


def tiles(scan_dir):
    L = json.load(open(f'{scan_dir}/ledger.json'))
    rec = {}
    for c in L['candidates']:
        if c.get('known') and isinstance(c['known'], dict) and c['known'].get('name'):
            rec.setdefault(c['tile'], set()).add(c['known']['name'])
    for key, v in L['tiles'].items():
        if v['why'].startswith('field'):
            yield key, json.load(open(f'{scan_dir}/tiles/{key}.json')), rec.get(key, set())


out = []
for lab, d in (('main', 'scan'), ('expC', 'results/expC')):
    for key, res, recovered in tiles(d):
        w = WCS(fits.Header.fromstring(res['wcs_hdr']))
        ra, dec = w.pixel_to_world_values(60, 40)
        c = SkyCoord(float(ra) * u.deg, float(dec) * u.deg)
        jd = res['tref_btjd'] + 2457000
        objs = []
        for attempt in range(3):
            try:
                r = Skybot.cone_search(c, 26 * u.arcmin, Time(jd, format='jd'), location='C57')
                for x in r:
                    xp, yp = w.world_to_pixel_values(float(x['RA'].to(u.deg).value), float(x['DEC'].to(u.deg).value))
                    if float(x['V']) < VMAX and 0 <= xp < 120 and 0 <= yp < 80 and any(k in str(x['Type']) for k in DISTANT):
                        objs.append(dict(name=str(x['Name']), type=str(x['Type']), V=round(float(x['V']), 2),
                                         recovered=str(x['Name']) in recovered))
                break
            except Exception as e:
                if 'No solar system object' in str(e):
                    break
                time.sleep(10)
        b = c.galactic.b.deg; beta = c.barycentrictrueecliptic.lat.deg
        out.append(dict(set=lab, key=key, b=round(float(b), 1), beta=round(float(beta), 1), objects=objs))
        print(lab, key, round(float(b), 1), round(float(beta), 1), [(o['name'], o['type'], o['V'], o['recovered']) for o in objs], flush=True)
json.dump(out, open('results/expC/known_in_tiles.json', 'w'), indent=1)
