"""Validate the Lambert linker on exact Horizons (geocentric) positions + rates of known TNOs."""
import sys, numpy as np; sys.path.insert(0, 'src'); import link as L
from astroquery.jplhorizons import Horizons
SC = np.radians(21.0 / 3600)                               # TESS pixel
JD = {19: 2458828.12, 45: 2459534.0, 73: 2460299.0}       # ~mid-sector epochs (TDB)
class Fake: pass
def sector(o, s):
    e = Horizons(id=o, location='500', epochs=[JD[s]]).ephemerides()[0]
    S = Fake(); S.jd = JD[s]; S.robs, S.vobs = L.observer(S.jd)
    d = dict(ra=float(e['RA']), dec=float(e['DEC']), u=L.unit(float(e['RA']), float(e['DEC'])),
             J=np.eye(2) * SC, Jinv=np.eye(2) / SC,
             vx=float(e['RA_rate']) * 24 / 21.0, vy=float(e['DEC_rate']) * 24 / 21.0, delta=float(e['delta']))
    return d, S
for o, nm in [('84922', '2003 VS2'), ('19521', 'Chaos')]:
    det = {s: sector(o, s) for s in JD}
    for a, b in [(19, 45), (45, 73), (19, 73)]:
        (d1, S1), (d2, S2) = det[a], det[b]
        r = L.link_pair(d1, S1, d2, S2)
        print(f"{nm:9s} S{a}-S{b}: chi2={r['chi2']:.3f}  D1={r.get('D1',0):.2f} (true {d1['delta']:.2f})  D2={r.get('D2',0):.2f} (true {d2['delta']:.2f})"
              f"  a={r.get('a',0):.1f} e={r.get('e',0):.3f} i={r.get('i',0):.1f} q={r.get('q',0):.1f}  rate S{a}=({d1['vx']:.2f},{d1['vy']:.2f})")
for o, nm in [('84922', '2003 VS2'), ('19521', 'Chaos')]:
    det = {s: sector(o, s) for s in JD}
    r = L.link_triplet(*det[19], *det[45], *det[73])
    print(f"{nm:9s} S19-S45-S73 triplet: chi2={r['chi2']:.3f} a={r['a']:.2f} e={r['e']:.3f} i={r['i']:.2f} q={r['q']:.1f} dposB={np.round(r['dposB'],2)}")
