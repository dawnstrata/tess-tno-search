"""Re-vet ALL detections of a finished blind run from its saved S/N maps (no re-stacking)."""
import sys, json, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import pipeline as P
from run_search import detections
path, prefix = sys.argv[1], sys.argv[2]
d = json.load(open(prefix + '.json')); m = np.load(prefix + '_maps.npz')
t, flux, wcs, hdr = P.load_cutout(path); tref = 0.5 * (t.min() + t.max())
H, W = flux.shape[1:]
kw, variant = P.variant_kwargs(sys.argv, path, wcs, H, W, tref)
tb, img, sig, pix = P.preprocess(t, flux, **kw)
out = {}
for lab, sn, bxy, vels in [('search', m['sn'], m['bxy'], m['vels']), ('control', m['snc'], m['bxyc'], -m['vels'])]:
    det = detections(sn, bxy, vels, 5.5)
    for x in det:
        f, e = P.segment_fluxes(tb, img, sig, pix, x['x0'], x['y0'], x['vx'], x['vy'], tref)
        ok, chi2, frac = P.consistency_ok(f, e)
        x.update(seg_ok=bool(ok), chi2=float(chi2), keep_frac=float(frac))
    out[lab] = det
d['search'], d['control'] = out['search'], out['control']
d['n_search_pass'] = sum(x['seg_ok'] for x in out['search']); d['n_control_pass'] = sum(x['seg_ok'] for x in out['control'])
json.dump(d, open(prefix + '.json', 'w'), indent=1)
for lab in out:
    p = sorted([x for x in out[lab] if x['seg_ok']], key=lambda x: -x['sn'])
    print(lab, 'passing:', [(round(x['sn'], 1), x['x0'], x['y0'], round(x['vx'], 2), round(x['vy'], 2)) for x in p])
