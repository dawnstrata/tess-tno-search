"""Forced S/N on known tracks: baseline vs Gaia star-model variants (same noise normalisation as bench_known)."""
import sys, json, numpy as np
sys.path.insert(0, 'src'); import pipeline as P, bench_known as B
files = json.load(open('refs/known_s19.json')); rng = np.random.default_rng(1)
OFFS = np.random.default_rng(7).uniform(-60, 60, (1000, 2))   # identical comparison tracks for every variant
variants = {'baseline (donut+pca12+hp15)': dict(),
            'gaia + donut + pca12 + hp15': dict(sm=True),
            'gaia + donut + hp15 (no pca)': dict(sm=True, k_pca=0),
            'gaia + donut + pca12 + hp9': dict(sm=True, hp_size=9),
            'gaia + pca12 + hp15 (no donut)': dict(sm=True, donut=False)}
for o, f in files.items():
    t, flux, wcs, hdr = P.load_cutout(f); H, W = flux.shape[1:]; tref = 0.5 * (t.min() + t.max())
    sm = P.star_model_for(f, wcs, H, W, tref); eph = np.load(f'refs/eph_{o}_s19.npy')
    for name, v in variants.items():
        v = dict(v); use = v.pop('sm', False)
        tb, img, sig, pix = P.preprocess(t, flux, star_model=sm if use else None, **v)
        xs, ys = B.track_pix(wcs, eph, tb)
        print(f'{o:6s} V={np.median(eph[:,3]):.1f} {name:32s} forced S/N {B.forced(img, sig, pix, xs, ys, rng, offsets=OFFS)[0]:5.1f}', flush=True)
