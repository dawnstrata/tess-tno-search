"""Forced S/N on known-object ephemeris tracks under preprocessing variants; S/N normalised by
the same statistic on 300 random displaced copies of the track (empirical noise)."""
import sys, json, numpy as np
sys.path.insert(0, 'src'); import pipeline as P

def track_pix(wcs, eph, tb):
    jd = tb + 2457000.0
    ra = np.interp(jd, eph[:, 0], eph[:, 1]); dec = np.interp(jd, eph[:, 0], eph[:, 2])
    x, y = wcs.world_to_pixel_values(ra, dec)
    return np.asarray(x), np.asarray(y)

def forced(img, sig, pix, xs, ys, rng, ntrial=300, offsets=None):
    T, H, W = img.shape
    def sn(dx, dy):
        num = den = 0.0
        for k in range(T):
            x = int(round(xs[k] + dx)); y = int(round(ys[k] + dy))
            if 0 <= x < W and 0 <= y < H:
                iv = 1 / (sig[k] ** 2 * pix[y, x] ** 2)
                if np.isfinite(iv):
                    num += img[k, y, x] * iv; den += iv
        return num / np.sqrt(den) if den > 0 else np.nan
    s0 = sn(0, 0)
    offs = offsets if offsets is not None else rng.uniform(-60, 60, (ntrial, 2))
    rand = np.array([sn(*o) for o in offs if np.hypot(*o) > 4]); rand = rand[np.isfinite(rand)]
    mad = 1.4826 * np.median(np.abs(rand - np.median(rand)))
    return s0 / mad, s0, mad

def pca_detrend(res, k=8, nfit=400):
    T, H, W = res.shape
    R = res.reshape(T, -1).astype(np.float64)
    var = R.var(0); idx = np.argsort(var)[-nfit:]               # most systematics-dominated pixels
    U, S, Vt = np.linalg.svd(R[:, idx] - R[:, idx].mean(0), full_matrices=False)
    B = np.column_stack([np.ones(T), U[:, :k]])
    coef, *_ = np.linalg.lstsq(B, R, rcond=None)
    return (R - B @ coef).reshape(T, H, W).astype(np.float32)

def run(variant, t, flux):
    tb, fb, nb = P.bin_frames(t, flux)
    tb, res = P.donut_subtract(tb, fb)
    if 'pca' in variant: res = pca_detrend(res, k=variant['pca'])
    res = P.clean(res, hp_size=variant.get('hp', 9))
    ok, sig_t, pix = P.weights(res, pix_clip=variant.get('clip', 3.0))
    tb, res, sig_t = tb[ok], res[ok], sig_t[ok]
    img = P.matched_filter(res)
    mad = lambda a: 1.4826 * np.median(np.abs(a - np.median(a)))
    pix = pix / np.median(pix[np.isfinite(pix)])
    return tb, img, np.array([mad(im) for im in img]), pix

if __name__ == '__main__':
    files = json.load(open('refs/known_s19.json'))
    variants = {'baseline(clip3)': {}, 'soft(clip30)': {'clip': 30}, 'soft+pca8': {'clip': 30, 'pca': 8},
                'soft+pca20': {'clip': 30, 'pca': 20}, 'soft+pca8+hp15': {'clip': 30, 'pca': 8, 'hp': 15}}
    rng = np.random.default_rng(1)
    for o, f in files.items():
        t, flux, wcs, hdr = P.load_cutout(f)
        eph = np.load(f'refs/eph_{o}_s19.npy')
        for name, v in variants.items():
            tb, img, sig, pix = run(v, t, flux)
            xs, ys = track_pix(wcs, eph, tb)
            snn, s0, mad = forced(img, sig, pix, xs, ys, rng)
            print(f'{o:6s} V={np.median(eph[:,3]):.1f} {name:18s} forced S/N = {snn:5.1f}  (masked frac {np.mean(~np.isfinite(pix)):.2f})')
