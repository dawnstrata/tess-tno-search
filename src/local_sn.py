"""Local S/N (Han et al. 2026b, Sec. 2.3): renormalise each detection's S/N by the robust scatter of the trial
paths within 50 px of it, instead of the whole tile. Adds 'sn_local' (and 'loc_norm') to every search and
control detection of a run_search result, in place.

usage: python src/local_sn.py results/<run>.json [...]
The S/N maps are rebuilt for every 25th trial velocity (the same sample the tile-wide norm uses), with the
same preprocessing variant as the run.
"""
import sys, json, numpy as np
sys.path.insert(0, 'src'); import pipeline as P
from run_search import reflex_direction

R = 50.0


def sn_maps(t, img, w_t, w_pix, vels, tref):
    T, H, W = img.shape
    ivar = (1.0 / (w_t[:, None, None] ** 2 * w_pix[None] ** 2)).astype(np.float32); ivar[~np.isfinite(ivar)] = 0
    pad = int(np.ceil(np.abs(vels).max() * np.abs(t - tref).max() * 1.3)) + 4
    num = np.zeros((T, H + 2 * pad, W + 2 * pad), np.float32); den = np.zeros_like(num)
    num[:, pad:pad + H, pad:pad + W] = img * ivar; den[:, pad:pad + H, pad:pad + W] = ivar
    yy, xx = np.mgrid[0:H, 0:W]; tt = np.arange(T)[:, None, None]
    model = P.LinearTrack(tref); out = []
    for vx, vy in vels:
        ox, oy = model.offsets(vx, vy, t)
        dx = np.clip(np.rint(ox).astype(int), -pad, pad); dy = np.clip(np.rint(oy).astype(int), -pad, pad)
        Y = yy[None] + dy[:, None, None] + pad; X = xx[None] + dx[:, None, None] + pad
        d = den[tt, Y, X]; n = num[tt, Y, X].sum(0); ds = d.sum(0)
        sn = np.where(ds > 0, n / np.sqrt(np.maximum(ds, 1e-30)), np.nan)
        sn[(d > 0).mean(0) < 0.6] = np.nan
        out.append(sn)
    return np.array(out, np.float32)


def local_norm(maps, x0, y0):
    H, W = maps.shape[1:]
    yy, xx = np.mgrid[0:H, 0:W]
    m = (xx - x0) ** 2 + (yy - y0) ** 2 <= R * R
    v = maps[:, m].ravel(); v = v[np.isfinite(v) & (v != 0)]
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def main(fn):
    d = json.load(open(fn))
    t, flux, wcs, hdr = P.load_cutout(d['file'])
    T0, H, W = flux.shape; tref = 0.5 * (t.min() + t.max())
    argv = ['--baseline'] if d['variant'].startswith('baseline') else (['--gaia-donut'] if 'donut +' in d['variant'] and 'gaia' in d['variant'] else [])
    kw, variant = P.variant_kwargs(argv, d['file'], wcs, H, W, tref)
    assert variant == d['variant'], (variant, d['variant'])
    tb, img, sig_t, pix = P.preprocess(t, flux, **kw)
    theta0, _ = reflex_direction(wcs, H, W, tref)
    vels = P.velocity_grid(theta0)
    for which, vv, gnorm in (('search', vels, d['norm']), ('control', -vels, d['normc'])):
        maps = sn_maps(tb, img, sig_t, pix, vv[::25], tref)
        g = 1.4826 * np.nanmedian(np.abs(maps - np.nanmedian(maps)))
        for s in d[which]:
            ln = local_norm(maps, s['x0'], s['y0'])
            s['loc_norm'] = float(ln / gnorm); s['sn_local'] = float(s['sn'] * gnorm / ln)
        r = np.array([s['loc_norm'] for s in d[which]])
        print(f"{fn} {which}: tile norm {gnorm:.3f} (rebuilt {g:.3f}); local/tile median {np.median(r):.3f}, "
              f"range {r.min():.2f}-{r.max():.2f}")
    json.dump(d, open(fn, 'w'), indent=1)


if __name__ == '__main__':
    for fn in sys.argv[1:]:
        main(fn)
