"""Blind search of one TESScut cutout + time-reversed control + candidate vetting.
usage: python src/run_search.py <cutout.fits> <outprefix> [--inject flux_es x0 y0 vx vy] [--baseline]
"""
import sys, time, json, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import pipeline as P
from astropy.time import Time
from astropy.coordinates import get_body_barycentric
import astropy.units as u


def reflex_direction(wcs, H, W, tmid_btjd, dist=50.0):
    """Pixel-frame direction (deg) of parallactic (reflex) motion for a distant stationary source."""
    ra0, dec0 = wcs.pixel_to_world_values(W / 2, H / 2)
    jd = tmid_btjd + 2457000.0
    t = Time([jd - 1, jd + 1], format='jd', scale='tdb')
    e = get_body_barycentric('earth', t).xyz.to(u.au).value
    em = e.mean(1)
    n = np.array([np.cos(np.radians(dec0)) * np.cos(np.radians(ra0)),
                  np.cos(np.radians(dec0)) * np.sin(np.radians(ra0)), np.sin(np.radians(dec0))])
    p = em + dist * n
    pix = []
    for k in range(2):
        d = p - e[:, k]
        ra = np.degrees(np.arctan2(d[1], d[0])) % 360; dec = np.degrees(np.arcsin(d[2] / np.linalg.norm(d)))
        pix.append(wcs.world_to_pixel_values(ra, dec))
    dx, dy = np.subtract(pix[1], pix[0])
    return np.degrees(np.arctan2(dy, dx)), np.hypot(dx, dy) / 2  # deg, px/day at `dist`


def detections(sn, bxy, vels, thresh):
    """Collapse per-velocity maxima into distinct detections (cluster by start pixel + velocity)."""
    order = np.argsort(-sn)
    out = []
    for j in order:
        if sn[j] < thresh:
            break
        x, y = bxy[j]; vx, vy = vels[j]
        if any(abs(x - o['x0']) <= 3 and abs(y - o['y0']) <= 3 and np.hypot(vx - o['vx'], vy - o['vy']) < 0.4 for o in out):
            continue
        out.append(dict(x0=int(x), y0=int(y), vx=float(vx), vy=float(vy), sn=float(sn[j])))
    return out


def main():
    path, outp = sys.argv[1], sys.argv[2]
    t, flux, wcs, hdr = P.load_cutout(path)
    T0, H, W = flux.shape
    tref = 0.5 * (t.min() + t.max())
    inj = None
    if '--inject' in sys.argv:
        k = sys.argv.index('--inject')
        fl, x0, y0, vx, vy = map(float, sys.argv[k + 1:k + 6])
        flux = P.inject(t, flux, x0, y0, vx, vy, tref, fl)
        inj = dict(flux=fl, x0=x0, y0=y0, vx=vx, vy=vy)
    theta0, rate50 = reflex_direction(wcs, H, W, tref)
    t1 = time.time()
    kw, variant = P.variant_kwargs(sys.argv, path, wcs, H, W, tref)
    tb, img, sig_t, pix = P.preprocess(t, flux, **kw)
    vels = P.velocity_grid(theta0)
    ctrl = -vels                                     # time-reverse control: same grid, flipped
    K = 6
    sn, bxy, norm = P.stack_search(tb, img, sig_t, pix, vels, tref, topk=K)
    snc, bxyc, normc = P.stack_search(tb, img, sig_t, pix, ctrl, tref, topk=K)
    # flatten (velocity, peak) pairs
    sn, bxy, vels_f = sn.ravel(), bxy.reshape(-1, 2), np.repeat(vels, K, 0)
    snc, bxyc, ctrl_f = snc.ravel(), bxyc.reshape(-1, 2), np.repeat(ctrl, K, 0)
    thr = 5.5
    det = detections(sn, bxy, vels_f, thr)
    detc = detections(snc, bxyc, ctrl_f, thr)
    for d in det + detc:
        f, e = P.segment_fluxes(tb, img, sig_t, pix, d['x0'], d['y0'], d['vx'], d['vy'], tref)
        ok, chi2, frac = P.consistency_ok(f, e)
        d.update(seg_ok=bool(ok), chi2=float(chi2), keep_frac=float(frac))
        ra, dec = wcs.pixel_to_world_values(d['x0'], d['y0'])
        d.update(ra=float(ra), dec=float(dec))
    summ = dict(file=path, sector=int(hdr['SECTOR']), cam=int(hdr['CAMERA']), ccd=int(hdr['CCD']),
                nframes=int(T0), nbins=int(len(tb)), tref_btjd=float(tref), reflex_deg=float(theta0),
                reflex_rate_50au=float(rate50), nvel=int(len(vels)), norm=float(norm), normc=float(normc),
                runtime_s=round(time.time() - t1, 1), injection=inj, variant=variant,
                n_search=len(det), n_control=len(detc),
                n_search_pass=sum(d['seg_ok'] for d in det), n_control_pass=sum(d['seg_ok'] for d in detc),
                search=det, control=detc)
    json.dump(summ, open(outp + '.json', 'w'), indent=1)
    np.savez_compressed(outp + '_maps.npz', sn=sn, bxy=bxy, vels=vels_f, snc=snc, bxyc=bxyc, topk=K)
    print(json.dumps({k: v for k, v in summ.items() if k not in ('search', 'control')}, indent=1))
    print('top search:'); [print(' ', d) for d in det[:8]]
    print('top control:'); [print(' ', d) for d in detc[:5]]


if __name__ == '__main__':
    main()
