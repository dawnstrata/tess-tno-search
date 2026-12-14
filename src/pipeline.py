"""Pilot TNO shift-and-stack search on a TESScut cutout.

Design follows Han et al. 2026b (arXiv:2611.18452) Sec. 2, simplified:
  * 3-h bins of calibrated FFI cutouts (quality-flagged cadences dropped)
  * stationary-source removal by a "donut" temporal median (bins 1.5-3 d before/after)
  * spatial high-pass + column/row-median removal, bright/variable-pixel down-weighting
  * Gaussian matched filter (sigma = 0.8 px), inverse-variance weights per bin
  * shift-and-stack over a velocity grid (rates within +-30 deg of the reflex direction),
    S/N renormalised by the scatter of all trial paths
  * time-reversed control search (same grid, flipped directions) to count false alarms
  * 6-segment flux-consistency test on candidates
Differences from Han et al.: no Gaia/TGLC star model (donut only), integer-pixel shifts on
the matched-filtered images, linear (no curvature) tracks within a sector.
"""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage

BIN_HR = 3.0


class ReflexTrack:
    """NOT USED BY DEFAULT. Validation on Horizons tracks of 2003 VS2 and Chaos (S19, near opposition)
    shows straight lines fit the 25-d arcs to <0.5 px (residual = TESS 13.7-d orbital parallax), so
    LinearTrack is adequate there; this model may matter for fields far from opposition.
    Curved trial paths. A TNO's apparent motion over a sector is dominated by the reflex of the
    observer's orbit, which is curved (~3 px off a straight line at the ends of a 27-d sector).
    Path(t) = s * [R(t) - R(tref)] + w * (t - tref), where R(t) is the pixel track of a stationary
    source at 50 au (computed from Earth's ephemeris through the cutout WCS), s = 50 au / distance is
    set from the along-reflex component of the trial velocity, and w carries the remainder (the
    object's own, ~linear, motion). Ignoring own along-track motion when setting s mis-scales the
    curvature by ~15%, i.e. <~0.5 px."""

    def __init__(self, wcs, H, W, tref, tgrid, dist=50.0):
        from astropy.time import Time
        from astropy.coordinates import get_body_barycentric
        import astropy.units as u
        ra0, dec0 = wcs.pixel_to_world_values(W / 2, H / 2)
        n = np.array([np.cos(np.radians(dec0)) * np.cos(np.radians(ra0)),
                      np.cos(np.radians(dec0)) * np.sin(np.radians(ra0)), np.sin(np.radians(dec0))])
        tg = np.sort(np.concatenate([np.asarray(tgrid, float), [tref - 1, tref, tref + 1]]))
        tg = np.linspace(tg.min() - 1, tg.max() + 1, 400)
        e = get_body_barycentric('earth', Time(tg + 2457000.0, format='jd', scale='tdb')).xyz.to(u.au).value
        e_ref = get_body_barycentric('earth', Time(tref + 2457000.0, format='jd', scale='tdb')).xyz.to(u.au).value
        p = e_ref + dist * n
        d = p[:, None] - e
        ra = np.degrees(np.arctan2(d[1], d[0])) % 360
        dec = np.degrees(np.arcsin(d[2] / np.linalg.norm(d, axis=0)))
        x, y = wcs.world_to_pixel_values(ra, dec)
        x0, y0 = wcs.world_to_pixel_values(ra0, dec0)
        self.tg, self.rx, self.ry = tg, np.asarray(x) - x0, np.asarray(y) - y0
        self.tref = tref
        rdot = np.array([np.interp(tref + 0.5, tg, self.rx) - np.interp(tref - 0.5, tg, self.rx),
                         np.interp(tref + 0.5, tg, self.ry) - np.interp(tref - 0.5, tg, self.ry)])
        self.rdot = rdot                                   # px/day at 50 au
        self.rate50 = float(np.hypot(*rdot))
        self.u = rdot / self.rate50
        self.theta_deg = float(np.degrees(np.arctan2(rdot[1], rdot[0])))

    def R(self, t):
        return np.interp(t, self.tg, self.rx), np.interp(t, self.tg, self.ry)

    def offsets(self, vx, vy, t, s_scale=1.0):
        t = np.asarray(t, float)
        s = (vx * self.u[0] + vy * self.u[1]) / self.rate50 * s_scale
        wx, wy = vx - s * self.rdot[0], vy - s * self.rdot[1]
        rx, ry = self.R(t); rx0, ry0 = self.R(self.tref)
        return s * (rx - rx0) + wx * (t - self.tref), s * (ry - ry0) + wy * (t - self.tref)


class LinearTrack:
    def __init__(self, tref):
        self.tref = tref

    def offsets(self, vx, vy, t, s_scale=1.0):
        dt = np.asarray(t, float) - self.tref
        return vx * dt, vy * dt


def binned_path(path):
    """Space-saving copy of a cutout: its 3-h bins + headers (~7 MB vs 0.2-2 GB raw). See src/shrink.py."""
    import os
    return os.path.join('data', 'binned', os.path.splitext(os.path.basename(path))[0] + '.npz')


def resolve(path):
    """Use the binned copy when the raw cutout has been removed."""
    import os
    if path.endswith('.fits') and not os.path.exists(path) and os.path.exists(binned_path(path)):
        return binned_path(path)
    return path


def cutout_wcs(path):
    path = resolve(path)
    if path.endswith('.npz'):
        return WCS(fits.Header.fromstring(str(np.load(path)['hdr2'])))
    return WCS(fits.getheader(path, 2))


def load_cutout(path):
    """Raw TESScut FITS (quality-filtered frames) or its binned .npz (already 3-h bins; bin_frames passes them through)."""
    path = resolve(path)
    if path.endswith('.npz'):
        z = np.load(path)
        return z['t'], z['flux'], WCS(fits.Header.fromstring(str(z['hdr2']))), fits.Header.fromstring(str(z['hdr0']))
    with fits.open(path) as f:
        d = f[1].data
        t = d['TIME'].astype(float)
        flux = d['FLUX'].astype(np.float32)
        q = d['QUALITY']
        wcs = WCS(f[2].header)
        hdr = f[0].header
    good = (q == 0) & np.isfinite(t) & np.isfinite(flux).all(axis=(1, 2))
    return t[good], flux[good], wcs, hdr


def bin_frames(t, flux, bin_hr=BIN_HR):
    if len(t) > 1 and np.median(np.diff(t)) > 0.9 * bin_hr / 24:          # already binned (shrunk cutout)
        return np.asarray(t), np.asarray(flux, dtype=np.float32), np.ones(len(t), int)
    edges = np.arange(t.min(), t.max() + bin_hr / 24, bin_hr / 24)
    idx = np.digitize(t, edges) - 1
    tb, fb, nb = [], [], []
    for k in np.unique(idx):
        m = idx == k
        if m.sum() < 0.5 * bin_hr * 2:      # need >= half the 30-min frames in the bin
            continue
        tb.append(t[m].mean()); fb.append(flux[m].mean(0)); nb.append(m.sum())
    return np.array(tb), np.array(fb, dtype=np.float32), np.array(nb)


def donut_subtract(tb, fb, inner=1.5, outer=3.0):
    res = np.full_like(fb, np.nan)
    for k in range(len(tb)):
        dt = np.abs(tb - tb[k])
        m = (dt >= inner) & (dt <= outer)
        if m.sum() < 4:
            continue
        res[k] = fb[k] - np.median(fb[m], axis=0)
    keep = np.isfinite(res).all(axis=(1, 2))
    return tb[keep], res[keep]


def clean(res, hp_size=9):
    out = np.empty_like(res)
    for k in range(len(res)):
        im = res[k] - ndimage.median_filter(res[k], size=hp_size)
        im -= np.median(im, axis=0, keepdims=True)     # column median
        im -= np.median(im, axis=1, keepdims=True)     # row median
        out[k] = im
    return out


def weights(res, scattered_light_cut=3.0, pix_clip=3.0):
    """Per-bin inverse variance (robust) and per-pixel noise map; drop scattered-light bins."""
    mad = lambda a, ax=None: 1.4826 * np.median(np.abs(a - np.median(a, axis=ax, keepdims=True)), axis=ax)
    sig_t = np.array([mad(r) for r in res])
    ok = sig_t < np.median(sig_t) * scattered_light_cut
    pix = mad(res[ok], ax=0)                          # per-pixel temporal noise
    pix = np.maximum(pix, np.median(pix))
    pix[pix > pix_clip * np.median(pix)] = np.inf     # residual-star / variable pixels -> zero weight
    return ok, sig_t, pix


def matched_filter(res, sigma=0.8):
    return np.array([ndimage.gaussian_filter(r, sigma) for r in res], dtype=np.float32)


def velocity_grid(theta0_deg, rmin=1.0, rmax=6.0, dtheta=30.0, step=0.04):
    v = np.arange(-rmax, rmax + step / 2, step)
    vx, vy = np.meshgrid(v, v)
    r = np.hypot(vx, vy)
    ang = np.degrees(np.arctan2(vy, vx))
    dang = (ang - theta0_deg + 180) % 360 - 180
    m = (r >= rmin) & (r <= rmax) & (np.abs(dang) <= dtheta)
    return np.column_stack([vx[m], vy[m]])


def stack_search(t, img, w_t, w_pix, vels, tref, pad=None, topk=1, model=None):
    """Return per-velocity best S/N, its (x0,y0) at tref, and the full S/N cube's robust scatter.
    img: matched-filtered residuals (T,H,W); weights w_t (T,), w_pix (H,W) as noise sigma."""
    T, H, W = img.shape
    model = model or LinearTrack(tref)
    dt = t - tref
    maxshift = int(np.ceil(np.abs(vels).max() * np.abs(dt).max() * 1.3)) + 4
    pad = maxshift if pad is None else pad
    # numerator: sum_t f/sigma^2 ; denominator sqrt(sum_t 1/sigma^2)
    ivar = (1.0 / (w_t[:, None, None] ** 2 * w_pix[None] ** 2)).astype(np.float32)
    ivar[~np.isfinite(ivar)] = 0
    num = np.zeros((T, H + 2 * pad, W + 2 * pad), np.float32)
    den = np.zeros_like(num)
    num[:, pad:pad + H, pad:pad + W] = img * ivar
    den[:, pad:pad + H, pad:pad + W] = ivar
    yy, xx = np.mgrid[0:H, 0:W]
    tt = np.arange(T)[:, None, None]
    # topk > 1 keeps the k highest *local maxima* (5x5 non-max suppression) of each velocity's S/N map,
    # so a brighter artefact elsewhere in the cutout cannot hide a real object at the same velocity.
    best = np.zeros((len(vels), topk), np.float32)
    bxy = np.full((len(vels), topk, 2), -1, np.int32)
    allsn = []
    cache = {}
    for j, (vx, vy) in enumerate(vels):
        ox, oy = model.offsets(vx, vy, t)
        dx = np.clip(np.rint(ox).astype(int), -pad, pad)
        dy = np.clip(np.rint(oy).astype(int), -pad, pad)
        key = (dx.tobytes(), dy.tobytes())
        if key in cache:
            sn = cache[key]
        else:
            Y = yy[None] + dy[:, None, None] + pad
            X = xx[None] + dx[:, None, None] + pad
            n = num[tt, Y, X].sum(0)
            d = den[tt, Y, X].sum(0)
            sn = np.where(d > 0, n / np.sqrt(np.maximum(d, 1e-30)), 0)
            # require coverage: at least 60% of the bins on-chip
            cov = (den[tt, Y, X] > 0).mean(0)
            sn[cov < 0.6] = 0
            cache[key] = sn
        if topk == 1:
            k = np.argmax(sn); best[j, 0] = sn.flat[k]; bxy[j, 0] = (k % W, k // W)
        else:
            pk = np.flatnonzero((sn == ndimage.maximum_filter(sn, size=5)) & (sn > 0))
            pk = pk[np.argsort(-sn.flat[pk])][:topk]
            best[j, :len(pk)] = sn.flat[pk]; bxy[j, :len(pk), 0] = pk % W; bxy[j, :len(pk), 1] = pk // W
        if j % 25 == 0:
            allsn.append(sn[sn != 0][::7])
    scat = np.concatenate(allsn)
    norm = 1.4826 * np.median(np.abs(scat - np.median(scat)))
    if topk == 1:
        return best[:, 0] / norm, bxy[:, 0], norm
    return best / norm, bxy, norm


def segment_fluxes(t, img, w_t, w_pix, x0, y0, vx, vy, tref, nseg=6, model=None):
    """Matched-filter flux & error in nseg time segments along a path (for consistency test)."""
    T, H, W = img.shape
    model = model or LinearTrack(tref)
    ox, oy = model.offsets(vx, vy, t)
    edges = np.linspace(t.min(), t.max() + 1e-6, nseg + 1)
    f, e = [], []
    for s in range(nseg):
        m = (t >= edges[s]) & (t < edges[s + 1])
        num = den = 0.0
        for k in np.where(m)[0]:
            x = int(round(x0 + ox[k])); y = int(round(y0 + oy[k]))
            if 0 <= x < W and 0 <= y < H and np.isfinite(w_pix[y, x]):
                iv = 1 / (w_t[k] ** 2 * w_pix[y, x] ** 2)
                num += img[k, y, x] * iv; den += iv
        f.append(num / den if den > 0 else np.nan); e.append(1 / np.sqrt(den) if den > 0 else np.nan)
    return np.array(f), np.array(e)


def consistency_ok(f, e, chi2_max=2.5, extra=0.3, keep_frac=0.6):
    ok = np.isfinite(f)
    f, e = f[ok], e[ok]
    if len(f) < 4:
        return False, np.nan, np.nan
    w = 1 / e ** 2
    mu = (f * w).sum() / w.sum()
    chi2 = (((f - mu) ** 2) / (e ** 2 + (extra * mu) ** 2)).sum() / (len(f) - 1)
    sn_all = mu * np.sqrt(w.sum())
    j = np.argmax(f / e)
    m = np.ones(len(f), bool); m[j] = False
    mu2 = (f[m] * w[m]).sum() / w[m].sum()
    sn_drop = mu2 * np.sqrt(w[m].sum())
    frac = sn_drop / sn_all if sn_all > 0 else 0
    return (chi2 < chi2_max) and (frac > keep_frac) and (mu > 0), chi2, frac


def inject(t, flux, x0, y0, vx, vy, tref, flux_es, prf_sigma=0.5, model=None, s_scale=1.0):
    """Add a moving Gaussian-PRF point source (total flux_es e-/s) to raw frames (copy).
    s_scale != 1 perturbs the curvature relative to the search model (own-motion realism).
    prf_sigma=0.5 px calibrated so an injected V=19.64 source matches the matched-filter amplitude of
    the real (84922) 2003 VS2 in S19 1-4 (real/injected = 0.93-1.14)."""
    out = flux.copy()
    T, H, W = flux.shape
    yy, xx = np.mgrid[0:H, 0:W]
    model = model or LinearTrack(tref)
    ox, oy = model.offsets(vx, vy, t, s_scale=s_scale)
    for k in range(T):
        x = x0 + ox[k]; y = y0 + oy[k]
        out[k] += flux_es * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * prf_sigma ** 2)) / (2 * np.pi * prf_sigma ** 2)
    return out


def pca_star_detrend(res, ref, k=12, nfit=400):
    """Remove common-mode systematics (jitter, scattered light) by regressing every pixel on the
    top-k temporal modes of the brightest *static* pixels (chosen from the median image, so a moving
    object cannot enter the basis)."""
    T, H, W = res.shape
    R = res.reshape(T, -1).astype(np.float64)
    idx = np.argsort(ref.ravel())[-nfit:]
    U, S, Vt = np.linalg.svd(R[:, idx] - R[:, idx].mean(0), full_matrices=False)
    B = np.column_stack([np.ones(T), U[:, :k]])
    coef, *_ = np.linalg.lstsq(B, R, rcond=None)
    return (R - B @ coef).reshape(T, H, W).astype(np.float32)


def star_model_for(path, wcs, H, W, tref, gmax=20.0):
    """Gaia-forward-model design matrix for a cutout (Gaia list cached in refs/gaia/; path=None: no cache)."""
    import os, starmodel as S
    from astropy.time import Time
    cache = None
    if path:
        os.makedirs('refs/gaia', exist_ok=True)
        cache = 'refs/gaia/' + os.path.splitext(os.path.basename(path))[0] + f'_G{gmax:.0f}.json'
    g = S.query_gaia(wcs, H, W, cache, gmax=gmax)
    yr = Time(tref + 2457000.0, format='jd').jyear
    x, y, tm = S.star_positions(g, wcs, yr)
    A, prior, over = S.design_matrix(x, y, tm, H, W)
    return A, prior, bright_star_mask(x, y, tm, H, W)


def bright_star_mask(x, y, tmag, H, W, tlim=8.0):
    """Pixels to zero-weight around saturated / near-saturated stars, whose Gaia-model residuals are
    large and time-variable (in S19 1-4 a T=4.9 star produced S/N 20-34 streaks that buried Chaos).
    Disc radius 3 + 2.5*(tlim - T) px, plus the full bleed column (+-1) for T < 7."""
    m = np.zeros((H, W), bool)
    yy, xx = np.mgrid[0:H, 0:W]
    for xi, yi, t in zip(x, y, tmag):
        if not (np.isfinite(t) and t < tlim):
            continue
        r = 3 + 2.5 * (tlim - t)
        m |= (xx - xi) ** 2 + (yy - yi) ** 2 < r * r
        if t < 7.0:
            m |= np.abs(xx - xi) <= 1.5
    return m


def preprocess(t, flux, k_pca=12, hp_size=15, pix_clip=30.0, star_model=None, donut=True):
    """Tuned on forced photometry of (84922) 2003 VS2 and (19521) Chaos in S19 1-4 (galactic plane):
    donut only -> S/N 15 / 4; + star-basis PCA(12) + hp15 -> S/N 19 / 9.
    star_model=(A, prior): subtract a per-bin Gaia ePSF model first (TGLC-style, see starmodel.py)."""
    tb, fb, nb = bin_frames(t, flux)
    ref = np.median(fb, 0)
    if star_model is not None:
        import starmodel as S
        fb, _ = S.fit_and_subtract(fb, *star_model[:2])
    if donut:
        tb, res = donut_subtract(tb, fb)
    else:
        res = fb - np.median(fb, 0)
    if k_pca:
        res = pca_star_detrend(res, ref, k=k_pca)
    res = clean(res, hp_size=hp_size)
    if star_model is not None and len(star_model) > 2:
        res[:, star_model[2]] = 0.0                    # saturated-star mask (zero weight, no leakage)
    ok, sig_t, pix = weights(res, pix_clip=pix_clip)
    if star_model is not None and len(star_model) > 2:
        pix[star_model[2]] = np.inf
    tb, res = tb[ok], res[ok]
    img = matched_filter(res)
    mad = lambda a: 1.4826 * np.median(np.abs(a - np.median(a)))
    sig = np.array([mad(im) for im in img], dtype=np.float32)
    return tb, img, sig, pix / np.median(pix[np.isfinite(pix)])


def variant_kwargs(argv, path, wcs, H, W, tref):
    """Preprocessing variant from CLI flags. Default (since 2026-12-09 TGLC upgrade): Gaia star model,
    no donut, star-basis PCA(12) -- V50 21.33 vs 20.68 for '--baseline' (donut + PCA12) in injection-
    recovery on the S19 1-4 TESS TNO-2 field. star_model_for also returns a saturated-star mask (T<8),
    needed: without it a T=4.9 star buried Chaos."""
    if '--baseline' in argv:
        return dict(), 'baseline: donut + pca12 + hp15'
    if '--gaia-donut' in argv:
        return dict(star_model=star_model_for(path, wcs, H, W, tref), donut=True), 'gaia + donut + pca12 + hp15'
    return dict(star_model=star_model_for(path, wcs, H, W, tref), donut=False), 'gaia + pca12 + hp15 (no donut)'
