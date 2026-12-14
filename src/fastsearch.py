"""Fast shift-and-stack for the daily scan: same preprocessing and statistics as run_search.py, ~10x cheaper.

Two rate regimes, both with a time-reversed control:
  * fast (1-6 px/d, ~22-150 au near opposition; MIT's range): coarse-to-fine. Coarse grid (step 0.12 px/d,
    ~9x fewer trials than the 0.04 grid), local maxima above COARSE_THR seed a fine 0.04 px/d refinement in
    +-0.12 px/d around each seed. S/N normalised exactly as in pipeline.stack_search (robust scatter of the
    trial maps).
  * slow (0.15-1 px/d, >~150 au; not searched by Han et al.): full 0.04 grid, but the 3-h numerator/denominator
    cubes are first summed in 12-h groups (exact for shift-and-stack when the trial path moves < ~0.5 px per group),
    so each trial costs 4x less.
Stacking uses array slices (one per time bin) instead of fancy indexing, ~10x faster per trial.
"""
import time, numpy as np
from scipy import ndimage
import pipeline as P

COARSE_STEP, FINE_STEP, COARSE_THR = 0.12, 0.04, 4.5
SLOW = (0.15, 1.0)
FAST = (1.0, 6.0)


class Cube:
    """Padded inverse-variance-weighted numerator/denominator cubes, optionally grouped in time."""

    def __init__(self, t, img, w_t, w_pix, tref, vmax, group=1):
        T, H, W = img.shape
        ivar = (1.0 / (w_t[:, None, None] ** 2 * w_pix[None] ** 2)).astype(np.float32)
        ivar[~np.isfinite(ivar)] = 0
        num, den = img * ivar, ivar
        if group > 1:
            g = np.arange(T) // group
            G = g.max() + 1
            tn = np.array([t[g == k].mean() for k in range(G)])
            num = np.array([num[g == k].sum(0) for k in range(G)]); den = np.array([den[g == k].sum(0) for k in range(G)])
            t = tn
        self.t, self.tref, self.H, self.W, self.T = t, tref, H, W, len(t)
        self.pad = pad = int(np.ceil(vmax * np.abs(t - tref).max())) + 2
        self.num = np.zeros((self.T, H + 2 * pad, W + 2 * pad), np.float32); self.num[:, pad:pad + H, pad:pad + W] = num
        self.den = np.zeros_like(self.num); self.den[:, pad:pad + H, pad:pad + W] = den
        self.cov = (self.den > 0).astype(np.float32)

    def sn(self, vx, vy):
        dt = self.t - self.tref
        dx = np.rint(vx * dt).astype(int); dy = np.rint(vy * dt).astype(int)
        p, H, W = self.pad, self.H, self.W
        n = np.zeros((H, W), np.float32); d = np.zeros_like(n); c = np.zeros_like(n)
        for k in range(self.T):
            sy, sx = slice(p + dy[k], p + dy[k] + H), slice(p + dx[k], p + dx[k] + W)
            n += self.num[k, sy, sx]; d += self.den[k, sy, sx]; c += self.cov[k, sy, sx]
        s = np.where(d > 0, n / np.sqrt(np.maximum(d, 1e-30)), 0)
        s[c < 0.6 * self.T] = 0
        return s


def peaks(s, k=6, thr=None):
    pk = np.flatnonzero((s == ndimage.maximum_filter(s, size=5)) & (s > 0))
    pk = pk[np.argsort(-s.flat[pk])][:k]
    if thr is not None:
        pk = pk[s.flat[pk] >= thr]
    return pk


def search_grid(cube, vels, topk=6, norm=None, sample_every=25):
    """Per-velocity top-k local maxima. Returns raw S/N (T,k), xy, and the robust scatter of sampled maps."""
    W = cube.W
    best = np.zeros((len(vels), topk), np.float32); bxy = np.full((len(vels), topk, 2), -1, np.int32)
    samp = []
    for j, (vx, vy) in enumerate(vels):
        s = cube.sn(vx, vy)
        pk = peaks(s, topk)
        best[j, :len(pk)] = s.flat[pk]; bxy[j, :len(pk), 0] = pk % W; bxy[j, :len(pk), 1] = pk // W
        if j % sample_every == 0:
            samp.append(s[s != 0][::7])
    if norm is None:
        sc = np.concatenate(samp); norm = 1.4826 * np.median(np.abs(sc - np.median(sc)))
    return best, bxy, norm


def coarse_to_fine(cube, theta0, rr, sign=1, topk=6):
    """sign=-1: time-reversed control (same grids, flipped)."""
    vc = sign * P.velocity_grid(theta0, rmin=rr[0], rmax=rr[1], step=COARSE_STEP)
    bc, xyc, norm = search_grid(cube, vc, topk, sample_every=3)
    seeds = np.argwhere(bc / norm >= COARSE_THR)
    off = np.arange(-3, 4) * FINE_STEP                       # +-0.12 px/d
    fine = set()
    for j, _ in seeds:
        for ox in off:
            for oy in off:
                fine.add((round(vc[j, 0] + ox, 3), round(vc[j, 1] + oy, 3)))
    vf = np.array(sorted(fine)) if fine else np.zeros((0, 2))
    if len(vf):
        r = np.hypot(vf[:, 0], vf[:, 1]); vf = vf[(r >= rr[0] - 0.05) & (r <= rr[1] + 0.05)]
    bf, xyf, _ = search_grid(cube, vf, topk, norm=norm) if len(vf) else (np.zeros((0, topk)), np.zeros((0, topk, 2), int), norm)
    return dict(sn=bf / norm, xy=xyf, vels=vf, norm=norm, n_coarse=len(vc), n_fine=len(vf), n_seed=len(seeds))


def full_grid(cube, theta0, rr, sign=1, topk=6, step=FINE_STEP):
    v = sign * P.velocity_grid(theta0, rmin=rr[0], rmax=rr[1], step=step)
    b, xy, norm = search_grid(cube, v, topk)
    return dict(sn=b / norm, xy=xy, vels=v, norm=norm, n_coarse=0, n_fine=len(v), n_seed=0)


def detections(res, thr, topk=6):
    from run_search import detections as D
    K = res['sn'].shape[1] if res['sn'].ndim == 2 else topk
    return D(res['sn'].ravel(), res['xy'].reshape(-1, 2), np.repeat(res['vels'], K, 0), thr)


def seg_test(tb, img, sig_t, pix, d, tref):
    """6-segment consistency test at the detection's own velocity (as run_search.py). A variant that also accepted
    any of the 8 neighbouring grid velocities rescued Chaos in S19 (chi2 2.69 -> 1.91) but multiplied passing
    control detections (e.g. 0 -> 25 on the 2003 VS2 S19 tile), so it was dropped (results/validate_fast.log)."""
    f, e = P.segment_fluxes(tb, img, sig_t, pix, d['x0'], d['y0'], d['vx'], d['vy'], tref)
    return P.consistency_ok(f, e)


def search_tile(t, flux, wcs, hdr, path_for_cache=None, regimes=('fast', 'slow'), thr=5.5, verbose=True, inject=None):
    """Run the scan search on one (binned) tile. Returns the run_search-style summary dict."""
    from run_search import reflex_direction
    T0, H, W = flux.shape
    tref = 0.5 * (t.min() + t.max())
    if inject is not None:
        flux = P.inject(t, flux, inject['x0'], inject['y0'], inject['vx'], inject['vy'], tref, inject['flux'])
    theta0, rate50 = reflex_direction(wcs, H, W, tref)
    t1 = time.time()
    sm = P.star_model_for(path_for_cache, wcs, H, W, tref)
    tb, img, sig_t, pix = P.preprocess(t, flux, star_model=sm, donut=False)
    t_pre = time.time() - t1
    out = dict(sector=int(hdr['SECTOR']), cam=int(hdr['CAMERA']), ccd=int(hdr['CCD']), nbins=int(len(tb)),
               tref_btjd=float(tref), reflex_deg=float(theta0), reflex_rate_50au=float(rate50),
               t_preprocess_s=round(t_pre, 1), regimes={}, search=[], control=[])
    for reg in regimes:
        t2 = time.time()
        if reg == 'fast':
            cube = Cube(tb, img, sig_t, pix, tref, FAST[1])
            rs, rc = coarse_to_fine(cube, theta0, FAST, 1), coarse_to_fine(cube, theta0, FAST, -1)
        else:
            cube = Cube(tb, img, sig_t, pix, tref, SLOW[1], group=4)
            rs, rc = full_grid(cube, theta0, SLOW, 1), full_grid(cube, theta0, SLOW, -1)
        ds, dc = detections(rs, thr), detections(rc, thr)
        for d in ds + dc:
            ok, chi2, frac = seg_test(tb, img, sig_t, pix, d, tref)
            ra, dec = wcs.pixel_to_world_values(d['x0'], d['y0'])
            d.update(seg_ok=bool(ok), chi2=float(chi2), keep_frac=float(frac), ra=float(ra), dec=float(dec), regime=reg)
        out['search'] += ds; out['control'] += dc
        out['regimes'][reg] = dict(norm=float(rs['norm']), normc=float(rc['norm']), n_coarse=rs['n_coarse'],
                                   n_fine=rs['n_fine'], n_seed=rs['n_seed'], n_fine_c=rc['n_fine'],
                                   runtime_s=round(time.time() - t2, 1), n_search=len(ds), n_control=len(dc),
                                   n_search_pass=sum(d['seg_ok'] for d in ds), n_control_pass=sum(d['seg_ok'] for d in dc))
        if verbose:
            print(f'  {reg}: {out["regimes"][reg]}', flush=True)
    out['search'].sort(key=lambda d: -d['sn']); out['control'].sort(key=lambda d: -d['sn'])
    out['n_search'], out['n_control'] = len(out['search']), len(out['control'])
    out['n_search_pass'] = sum(d['seg_ok'] for d in out['search']); out['n_control_pass'] = sum(d['seg_ok'] for d in out['control'])
    out['runtime_s'] = round(time.time() - t1, 1)
    return out
