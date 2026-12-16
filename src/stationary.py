"""Experiment A: the near-stationary blind spot.

The scan subtracts each pixel's median over the sector (pipeline.preprocess, donut=False), so anything that moves
less than about one PSF in 27 d (rate < ~0.15 px/d) is removed together with the stars. Here the per-pixel median
is NOT subtracted. Instead:

  1. per sector: Gaia forward star model subtracted bin by bin, spatial high-pass only (pipeline.clean), then a
     sigma-clipped weighted mean over the whole sector = one deep "star-free" image; matched filter; S/N against
     the robust spatial scatter (so faint-star confusion is counted as noise).
  2. point sources in that deep image (local maxima >= THR) are measured at the same sky position in the deep
     images of every other sector of the field (forced, bilinear, each sector in its own pixel frame).
  3. a source is "unique" when it is significant in one sector and absent in all others: a faint star not in
     Gaia is in every sector; a TNO moves many pixels in a year (>= 4 px out to ~500 au) and is not.
  4. it must also be present in every part of its own sector (6-segment test, as in the scan): kills flares,
     single-bin glints and asteroid passages.

Control: the same steps on negative peaks (holes). Real objects are only positive, while subtraction residuals and
noise give both signs, so the number of unique negatives estimates the false-alarm rate.

usage:
  python src/stationary.py field <npz> <npz> [...]          deep images + cross-matching for stored binned cutouts
  python src/stationary.py inject <npz> <npz> [...] --sn 6,8,10,15 --n 40 [--rate 0.1]
"""
import os, sys, json, time, numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(__file__))
import pipeline as P

OUT = 'results/stationary'
THR = 5.0            # detection threshold in the deep image (robust spatial sigma)
UNIQUE_SIG = 5.0     # (f_A - f_B) / sqrt(sA^2 + sB^2) needed against every other sector
ABSENT_SIG = 2.5     # and f_B / s_B below this in every other sector
EDGE = 4             # px kept clear of the cutout edge in both frames
mad = lambda a: 1.4826 * np.median(np.abs(a - np.median(a)))


def deep_image(t, flux, sm, nseg=6, clip=4.0, scattered_light_cut=3.0):
    """Star-model-subtracted deep image of one sector (and of nseg time segments) without temporal median removal.
    Returns dict(flux=matched-filtered deep image in e-/s, sig=robust spatial sigma of it, seg=[...], segsig=[...],
    mask=bool pixels unusable, tsig=temporal-noise estimate of the same map, for comparison with the spatial one)."""
    import starmodel as S
    tb, fb, nb = P.bin_frames(t, flux)
    res, _ = S.fit_and_subtract(fb, *sm[:2])
    res = P.clean(res, hp_size=15)                       # spatial only: stationary point sources survive
    sig_t = np.array([mad(r) for r in res])
    ok = sig_t < np.median(sig_t) * scattered_light_cut
    tb, res, sig_t = tb[ok], res[ok], sig_t[ok]
    w = 1.0 / sig_t ** 2

    def stack(sel):
        r, ww = res[sel], w[sel]
        med = np.median(r, 0)
        dev = 1.4826 * np.median(np.abs(r - med), 0)
        good = np.abs(r - med) <= clip * np.maximum(dev, 1e-6)     # asteroid passages, glints
        W = (ww[:, None, None] * good).sum(0)
        img = (ww[:, None, None] * good * r).sum(0) / np.maximum(W, 1e-12)
        return ndimage.gaussian_filter(img, 0.8)

    mask = np.zeros(res.shape[1:], bool)
    if len(sm) > 2:
        mask |= sm[2]
    full = stack(np.ones(len(tb), bool))
    use = ~mask
    out = dict(flux=full, sig=mad(full[use]), mask=mask, tb=tb, n_bins=int(len(tb)))
    # temporal estimate: scatter of the per-bin filtered residuals / sqrt(N) (excludes static confusion)
    fil = np.array([ndimage.gaussian_filter(r, 0.8) for r in res[::4]])
    out['tsig'] = float(np.median(1.4826 * np.median(np.abs(fil - np.median(fil, 0)), 0)[use]) / np.sqrt(len(tb) / 1.0) * np.sqrt(1))
    edges = np.linspace(tb.min(), tb.max() + 1e-6, nseg + 1)
    out['seg'], out['segsig'] = [], []
    for k in range(nseg):
        sel = (tb >= edges[k]) & (tb < edges[k + 1])
        if sel.sum() < 4:
            out['seg'].append(np.full_like(full, np.nan)); out['segsig'].append(np.nan); continue
        s = stack(sel)
        out['seg'].append(s); out['segsig'].append(mad(s[use]))
    return out


def peaks(D, thr=THR, sign=+1):
    """Local maxima (sign=+1) or minima (sign=-1) of the S/N map, with 3x3 centroids."""
    snr = sign * D['flux'] / D['sig']
    snr = np.where(D['mask'], 0.0, snr)
    H, W = snr.shape
    loc = (snr == ndimage.maximum_filter(snr, size=5)) & (snr >= thr)
    loc[:EDGE] = loc[-EDGE:] = False; loc[:, :EDGE] = loc[:, -EDGE:] = False
    out = []
    for y, x in zip(*np.nonzero(loc)):
        win = np.clip(sign * D['flux'][y - 1:y + 2, x - 1:x + 2], 0, None)
        yy, xx = np.mgrid[-1:2, -1:2]
        s = win.sum()
        cx = x + (win * xx).sum() / s if s > 0 else float(x)
        cy = y + (win * yy).sum() / s if s > 0 else float(y)
        out.append(dict(x=float(cx), y=float(cy), sn=float(snr[y, x])))
    return out


def sample(img, x, y):
    return float(ndimage.map_coordinates(img, [[y], [x]], order=1, mode='nearest')[0])


def measure(D, x, y, sign=+1):
    """Forced flux (sign-corrected) and its sigma at pixel (x, y) of sector D; None if off the usable area."""
    H, W = D['flux'].shape
    if not (EDGE <= x < W - EDGE and EDGE <= y < H - EDGE):
        return None
    if D['mask'][int(round(y)), int(round(x))]:
        return None
    return sign * sample(D['flux'], x, y), D['sig']


def segment_test(D, x, y, sign=+1):
    f = np.array([sign * sample(s, x, y) if np.isfinite(s).all() else np.nan for s in D['seg']])
    e = np.array(D['segsig'])
    good = np.isfinite(f) & np.isfinite(e)
    if good.sum() < 4:
        return False, f.tolist()
    return bool(P.consistency_ok(f[good], e[good])), [round(v, 4) for v in f]


def crossmatch(sectors, sign=+1, thr=THR):
    """sectors: list of dict(name, wcs, D). Returns all peaks with forced fluxes elsewhere and verdicts."""
    rows = []
    for i, A in enumerate(sectors):
        for p in peaks(A['D'], thr, sign):
            ra, dec = A['wcs'].pixel_to_world_values(p['x'], p['y'])
            fA = sign * sample(A['D']['flux'], p['x'], p['y']); sA = A['D']['sig']
            others, unique, n_cov = [], True, 0
            for j, B in enumerate(sectors):
                if j == i:
                    continue
                bx, by = B['wcs'].world_to_pixel_values(ra, dec)
                m = measure(B['D'], float(bx), float(by), sign)
                if m is None:
                    continue
                n_cov += 1
                fB, sB = m
                z = (fA - fB) / np.hypot(sA, sB)
                others.append(dict(sector=B['name'], f=round(fB, 4), sn=round(fB / sB, 2), z=round(z, 2)))
                if not (z >= UNIQUE_SIG and fB / sB < ABSENT_SIG):
                    unique = False
            seg_ok, segf = segment_test(A['D'], p['x'], p['y'], sign)
            rows.append(dict(sector=A['name'], x=round(p['x'], 2), y=round(p['y'], 2), ra=round(float(ra), 5),
                             dec=round(float(dec), 5), sn=round(p['sn'], 2), f=round(fA, 4), n_cov=n_cov,
                             others=others, unique=bool(unique and n_cov > 0), seg_ok=seg_ok, seg=segf,
                             flag=bool(unique and n_cov > 0 and seg_ok)))
    return rows


# ------------------------------------------------------------------ data
def load_sector(path, inject=None):
    """Binned cutout -> dict(name, wcs, D). inject: list of (x, y, flux_es, vx, vy) added to the binned frames."""
    t, flux, wcs, hdr = P.load_cutout(path)
    H, W = flux.shape[1:]
    tref = float(np.median(t))
    sm = P.star_model_for(path, wcs, H, W, tref)
    if inject:
        for x, y, f, vx, vy in inject:
            flux = P.inject(t, flux, x, y, vx, vy, tref, f)
    D = deep_image(t, flux, sm)
    name = f"s{hdr.get('SECTOR'):03d}_{hdr.get('CAMERA')}{hdr.get('CCD')}_" + os.path.basename(path).split('_')[1][:6]
    return dict(name=name, wcs=wcs, D=D, path=path, t=t, tref=tref)


def overlap_area(sectors):
    """Pixels of each sector whose sky position is usable in at least one other sector."""
    out = {}
    for i, A in enumerate(sectors):
        H, W = A['D']['flux'].shape
        yy, xx = np.mgrid[EDGE:H - EDGE, EDGE:W - EDGE]
        ra, dec = A['wcs'].pixel_to_world_values(xx.ravel(), yy.ravel())
        cov = np.zeros(xx.size, bool)
        for j, B in enumerate(sectors):
            if j == i:
                continue
            bx, by = B['wcs'].world_to_pixel_values(ra, dec)
            Hb, Wb = B['D']['flux'].shape
            cov |= (bx >= EDGE) & (bx < Wb - EDGE) & (by >= EDGE) & (by < Hb - EDGE)
        out[A['name']] = int(cov.sum())
    return out


def run_field(paths, tag='tno2_field'):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    secs = [load_sector(p) for p in paths]
    t_build = time.time() - t0
    pos, neg = crossmatch(secs, +1), crossmatch(secs, -1)
    summ = dict(tag=tag, paths=paths, build_s=round(t_build, 1), overlap_px=overlap_area(secs),
                sectors={s['name']: dict(sig=round(float(s['D']['sig']), 5), tsig=round(s['D']['tsig'], 5),
                                         n_bins=s['D']['n_bins']) for s in secs})
    for lab, rows in (('pos', pos), ('neg', neg)):
        cov = [r for r in rows if r['n_cov'] > 0]
        summ[lab] = dict(peaks=len(rows), covered=len(cov), unique=sum(r['unique'] for r in cov),
                         flagged=sum(r['flag'] for r in cov))
    json.dump(dict(summary=summ, pos=pos, neg=neg), open(f'{OUT}/{tag}.json', 'w'), indent=1, default=float)
    np.savez_compressed(f'{OUT}/{tag}_deep.npz', **{s['name']: s['D']['flux'] for s in secs},
                        **{s['name'] + '_mask': s['D']['mask'] for s in secs})
    print(json.dumps(summ, indent=1))
    for r in pos + neg:
        if r['flag']:
            print(('+' if r in pos else '-'), r['sector'], r['x'], r['y'], r['ra'], r['dec'], 'S/N', r['sn'],
                  'others', [(o['sector'], o['sn']) for o in r['others']])
    return secs, pos, neg


def run_inject(paths, sns=(6, 8, 10, 15), n=40, rate=0.0, seed=1, tag=None):
    """Inject static (or slow, rate px/d in a random direction) point sources into the FIRST cutout at random usable
    positions inside the overlap, at target deep-image S/N values; count recovered + flagged."""
    rng = np.random.default_rng(seed)
    base = [load_sector(p) for p in paths]
    A = base[0]
    D = A['D']; H, W = D['flux'].shape
    # gain: deep matched-filter amplitude per injected e-/s (measured once, exact pixel)
    probe = load_sector(paths[0], inject=[(W / 2 + 0.3, H / 2 - 0.2, 1.0, 0, 0)])
    gain = (sample(probe['D']['flux'], W / 2 + 0.3, H / 2 - 0.2) - sample(D['flux'], W / 2 + 0.3, H / 2 - 0.2))
    print(f'gain {gain:.4f} deep-filter e-/s per injected e-/s; deep sigma {D["sig"]:.5f} e-/s', flush=True)
    # candidate positions: usable in A, covered by another sector, away from detected peaks
    pk = peaks(D, 3.0, +1) + peaks(D, 3.0, -1)
    cand = []
    while len(cand) < n:
        x, y = rng.uniform(EDGE + 2, W - EDGE - 2), rng.uniform(EDGE + 2, H - EDGE - 2)
        if D['mask'][int(y), int(x)] or any((p['x'] - x) ** 2 + (p['y'] - y) ** 2 < 25 for p in pk):
            continue
        ra, dec = A['wcs'].pixel_to_world_values(x, y)
        if not any(measure(B['D'], *map(float, B['wcs'].world_to_pixel_values(ra, dec))) for B in base[1:]):
            continue
        if any((c[0] - x) ** 2 + (c[1] - y) ** 2 < 100 for c in cand):
            continue
        cand.append((x, y))
    out = []
    for sn in sns:
        f = sn * D['sig'] / gain
        injs = []
        for x, y in cand:
            th = rng.uniform(0, 2 * np.pi)
            injs.append((x, y, f, rate * np.cos(th), rate * np.sin(th)))
        # batches of 10 well-separated sources per run (they are >= 10 px apart)
        got = []
        for b in range(0, len(injs), 10):
            Ai = load_sector(paths[0], inject=injs[b:b + 10])
            rows = crossmatch([Ai] + base[1:], +1, thr=THR)
            for x, y, *_ in injs[b:b + 10]:
                xm, ym = x, y
                near = [r for r in rows if r['sector'] == Ai['name'] and (r['x'] - xm) ** 2 + (r['y'] - ym) ** 2 < 1.5 ** 2]
                r = max(near, key=lambda r: r['sn']) if near else None
                got.append(dict(x=round(x, 2), y=round(y, 2), det=bool(r), sn=r['sn'] if r else None,
                                unique=bool(r and r['unique']), flag=bool(r and r['flag'])))
        rec = dict(sn=sn, flux_es=round(f, 4), n=len(got), det=sum(g['det'] for g in got),
                   unique=sum(g['unique'] for g in got), flag=sum(g['flag'] for g in got), rate=rate)
        print(json.dumps(rec, default=float), flush=True)
        out.append(dict(rec, items=got))
    tag = tag or f'inject_rate{rate:g}'
    json.dump(dict(gain=gain, sig=D['sig'], paths=paths, results=out), open(f'{OUT}/{tag}.json', 'w'), indent=1, default=float)
    return out


if __name__ == '__main__':
    cmd, args = sys.argv[1], sys.argv[2:]
    opt = {a.split('=')[0]: a.split('=')[1] for a in args if a.startswith('--') and '=' in a}
    paths = [a for a in args if not a.startswith('--')]
    if cmd == 'field':
        run_field(paths, tag=opt.get('--tag', 'tno2_field'))
    elif cmd == 'inject':
        run_inject(paths, sns=[float(s) for s in opt.get('--sn', '6,8,10,15').split(',')], n=int(opt.get('--n', 40)),
                   rate=float(opt.get('--rate', 0)), tag=opt.get('--tag'))
