"""Experiment B, stage 2: test a two-sector link with a forced stack in a third sector.

For a link (detections A, B in two sectors) we sample orbits consistent with it (Lambert, chi2 < chi2_min + 4,
same orbit priors as link.py), predict each orbit's position and pixel motion at a third sector, stream one tile
there, and measure the stacked S/N only along those predicted paths: the maximum over samples of the shift-stack
S/N within R_PX of each sample's predicted position at its predicted rate.

Null: the same statistic with the whole predicted cloud displaced to N_NULL random offsets in the tile (same rates),
and with the rates reversed in time. p = (1 + #null >= observed) / (1 + N_NULL). This calibrates the statistic
empirically, so no noise model or trials factor has to be assumed.

Injection check (--inject SN): a synthetic source is added along one sampled orbit before the forced stack, at a
flux giving the requested single-sector S/N, to measure how often a real object would pass.

  .venv/bin/python src/subthresh_force.py LINK_JSON [--inject 5]
"""
import sys, os, json, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import link as L

R_PX = 1.5
MASK_SIG = 5.0           # |zero-motion stack| above this (robust sigma) = star residual
SEG_TOP, SEG_MIN = 12, 4.0   # segment-test the 12 best paths above S/N 4
N_INJ_POS = 4            # injection positions per target S/N
N_NULL = 300
NSAMP = 300


def link_states(dA, SA, dB, SB, n=NSAMP, dchi2=4.0):
    """Orbits (r, v at A's emission epoch) consistent with the pair: dense (D1, D2) grid, chi2 < min + dchi2."""
    best = L.link_pair(dA, SA, dB, SB)
    D1g = np.geomspace(best['D1'] / 1.6, best['D1'] * 1.6, 90); D2g = np.geomspace(best['D2'] / 1.6, best['D2'] * 1.6, 90)
    G1, G2 = np.meshgrid(D1g, D2g, indexing='ij')
    r1 = SA.robs + G1[..., None] * dA['u']; r2 = SB.robs + G2[..., None] * dB['u']
    t1 = SA.jd - G1 / L.C_AUD; t2 = SB.jd - G2 / L.C_AUD
    v1, v2 = L.lambert(r1, r2, t2 - t1)
    p1 = L.predicted_pix_rate(r1, v1, SA.robs, SA.vobs, dA['u'], dA['Jinv'])
    p2 = L.predicted_pix_rate(r2, v2, SB.robs, SB.vobs, dB['u'], dB['Jinv'])
    c = (np.sum((p1 - [dA['vx'], dA['vy']]) ** 2, -1) + np.sum((p2 - [dB['vx'], dB['vy']]) ** 2, -1)) / L.SIG ** 2
    a, e, inc, q = L.elements(r1, v1)
    ok = np.isfinite(c) & (e < 0.9) & (q > 15) & (inc <= 60) & (a > 0)
    c = np.where(ok, c, np.inf)
    sel = np.flatnonzero(c.ravel() < c.min() + dchi2)
    rng = np.random.default_rng(0)
    sel = rng.choice(sel, min(n, len(sel)), replace=False)
    return dict(r=r1.reshape(-1, 3)[sel], v=v1.reshape(-1, 3)[sel], t=t1.ravel()[sel], chi2_min=float(c.min()),
                D1=G1.ravel()[sel], D2=G2.ravel()[sel], best=best)


def predict_full(st, jd):
    """RA, Dec (deg) and barycentric (r, v) at emission for each state, seen from Earth at jd (light time included)."""
    robs, vobs = L.observer(jd)
    out, rr, vv = [], [], []
    for r0, v0, t0 in zip(st['r'], st['v'], st['t']):
        D = np.linalg.norm(r0 - robs)
        for _ in range(3):
            r, v = L.propagate(r0, v0, jd - D / L.C_AUD - t0)
            d = r - robs; D = np.linalg.norm(d)
        out.append((np.degrees(np.arctan2(d[1], d[0])) % 360, np.degrees(np.arcsin(d[2] / D)))); rr.append(r); vv.append(v)
    return np.array(out), np.array(rr), np.array(vv), robs, vobs


def best_third_sector(st, exclude, rel):
    """Released sector whose predicted cloud is tightest and fits on one tile (followup.tile_cover)."""
    import followup as FU
    best = None
    for s, jd in sorted(rel.items()):
        if s in exclude:
            continue
        rd, *_ = predict_full(dict(r=st['r'][:60], v=st['v'][:60], t=st['t'][:60]), jd)
        spread = np.hypot(np.std(rd[:, 0]) * np.cos(np.radians(rd[:, 1].mean())), np.std(rd[:, 1]))
        if spread > 0.15:
            continue
        tiles, frac = FU.tile_cover(rd, s, 1)
        if tiles and frac >= 0.9 and (best is None or spread < best[2]):
            best = (s, tiles[0], spread, jd)
    return best


def forced(link, rel, inject=(), verbose=True):
    import stream_cut as SC, pipeline as P, fastsearch as FS
    from astropy.wcs import WCS
    SA = L.Sector(link['fnA'], which=link.get('kindA', 'search')); SB = L.Sector(link['fnB'])
    dA = next(d for d in SA.dets if d['x0'] == link['detA']['x0'] and d['y0'] == link['detA']['y0'] and abs(d['vx'] - link['detA']['vx']) < 1e-6)
    dB = next(d for d in SB.dets if d['x0'] == link['detB']['x0'] and d['y0'] == link['detB']['y0'] and abs(d['vx'] - link['detB']['vx']) < 1e-6)
    st = link_states(dA, SA, dB, SB)
    third = best_third_sector(st, {link['sectorA'], link['sectorB']}, rel)
    if third is None:
        return dict(ok=False, why='no released sector where the predicted cloud fits one tile (spread <= 0.15 deg)')
    sec, tile, spread, jd = third
    t0 = time.time()
    d = SC.fetch(sec, tile['ra'], tile['dec'], verbose=False)
    wcs = WCS(d['hdr2']); T, H, W = d['flux'].shape
    tref = 0.5 * (d['t'].min() + d['t'].max())
    rd, rr, vv, robs, vobs = predict_full(st, tref + 2457000.0)
    x, y = wcs.world_to_pixel_values(rd[:, 0], rd[:, 1]); x = np.asarray(x); y = np.asarray(y)
    rates = []
    for k in range(len(x)):
        u = L.unit(*rd[k]); Jinv = np.linalg.inv(L.pix_jacobian(wcs, x[k], y[k]))
        rates.append(L.predicted_pix_rate(rr[k], vv[k], robs, vobs, u, Jinv))
    rates = np.array(rates)
    sm = P.star_model_for(None, wcs, H, W, tref)
    vmax = float(np.abs(rates).max()) + 0.3
    group = 1 if vmax > 1.2 else 4
    rq = np.round(rates / 0.04) * 0.04
    keys = {tuple(r) for r in rq}

    def build(flux):
        tb, img, sig_t, pix = P.preprocess(d['t'], flux, star_model=sm, donut=False)
        cube = FS.Cube(tb, img, sig_t, pix, tref, vmax, group=group)
        maps = {kk: cube.sn(*kk) for kk in keys}
        maps_rev = {kk: cube.sn(-kk[0], -kk[1]) for kk in keys}
        allm = np.array(list(maps.values()) + list(maps_rev.values()))
        nrm = 1.4826 * np.median(np.abs(allm - np.median(allm)))
        # star-residual mask: pixels bright in the zero-motion stack, dilated 2 px
        from scipy import ndimage
        s0 = cube.sn(0.0, 0.0); n0 = 1.4826 * np.median(np.abs(s0 - np.median(s0)))
        mask = ndimage.binary_dilation(np.abs(s0) > MASK_SIG * n0, iterations=2)
        return dict(maps=maps, rev=maps_rev, norm=nrm, mask=mask, pre=(tb, img, sig_t, pix))

    def stat(xs, ys, B, rev=False):
        """Highest S/N along any sampled path (3x3 px tolerance) that also passes the scan's segment-consistency
        test (rejects star residuals, asteroid crossings, single-segment blips). Same rule for prediction and null."""
        M = B['rev'] if rev else B['maps']
        cands = []
        for k in range(len(xs)):
            xi, yi = int(round(xs[k])), int(round(ys[k]))
            if not (1 <= xi < W - 1 and 1 <= yi < H - 1) or B['mask'][yi, xi]:
                continue
            sub = M[tuple(rq[k])][yi - 1:yi + 2, xi - 1:xi + 2]
            a = np.unravel_index(np.argmax(sub), sub.shape)
            cands.append((float(sub[a]) / B['norm'], xi - 1 + a[1], yi - 1 + a[0], k))
        if not cands:
            return np.nan
        cands.sort(reverse=True)
        for v, xi, yi, k in cands[:SEG_TOP]:
            if v < SEG_MIN:
                return v
            vx_, vy_ = (-rq[k][0], -rq[k][1]) if rev else rq[k]
            f, e = P.segment_fluxes(*B['pre'], xi, yi, vx_, vy_, tref)
            if P.consistency_ok(f, e)[0]:
                return v
        return min(SEG_MIN, cands[min(SEG_TOP, len(cands)) - 1][0])

    def run_stat(B):
        obs = stat(x, y, B)
        rng = np.random.default_rng(1)
        cx, cy = np.median(x), np.median(y)
        null = []
        for _ in range(20 * N_NULL):
            if len(null) >= N_NULL:
                break
            ox, oy = rng.uniform(5 - cx, W - 5 - cx), rng.uniform(5 - cy, H - 5 - cy)
            if np.hypot(ox, oy) < 6:
                continue
            v = stat(x + ox, y + oy, B)
            if np.isfinite(v):
                null.append(v)
        null = np.array(null)
        return obs, null, stat(x, y, B, rev=True)

    flux = d['flux']
    B = build(flux)
    obs, null, rev_at = run_stat(B)
    p = (1 + np.sum(null >= obs)) / (1 + len(null)) if np.isfinite(obs) else 1.0
    inj_res = []
    if inject:         # detection efficiency: sources along sampled orbits, flux from the measured S/N-per-flux gain
        k0 = int(np.argmin(np.hypot(x - np.median(x), y - np.median(y))))
        def at_pix(Bx, k, rate):
            xi, yi = int(round(x[k])), int(round(y[k]))
            return float(Bx['maps'][tuple(np.round(np.array(rate) / 0.04) * 0.04)][yi, xi]) / Bx['norm']
        g = build(P.inject(d['t'], flux, float(x[k0]), float(y[k0]), float(rates[k0, 0]), float(rates[k0, 1]), tref, 0.2))
        gain = (at_pix(g, k0, rates[k0]) - at_pix(B, k0, rates[k0])) / 0.2       # stacked S/N per e-/s
        rng = np.random.default_rng(7)
        ks = rng.choice(len(x), min(N_INJ_POS, len(x)), replace=False)
        for target in inject:
            for k in ks:
                Bi = build(P.inject(d['t'], flux, float(x[k]), float(y[k]), float(rates[k, 0]), float(rates[k, 1]), tref, target / gain))
                o = stat(x, y, Bi)
                pi = (1 + np.sum(null >= o)) / (1 + len(null)) if np.isfinite(o) else 1.0
                inj_res.append(dict(target_sn=target, k=int(k), flux_es=float(target / gain), forced_sn=float(o), p=float(pi)))
                if verbose:
                    print(f'    inject S/N {target}: forced {o:.2f}, p {pi:.3f}', flush=True)

    on_mask = float(np.mean([B['mask'][int(round(b)), int(round(a))] for a, b in zip(x, y) if 0 <= round(a) < W and 0 <= round(b) < H]))
    out = dict(ok=True, frac_prediction_masked=on_mask, frac_tile_masked=float(B['mask'].mean()), sector=sec, tile=tile, spread_deg=float(spread), n_samples=int(len(x)),
               frac_on_tile=float(np.mean((x > 0) & (x < W) & (y > 0) & (y < H))), forced_sn=float(obs),
               p_value=float(p), null_median=float(np.median(null)), null_p95=float(np.percentile(null, 95)),
               null_p99=float(np.percentile(null, 99)), n_null=int(len(null)), reversed_at_prediction=float(rev_at),
               gain_sn_per_es=float(gain) if inject else None, injections=inj_res, seconds=round(time.time() - t0, 1),
               mb=round(d['bytes'] / 1e6, 1), chi2_min=st['chi2_min'],
               orbit={k: st['best'].get(k) for k in ('a', 'e', 'i', 'q', 'D1', 'D2')})
    if verbose:
        print(json.dumps(out), flush=True)
    return out


def links_from_stage1(stage1='results/subthresh/stage1.json', min_e_margin=0.01):
    """Stage-1 links as stage-2 inputs (both search and control), best first (lowest chi2, e not pegged at 0.9)."""
    import glob
    R = json.load(open(stage1))['results']
    T = {}
    for fn in glob.glob('scan/tiles/*.json'):
        d = json.load(open(fn)); T[d['key']] = (fn, d['sector'])
    out = []
    for r in R:
        SA = L.Sector(T[r['key']][0], which=r['kind'])
        for l in r['links']:
            SB = L.Sector(T[l['tileB']][0])
            dA, dB = SA.dets[r['i']], SB.dets[l['j']]
            out.append(dict(id=f"{r['kind'][0]}_{r['key']}_{dA['x0']}_{dA['y0']}__{l['tileB']}_{dB['x0']}_{dB['y0']}",
                            kindA=r['kind'], fnA=T[r['key']][0], fnB=T[l['tileB']][0], sectorA=T[r['key']][1], sectorB=T[l['tileB']][1],
                            detA={k: dA[k] for k in ('x0', 'y0', 'vx', 'vy', 'sn')}, detB={k: dB[k] for k in ('x0', 'y0', 'vx', 'vy', 'sn')},
                            chi2=l['chi2'], e=l['e'], a=l['a'], pegged=bool(l['e'] > 0.9 - min_e_margin)))
    return sorted(out, key=lambda x: (x['pegged'], x['chi2']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('ids', nargs='*', help='link ids (default: list them)')
    ap.add_argument('--inject', type=float, nargs='*', default=[])
    a = ap.parse_args()
    import scan
    rel = scan.released_sectors()
    links = links_from_stage1()
    if not a.ids:
        for x in links:
            print(x['id'], x['kindA'], round(x['chi2'], 2), 'e', round(x['e'], 2), 'pegged' if x['pegged'] else '')
        sys.exit()
    os.makedirs('results/subthresh', exist_ok=True)
    for lid in a.ids:
        lk = next(x for x in links if x['id'] == lid)
        for inj in [None]:
            r = forced(lk, rel, inject=a.inject, verbose=True)
            r.update(link=lid, kindA=lk['kindA'])
            print(json.dumps(r), flush=True)
            with open('results/subthresh/stage2.jsonl', 'a') as f:
                f.write(json.dumps(r) + '\n')
