"""Injection-recovery: plant moving Gaussian-PRF sources in a real cutout, run the full preprocessing,
then search a local velocity window (+-0.3 px/day) around each injected velocity, normalising S/N
by the scatter of trial paths (as in the blind search). Recovered = peak within 2 px of truth with
S/N >= threshold and passing the 6-segment consistency test.

Flux->V: TESS zero point F=1 e-/s at T=20.44 (TESS Instrument Handbook), V-T = 0.45 for TNO
colours (Han et al. TESS TNO-2: 0.81 e-/s at V=21.1 implies V-T=0.43).
usage: python src/injrec.py <cutout> <out.json> <threshold> [--gaia] [--nodonut] [--kpca N]
Same RNG seed => identical injected sources for every preprocessing variant.
"""
import sys, json, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import pipeline as P
from run_search import reflex_direction

ZP, VMT = 20.44, 0.45
flux_to_V = lambda f: ZP - 2.5 * np.log10(f) + VMT


def main():
    path, outp, thr = sys.argv[1], sys.argv[2], float(sys.argv[3])
    t, flux0, wcs, hdr = P.load_cutout(path)
    T0, H, W = flux0.shape
    tref = 0.5 * (t.min() + t.max())
    theta0, _ = reflex_direction(wcs, H, W, tref)
    kw = dict(donut='--nodonut' not in sys.argv)
    if '--kpca' in sys.argv: kw['k_pca'] = int(sys.argv[sys.argv.index('--kpca') + 1])
    if '--gaia' in sys.argv: kw['star_model'] = P.star_model_for(path, wcs, H, W, tref)
    rng = np.random.default_rng(42)
    fluxes = [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]
    nrep, per = 4, 3          # 4 realisations x 3 sources per flux level
    rows = []
    for fl in fluxes:
        for rep in range(nrep):
            flux = flux0.copy(); truths = []
            ys = rng.permutation(np.arange(12, H - 12, 18))[:per]
            for y0 in ys:
                rate = rng.uniform(1.5, 5.0); ang = np.radians(theta0 + rng.uniform(-25, 25))
                vx, vy = rate * np.cos(ang), rate * np.sin(ang)
                x0 = rng.uniform(0.35 * W, 0.65 * W)
                flux = P.inject(t, flux, x0, y0 + rng.uniform(-2, 2), vx, vy, tref, fl)
                truths.append((x0, float(y0), vx, vy))
            tb, img, sig, pix = P.preprocess(t, flux, **kw)
            for (x0, y0, vx, vy) in truths:
                g = np.arange(-0.3, 0.301, 0.04)
                vels = np.array([(vx + a, vy + b) for a in g for b in g])
                sn, bxy, norm = P.stack_search(tb, img, sig, pix, vels, tref, topk=6)
                # best local maximum within 2 px of the truth over the velocity window
                best = -1; bestd = None
                for j, vv in enumerate(vels):
                    for q in range(sn.shape[1]):
                        bx, by = bxy[j, q]
                        if bx >= 0 and np.hypot(bx - x0, by - y0) <= 2 and sn[j, q] > best:
                            best = sn[j, q]; bestd = (int(bx), int(by), float(vv[0]), float(vv[1]))
                ok = False; chi2 = frac = np.nan
                if bestd is not None and best >= thr:
                    f, e = P.segment_fluxes(tb, img, sig, pix, *bestd, tref)
                    ok, chi2, frac = P.consistency_ok(f, e)
                rows.append(dict(flux=fl, V=float(flux_to_V(fl)), x0=x0, y0=y0, vx=vx, vy=vy,
                                 sn=float(best), passed=bool(ok and best >= thr)))
            print(fl, rep, [round(r['sn'], 1) for r in rows[-per:]], flush=True)
    summ = {}
    for fl in fluxes:
        r = [x for x in rows if x['flux'] == fl]
        summ[fl] = dict(V=round(float(flux_to_V(fl)), 2), n=len(r), frac=float(np.mean([x['passed'] for x in r])),
                        median_sn=float(np.median([x['sn'] for x in r])))
    json.dump(dict(file=path, threshold=thr, variant=' '.join(sys.argv[4:]), summary=summ, rows=rows), open(outp, 'w'), indent=1)
    for fl, s in summ.items():
        print(f"flux {fl:4.2f} e/s  V~{s['V']:5.2f}  recovered {s['frac']*100:5.1f}%  median S/N {s['median_sn']:.1f}")


if __name__ == '__main__':
    main()
