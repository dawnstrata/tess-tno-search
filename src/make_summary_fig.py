"""Pilot summary figure: completeness vs V (injection-recovery) + blind-recovery stamps of known TNOs."""
import sys, json, numpy as np
sys.path.insert(0, 'src'); import pipeline as P
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
INK, MUTED, BLUE, GRID = '#1f2328', '#6e7781', '#2a6fdb', '#d8dee4'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED})
def curve(fn):
    rows = json.load(open(fn))['rows']
    fl = sorted(set(r['flux'] for r in rows)); V = [rows[[r['flux'] for r in rows].index(f)]['V'] for f in fl]
    rec = [np.mean([(x['sn'] >= 7) and x['passed'] for x in rows if x['flux'] == f]) for f in fl]
    n = [sum(x['flux'] == f for x in rows) for f in fl]
    return V, rec, n
fig = plt.figure(figsize=(11, 3.4)); gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1], wspace=0.3)
ax = fig.add_subplot(gs[0])
for fn, col, lab in [('results/injrecK_baseline.json', MUTED, 'donut + PCA (pilot), V$_{50}$ 20.7'),
                     ('results/injrecK_gaia_nodonut.json', BLUE, 'Gaia ePSF model + PCA, V$_{50}$ 21.3')]:
    V, rec, n = curve(fn)
    err = [np.sqrt(p * (1 - p) / k) if 0 < p < 1 else 0.5 / k for p, k in zip(rec, n)]
    ax.errorbar(V, rec, yerr=err, color=col, marker='o', ms=7, lw=2, capsize=0, mec='white', mew=2, label=lab)
ax.legend(loc='upper left', fontsize=7.5, frameon=False)
ax.axvline(21.57, color=MUTED, ls='--', lw=1); ax.text(22.5, 0.12, 'Han et al. 2026b\nV$_{50}$ = 21.6', color=MUTED, fontsize=7.5, ha='left')
for nm, v, yt in [('2003 VS2', 19.64, -0.15), ('Chaos', 20.81, -0.15), ('TESS TNO-2', 21.1, -0.27)]:
    ax.annotate(nm, (v, -0.04), xytext=(v, yt), ha='center', fontsize=7.5, color=INK, arrowprops=dict(arrowstyle='-', color=MUTED, lw=.6))
ax.set_xlim(19.4, 22.6); ax.set_ylim(-0.33, 1.05); ax.set_yticks([0, .2, .4, .6, .8, 1]); ax.invert_xaxis()
ax.set_xlabel('V (mag)'); ax.set_ylabel('recovered fraction (S/N≥7 + segment test)')
ax.set_title('Injection-recovery, S19 1-4, b≈+3°', loc='left', color=INK, fontsize=9.5)
ax.grid(color=GRID, lw=.6); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
known = json.load(open('refs/known_s19.json'))
for j, (o, nm, key) in enumerate([('84922', '(84922) 2003 VS2, V=19.6', 'vs2'), ('19521', '(19521) Chaos, V=20.8', 'chaos')]):
    det = [x for x in json.load(open(f'results/s19_{key}_gaiaM.json'))['search'] if x['seg_ok']]
    best = max(det, key=lambda x: x['sn'])
    t, flux, wcs, hdr = P.load_cutout(known[o]); tref = 0.5 * (t.min() + t.max())
    kw, _ = P.variant_kwargs([], known[o], wcs, flux.shape[1], flux.shape[2], tref)
    tb, img, sig, pix = P.preprocess(t, flux, **kw)
    acc = np.zeros_like(img[0]); den = np.zeros_like(img[0])
    w = 1 / (sig[:, None, None] ** 2 * pix[None] ** 2); w[~np.isfinite(w)] = 0
    for k in range(len(tb)):
        dx = int(np.rint(best['vx'] * (tb[k] - tref))); dy = int(np.rint(best['vy'] * (tb[k] - tref)))
        acc += np.roll(np.roll(img[k] * w[k], -dy, 0), -dx, 1); den += np.roll(np.roll(w[k], -dy, 0), -dx, 1)
    S = np.where(den > 0, acc / np.sqrt(den), 0); S /= 1.4826 * np.median(np.abs(S - np.median(S)))
    x0, y0 = best['x0'], best['y0']; st = S[y0 - 15:y0 + 16, x0 - 15:x0 + 16]
    a2 = fig.add_subplot(gs[j + 1]); im = a2.imshow(st, origin='lower', cmap='Greys', vmin=-3, vmax=max(8, st.max() * 0.8))
    a2.set_xticks([]); a2.set_yticks([]); a2.set_title(f'{nm}\nblind #1 after vetting, S/N {best["sn"]:.1f}', loc='left', fontsize=8.5, color=INK)
fig.savefig('results/pilot_summary.png', dpi=150, bbox_inches='tight', facecolor='white')
