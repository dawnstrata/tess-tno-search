"""Link single-sector detections across sectors (Lambert, see link.py) and measure the chance-link rate.

usage: python src/run_link.py out.json results/s19_a.json results/s19_b.json results/s45_a.json ...
Detections from every tile are pooled; all pairs from different sectors are tried. As in Han et al. 2026b:
both members need S/N >= 5.5, one >= 6.5. Pairs with a control (time-reversed) detection cannot be real
and give the chance-link rate per pair; a 'search' x 'search' link is a candidate.
"""
import sys, json, time, itertools, numpy as np
sys.path.insert(0, 'src'); import link as L

PAIRS = None
if '--pairs' in sys.argv:
    k = sys.argv.index('--pairs'); PAIRS = sys.argv[k + 1]; del sys.argv[k:k + 2]
LOCAL = '--local' in sys.argv
if LOCAL:
    sys.argv.remove('--local')
out, files = sys.argv[1], sys.argv[2:]
tiles = []
for f in files:
    sec = json.load(open(f))['sector']
    for which in ('search', 'control'):
        S = L.Sector(f, which=which, label=f.split('/')[-1].replace('.json', ''), local=LOCAL)
        S.sector = sec
        tiles.append(S)
print('tiles:', [(S.label, S.kind, len(S.dets)) for S in tiles])
rows = []; t0 = time.time()
if PAIRS:
    rows = json.load(open(PAIRS))
    rows = rows['pairs'] if isinstance(rows, dict) else rows
for A, B in ([] if PAIRS else itertools.combinations(tiles, 2)):
    if A.sector == B.sector:
        continue
    if A.jd > B.jd:
        A, B = B, A
    for i, d1 in enumerate(A.dets):
        for j, d2 in enumerate(B.dets):
            if max(d1['sn'], d2['sn']) < 6.5:
                continue
            r = L.link_pair(d1, A, d2, B)
            rows.append(dict(t1=A.label, k1=A.kind, s1=A.sector, i1=i, sn1=d1['sn'], ra1=d1['ra'], dec1=d1['dec'],
                             vx1=d1['vx'], vy1=d1['vy'],
                             t2=B.label, k2=B.kind, s2=B.sector, i2=j, sn2=d2['sn'], ra2=d2['ra'], dec2=d2['dec'],
                             vx2=d2['vx'], vy2=d2['vy'], **{k: v for k, v in r.items()}))
print(f'{len(rows)} pairs in {time.time() - t0:.0f} s')
json.dump(rows, open(out, 'w'), default=float)
lk = [r for r in rows if r['chi2'] < 4]
real = [r for r in rows if r['k1'] == 'search' and r['k2'] == 'search']
ctl = [r for r in rows if 'control' in (r['k1'], r['k2'])]
print(f"search x search: {len(real)} pairs, {sum(r['chi2'] < 4 for r in real)} links")
print(f"with a control : {len(ctl)} pairs, {sum(r['chi2'] < 4 for r in ctl)} links "
      f"-> chance rate {sum(r['chi2'] < 4 for r in ctl) / max(len(ctl), 1):.2e} per pair, "
      f"expected among search pairs {sum(r['chi2'] < 4 for r in ctl) / max(len(ctl), 1) * len(real):.2f}")
for r in sorted(lk, key=lambda r: r['chi2']):
    print(f"{r['k1'][:3]} S{r['s1']} {r['t1']}#{r['i1']} S/N {r['sn1']:.1f}  <->  {r['k2'][:3]} S{r['s2']} {r['t2']}#{r['i2']} "
          f"S/N {r['sn2']:.1f}   chi2 {r['chi2']:.2f}  D {r['D1']:.1f}/{r['D2']:.1f} au  a {r['a']:.1f} e {r['e']:.2f} i {r['i']:.1f}")

# ---- three-sector chains: every accepted pair link is tried with every detection in a third sector (one
# orbit through all three; a real object's other pairs often just miss chi2 < 4 at S/N ~8).
TRI_MAX = 12.6                                                   # chi2, 6 dof, p = 0.05
tile = {(S.label, S.kind): S for S in tiles}
key = lambda r, n: (r[f't{n}'], r[f'k{n}'], r[f'i{n}'])
tri, seen = [], set()
for r in lk:
    for S in tiles:
        if S.sector in (r['s1'], r['s2']):
            continue
        for i, d in enumerate(S.dets):
            ks = sorted([key(r, 1), key(r, 2), (S.label, S.kind, i)], key=lambda k: tile[k[:2]].jd)
            if tuple(ks) in seen:
                continue
            seen.add(tuple(ks))
            (SA, dA), (SB, dB), (SC, dC) = [(tile[k[:2]], tile[k[:2]].dets[k[2]]) for k in ks]
            t = L.link_triplet(dA, SA, dB, SB, dC, SC)
            tri.append(dict(A=ks[0], B=ks[1], C=ks[2], sn=[dA['sn'], dB['sn'], dC['sn']],
                            control=any(k[1] == 'control' for k in ks), **t))
print(f'{len(tri)} three-sector chains tried; accepted (chi2 < {TRI_MAX}, 6 dof) marked *:')
for t in sorted(tri, key=lambda t: t['chi2'])[:12]:
    print(f"  {'*' if t['chi2'] < TRI_MAX else ' '} {'CONTROL ' if t['control'] else ''}{t['A']} -> {t['B']} -> {t['C']}  "
          f"S/N {np.round(t['sn'], 1)}  chi2 {t['chi2']:.2f}"
          + (f"  a {t['a']:.1f} e {t['e']:.2f} i {t['i']:.1f} q {t['q']:.1f}  dposB {np.round(t['dposB'], 2)}" if 'a' in t else ''))
json.dump(dict(pairs=rows, triplets=tri), open(out, 'w'), default=float)
ok = [t for t in tri if t['chi2'] < TRI_MAX]
print(f"accepted chains: {sum(not t['control'] for t in ok)} search-only, {sum(t['control'] for t in ok)} with a control "
      f"(of {sum(t['control'] for t in tri)} control chains tried)")
