"""Experiment C: Galactic-plane gaps.

The scan's field ranking gives |b| < 10 deg zero weight (crowding), and Han et al. 2026b searched only 1-6 px/d
within 32 deg of the ecliptic. Two kinds of field are therefore unsearched by anyone with TESS:
  G1  |b| < 10, |beta| < 20 : ecliptic crossings of the plane, slow range (0.15-1 px/d) new
  G2  |b| < 10, |beta| > 32 : plane at high ecliptic latitude, both ranges new
This samples both with the scan's own machinery (separate ledger: SCAN_DIR=results/expC) and compares the yield
per tile and per hour (candidates in excess of the time-reversed control, known-object recoveries) with the
main scan's off-plane fields.

usage:
  python src/expC.py fields [--n 12]       -> refs/expC_fields.json (G1 and G2 interleaved, cheapest first)
  SCAN_DIR=results/expC SCAN_FIELDS=refs/expC_fields.json CATALOG_DIR=results/expC/catalog python src/scan.py run --hours 2.5
  python src/expC.py summary              -> results/expC/summary.json
"""
import sys, os, json, numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MB = lambda s: 222 if s <= 26 else (650 if s <= 55 else 2000)


def group(f):
    if abs(f['glat']) >= 10:
        return None
    if abs(f['elat']) < 20:
        return 'G1'
    if abs(f['elat']) > 32:
        return 'G2'
    return None


def fields(n=12):
    F = json.load(open('refs/scan_fields.json'))['fields']
    done = set(json.load(open('scan/ledger.json'))['fields_done'])
    rel_max = json.load(open('refs/scan_fields.json'))['released_max']
    out = {}
    for g in ('G1', 'G2'):
        c = [f for f in F if group(f) == g and f['fid'] not in done and f['reach'] == 1.0]
        # value without the plane penalty: latitude prior x reach / cost (G1: slow only; G2: slow + fast)
        for f in c:
            f['priority_noplane'] = (f['w_slow'] + (f['w_fast'] if g == 'G2' else 0)) * f['reach'] / f['cost'] * 100
        c.sort(key=lambda f: -f['priority_noplane'])
        # spread on the sky: at most one field per 5x5 deg cell, so a few crowded regions don't dominate
        pick, cells = [], set()
        for f in c:
            cell = (int(f['ra'] // 5), int(f['dec'] // 5))
            if cell in cells:
                continue
            cells.add(cell); f['group'] = g; pick.append(f)
            if len(pick) >= n:
                break
        out[g] = pick
    inter = [f for pair in zip(out['G1'], out['G2']) for f in pair]
    json.dump(dict(made='expC', released_max=rel_max, fields=inter), open('refs/expC_fields.json', 'w'), separators=(',', ':'))
    for f in inter:
        print(f['group'], f['fid'], f"ra {f['ra']:.1f} dec {f['dec']:+.1f} b {f['glat']:+.1f} beta {f['elat']:+.1f} s1 {f['s1']} MB {MB(f['s1'])}")


def tile_stats(scan_dir):
    L = json.load(open(f'{scan_dir}/ledger.json'))
    rows = []
    for key, v in L['tiles'].items():
        if not v['why'].startswith('field'):
            continue
        res = json.load(open(f'{scan_dir}/tiles/{key}.json'))
        t = res['tile']
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        c = SkyCoord(t['ra'] * u.deg, t['dec'] * u.deg)
        b = c.galactic.b.deg; beta = c.barycentrictrueecliptic.lat.deg
        hi = lambda ds, reg: sum(1 for d in ds if d['sn'] >= 7 and d.get('regime') == reg)
        rows.append(dict(key=key, b=round(float(b), 1), beta=round(float(beta), 1), mb=v['mb'], s=v['runtime_s'],
                         fast_s=hi(res['search'], 'fast'), fast_c=hi(res['control'], 'fast'),
                         slow_s=hi(res['search'], 'slow'), slow_c=hi(res['control'], 'slow'),
                         norm_fast=res['regimes'].get('fast', {}).get('norm'), norm_slow=res['regimes'].get('slow', {}).get('norm')))
    cands = L['candidates']
    return rows, cands


def summary():
    out = {}
    for lab, d in (('main_offplane', 'scan'), ('expC', 'results/expC')):
        rows, cands = tile_stats(d)
        if lab == 'main_offplane':
            rows = [r for r in rows if abs(r['b']) >= 10]
            keys = {r['key'] for r in rows}
            cands = [c for c in cands if c['tile'] in keys]
        grp = {'all': rows} if lab == 'main_offplane' else {
            'G1': [r for r in rows if abs(r['beta']) < 20], 'G2': [r for r in rows if abs(r['beta']) > 32]}
        for g, rr in grp.items():
            keys = {r['key'] for r in rr}
            cc = [c for c in cands if c['tile'] in keys]
            from collections import Counter
            h = sum(r['s'] for r in rr) / 3600
            st = Counter(c['status'] for c in cc)
            out[f'{lab}:{g}'] = dict(
                tiles=len(rr), hours=round(h, 2), mb=round(sum(r['mb'] for r in rr)),
                sn7_fast_search=sum(r['fast_s'] for r in rr), sn7_fast_control=sum(r['fast_c'] for r in rr),
                sn7_slow_search=sum(r['slow_s'] for r in rr), sn7_slow_control=sum(r['slow_c'] for r in rr),
                candidates=len(cc), status=dict(st),
                plausible_unknown=sum(1 for c in cc if c['status'] not in ('implausible', 'known')),
                known=st.get('known', 0),
                plausible_unknown_per_hour=round(sum(1 for c in cc if c['status'] not in ('implausible', 'known')) / max(h, 1e-9), 2),
                median_norm_fast=float(np.median([r['norm_fast'] for r in rr if r['norm_fast']])) if rr else None,
                median_norm_slow=float(np.median([r['norm_slow'] for r in rr if r['norm_slow']])) if rr else None)
    os.makedirs('results/expC', exist_ok=True)
    json.dump(out, open('results/expC/summary.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'fields':
        fields(int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 12)
    else:
        summary()
