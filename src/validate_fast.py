"""Re-run earlier full-grid searches with the fast scan search and compare detections.
usage: python src/validate_fast.py results/<old>.json [...]   -> results/fast_<old>.json"""
import sys, json, os, time, numpy as np
sys.path.insert(0, 'src')
import pipeline as P, fastsearch as F
for fn in sys.argv[1:]:
    old = json.load(open(fn))
    t, flux, wcs, hdr = P.load_cutout(old['file'])
    t0 = time.time()
    new = F.search_tile(t, flux, wcs, hdr, path_for_cache=old['file'])
    new['file'] = old['file']
    print(f'{fn}: old {old["runtime_s"]} s, new {time.time() - t0:.0f} s', flush=True)
    for d in [d for d in old['search'] if d['sn'] >= 6.5 and d['seg_ok']][:8]:
        m = [n for n in new['search'] if abs(n['x0'] - d['x0']) <= 2 and abs(n['y0'] - d['y0']) <= 2
             and np.hypot(n['vx'] - d['vx'], n['vy'] - d['vy']) < 0.15]
        print(f"  old S/N {d['sn']:.1f} ({d['x0']},{d['y0']}) v=({d['vx']:.2f},{d['vy']:.2f}) -> "
              + (f"new S/N {m[0]['sn']:.1f} seg_ok={m[0]['seg_ok']}" if m else 'MISSING'), flush=True)
    print('  old n_search/control >=6.5 pass:', sum(d['sn'] >= 6.5 and d['seg_ok'] for d in old['search']),
          sum(d['sn'] >= 6.5 and d['seg_ok'] for d in old['control']),
          ' new fast:', sum(d['sn'] >= 6.5 and d['seg_ok'] for d in new['search'] if d['regime'] == 'fast'),
          sum(d['sn'] >= 6.5 and d['seg_ok'] for d in new['control'] if d['regime'] == 'fast'),
          ' new slow:', sum(d['sn'] >= 6.5 and d['seg_ok'] for d in new['search'] if d['regime'] == 'slow'),
          sum(d['sn'] >= 6.5 and d['seg_ok'] for d in new['control'] if d['regime'] == 'slow'), flush=True)
    json.dump(new, open(os.path.join('results', 'fast_' + os.path.basename(fn)), 'w'), indent=1)
