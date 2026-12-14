"""Experiment B: link sub-threshold detections across sectors, then test the link at a third epoch.

The daily scan only follows up single-sector detections with S/N >= 7, but every tile JSON keeps all detections
down to S/N ~5.5. A real object that sits at S/N 5.5-7 in two sectors is invisible to the scan; the same object
linked across the two sectors has combined S/N sqrt(sn1^2 + sn2^2) ~ 8-10.

Stage 1 (catalog only, no downloads): for every stored detection A that admits plausible orbits (followup.py
sampler), predict where those orbits fall at the epoch of every tile from a later sector; for each tile the cloud
lands on, Lambert-link A with every detection in it (link.py, chi2 < 4, same orbit priors). The control is the
same procedure with A's time-reversed control detections in place of its search detections: any link they
make is by construction false, so control links per control pair = the chance-link rate.

Stage 2 (pixels): see subthresh_force.py.

  .venv/bin/python src/subthresh.py stage1 [--workers 6]      -> results/subthresh/stage1.json
"""
import sys, os, json, glob, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SCAN = os.environ.get('SCAN_DIR', 'scan')
OUT = 'results/subthresh'
MIN_SN = 5.5
LINK_CHI2 = 4.0
NSUB = 200                 # plausible states propagated per detection for the tile prefilter
PAD = 3.0                  # px around a tile


def load_tiles():
    import link as L
    L.DMAX = 2500.0
    T = {}
    for fn in sorted(glob.glob(f'{SCAN}/tiles/*.json')):
        d = json.load(open(fn))
        T[d['key']] = dict(fn=fn, sector=d['sector'], jd=d['tref_btjd'] + 2457000.0,
                           S=L.Sector(fn, min_sn=MIN_SN, which='search'), C=L.Sector(fn, min_sn=MIN_SN, which='control'))
    return T


_T = None


def _init():
    global _T
    _T = load_tiles()


def work(job):
    """job = (tile key, 'search'|'control', det index). Returns pairs tried and links found against later tiles."""
    import link as L, followup as FU
    L.DMAX = 2500.0
    key, kind, i = job
    A = _T[key]; SA = A['S'] if kind == 'search' else A['C']; dA = SA.dets[i]
    st = FU.sample_states(dA, SA, dmax=2500.0)
    out = dict(key=key, kind=kind, i=i, sn=dA['sn'], n_states=int(len(st[0])), tried=0, links=[])
    if len(st[0]) < 20:
        return out
    rng = np.random.default_rng(i)
    k = rng.choice(len(st[0]), min(NSUB, len(st[0])), replace=False)
    sub = tuple(x[k] for x in st)
    pred = {}
    for kb, B in _T.items():
        if B['sector'] <= A['sector']:
            continue
        jd = round(B['jd'], 1)
        if jd not in pred:
            pred[jd] = FU.predict(sub, B['jd'])
        rd = pred[jd]
        x, y = B['S'].wcs.world_to_pixel_values(rd[:, 0], rd[:, 1])
        if not np.any((x > -PAD) & (x < 120 + PAD) & (y > -PAD) & (y < 80 + PAD)):
            continue
        for j, dB in enumerate(B['S'].dets):
            r = L.link_pair(dA, SA, dB, B['S'])
            out['tried'] += 1
            if r['chi2'] < LINK_CHI2:
                out['links'].append(dict(tileB=kb, j=j, snB=dB['sn'], chi2=r['chi2'],
                                         **{c: r.get(c) for c in ('D1', 'D2', 'a', 'e', 'i', 'q')}))
    return out


def stage1(workers):
    os.makedirs(OUT, exist_ok=True)
    T = load_tiles()
    jobs = [(k, kind, i) for k, t in T.items() for kind in ('search', 'control') for i in range((t['S'] if kind == 'search' else t['C']).dets.__len__())]
    print(f'{len(T)} tiles, {sum(j[1] == "search" for j in jobs)} search and {sum(j[1] == "control" for j in jobs)} control detections '
          f'(S/N >= {MIN_SN}, segment test passed)', flush=True)
    import multiprocessing as mp
    t0 = time.time(); res = []
    with mp.get_context('fork').Pool(workers, initializer=_init) as pool:
        for n, r in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
            res.append(r)
            if (n + 1) % 200 == 0:
                print(f'  {n + 1}/{len(jobs)} detections, {time.time() - t0:.0f} s', flush=True)
    json.dump(dict(min_sn=MIN_SN, link_chi2=LINK_CHI2, results=res), open(f'{OUT}/stage1.json', 'w'))
    summarize(res)


def summarize(res):
    for kind in ('search', 'control'):
        R = [r for r in res if r['kind'] == kind]
        tried = sum(r['tried'] for r in R); nl = sum(len(r['links']) for r in R)
        plaus = sum(r['n_states'] >= 20 for r in R)
        print(f'{kind:8s}: {len(R)} dets, {plaus} with plausible orbits, {tried} pairs tried, {nl} links '
              f'({nl / max(tried, 1):.4f} per pair)')
    for kind in ('search', 'control'):
        cs = sorted([np.hypot(r['sn'], l['snB']) for r in res if r['kind'] == kind for l in r['links']], reverse=True)
        print(f'{kind:8s} combined S/N of links, top 10: {[round(c, 1) for c in cs[:10]]}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage'); ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    if a.stage == 'stage1':
        stage1(a.workers)
    elif a.stage == 'summary':
        summarize(json.load(open(f'{OUT}/stage1.json'))['results'])
