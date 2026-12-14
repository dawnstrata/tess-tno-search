"""Fraction of passing detections (search vs time-reversed control) with >= 1 bound, prior-passing orbit."""
import sys, json, numpy as np
sys.path.insert(0, 'src')
import link as L, followup as FU
L.DMAX = 2500
for fn in sys.argv[1:]:
    for which in ('search', 'control'):
        S = L.Sector(fn, which=which, min_sn=6.5)
        res = []
        for d in S.dets:
            n = len(FU.sample_states(d, S)[0])
            res.append((d['regime'], round(d['sn'], 1), n))
        print(fn.split('/')[-1], which, ' '.join(f'{r[0][0]}{r[1]}:{r[2]}' for r in res), flush=True)
