"""Find the orbit-consistent subset of PS1 transients inside a TESS posterior (Hough-style, then orbit fit).

Each posterior sample s has coordinates (z_s, w_s): its standardised along- and cross-track offsets at a
reference epoch. On every PS1 night the predicted sky position is fitted as a quadratic in (z, w) over the
samples (residual RMS reported). Each transient on a night is inverted to the (z, w) its orbit would need;
detections of one real object pile up at one (z, w) across nights, random transients scatter. Clusters on
>= 3 nights are then fitted with TESS + PS1 (fit_orbit.py) and used to predict every other night.
usage: python src/ps1_link.py <name> <posterior key>
"""
import sys, json, pickle, numpy as np
sys.path.insert(0, 'src'); import archival as A, fit_orbit as F
from scipy.spatial import cKDTree
from scipy.optimize import least_squares

SCR = None
if '--scramble' in sys.argv:
    k = sys.argv.index('--scramble'); SCR = int(sys.argv[k + 1]); del sys.argv[k:k + 2]
POST, OUT = 'results/posterior_tess.pkl', 'results'
for flag in ('--post', '--outdir'):
    if flag in sys.argv:
        k = sys.argv.index(flag); v = sys.argv[k + 1]; del sys.argv[k:k + 2]
        if flag == '--post': POST = v
        else: OUT = v
name, key = sys.argv[1], sys.argv[2]
post = pickle.load(open(POST, 'rb'))[key]
states = post['states']; d = json.load(open(f'{OUT}/ps1_{name}.json'))
nights, cand = d['nights'], d['candidates']
tn = np.array(nights) + 0.8
C = A.cloud(states, tn + 2400000.5)                                   # (S, N, 3)
C2 = A.cloud(states, tn + 0.1 + 2400000.5)
# 4-D linear-Gaussian model of the posterior: offsets on all nights = A c, c ~ N(0, I) (SVD of the samples;
# 4 components reproduce every night to <~1.4").
ra0, dec0 = C[:, :, 0].mean(0), C[:, :, 1].mean(0); cd = np.cos(np.radians(dec0)); N = len(nights)
M = np.hstack([(C[:, :, 0] - ra0) * cd * 3600, (C[:, :, 1] - dec0) * 3600])
U, Sv, Vt = np.linalg.svd(M, full_matrices=False); K = 4
AM = Vt[:K].T * Sv[:K] / np.sqrt(len(M))                                # (2N, K)
resid = M - (U[:, :K] * np.sqrt(len(M))) @ AM.T
print(f'{name}: {len(states)} samples, {N} nights; 4-component model residual max {np.sqrt((resid ** 2).mean(0)).max():.2f}"')
rate = np.stack([((C2[:, :, 0] - C[:, :, 0]) * cd * 3600).mean(0), ((C2[:, :, 1] - C[:, :, 1]) * 3600).mean(0)], 1) / 0.1
kidx = {n: k for k, n in enumerate(nights)}
nk = np.array([kidx[c['night']] for c in cand])
off = np.array([[(c['ra'] - ra0[k]) * cd[k] * 3600 - rate[k, 0] * (c['mjd'] - tn[k]),
                 (c['dec'] - dec0[k]) * 3600 - rate[k, 1] * (c['mjd'] - tn[k])] for c, k in zip(cand, nk)])
if SCR is not None:      # control: keep each transient's offset from the track, move it to a random other night
    rng = np.random.default_rng(SCR); nk = rng.permutation(nk)
    cand = [dict(c, night=nights[k], mjd=float(tn[k]), ra=float(ra0[k] + o[0] / 3600 / cd[k]), dec=float(dec0[k] + o[1] / 3600))
            for c, k, o in zip(cand, nk, off)]
    off = np.array([[(c['ra'] - ra0[k]) * cd[k] * 3600, (c['dec'] - dec0[k]) * 3600] for c, k in zip(cand, nk)])
Ar = np.stack([AM[nk], AM[N + nk]], 1)                                    # (n_cand, 2, K)
SIG = 1.5                                                               # model (1.4") + PS1 astrometry
def update(c, P, Ai, y):
    S = Ai @ P @ Ai.T + SIG ** 2 * np.eye(2); G = P @ Ai.T @ np.linalg.inv(S)
    return c + G @ (y - Ai @ c), P - G @ Ai @ P
def d2_all(c, P):
    mu = Ar @ c; Sc = np.einsum('nik,kl,njl->nij', Ar, P, Ar) + SIG ** 2 * np.eye(2)
    r = off - mu; inv = np.linalg.inv(Sc)
    return np.einsum('ni,nij,nj->n', r, inv, r)
prior_d2 = np.einsum('ni,nij,nj->n', off, np.linalg.inv(np.einsum('nik,njk->nij', Ar, Ar) + SIG ** 2 * np.eye(2)), off)
seeds = np.where(prior_d2 < 16)[0]
print(f'{len(cand)} candidates, {len(seeds)} within 4 sigma of the prior')
results = []
for i in seeds:
    c, P = update(np.zeros(K), np.eye(K), Ar[i], off[i]); members = [i]; used = {nk[i]}
    while True:
        d2 = d2_all(c, P); d2[[j for j in range(len(cand)) if False]] = np.inf
        d2[np.isin(nk, list(used))] = np.inf
        j = int(np.argmin(d2))
        if d2[j] > 9:
            break
        c, P = update(c, P, Ar[j], off[j]); members.append(j); used.add(nk[j])
    if len(used) >= 3:
        results.append((len(used), tuple(sorted(members))))
uniq = sorted(set(results), key=lambda r: -r[0])
print('top greedy chains by number of distinct nights:', [r[0] for r in uniq[:15]])
clusters = [list(r[1]) for r in uniq[:6]]
pts = [(None, None, cand[j]['night'], cand[j]) for j in range(len(cand))]
P = np.zeros((len(cand), 2))
# verify each cluster with a full orbit fit to TESS + its PS1 positions
dets, secs = A.load_link(post['keys'] if 'keys' in post else {'19521': [('s19_chaos_gaiaM', 0), ('s45_chaos_gaiaM', 1), ('s73_chaos_gaiaM', 0)],
                          '84922': [('s19_vs2_gaiaM', 0), ('s73_vs2_gaiaM', 0)],
                          'tno2': [('tno2_s19_381_1739', 0), ('tno2_s59', 0), ('tno2_s73', 1)]}[key])
out = []
for nb in clusters:
    obs = [dict(jd=pts[j][3]['mjd'] + 2400000.5, ra=pts[j][3]['ra'], dec=pts[j][3]['dec'], sig=0.15, objID=pts[j][3]['objID'], night=pts[j][2]) for j in nb]
    Aj = np.vstack([Ar[j] for j in nb]); yj = np.concatenate([off[j] for j in nb])
    cj = np.linalg.lstsq(np.vstack([Aj, np.eye(K) * SIG]), np.concatenate([yj, np.zeros(K)]), rcond=None)[0]
    st0 = states[int(np.argmin(np.linalg.norm(U[:, :K] * np.sqrt(len(M)) - cj, axis=1)))]
    for it in range(3):                                                  # fit, drop >2" outliers, refit
        f = F.fit(dets, secs, obs, st0, floor=0.5)
        res = np.hypot(*f['resid_ground'].T)
        keep = res < 2.0
        if keep.all():
            break
        obs = [o for o, k in zip(obs, keep) if k]; st0 = f['state']
        if len(obs) < 3:
            break
    # grow: every candidate within 1" of the fitted orbit joins, refit; final score = nights within 0.7"
    def seps(st):
        pa = np.array([A.radec_at(st, t + 2400000.5)[0][:2] for t in tn]); pb = np.array([A.radec_at(st, t + 0.1 + 2400000.5)[0][:2] for t in tn])
        out_ = np.empty(len(cand))
        for i_, c in enumerate(cand):
            k = kidx[c['night']]; dt = c['mjd'] - tn[k]
            ra = pa[k, 0] + (pb[k, 0] - pa[k, 0]) * dt / 0.1; dec = pa[k, 1] + (pb[k, 1] - pa[k, 1]) * dt / 0.1
            out_[i_] = np.hypot((c['ra'] - ra) * np.cos(np.radians(dec)), c['dec'] - dec) * 3600
        return out_
    for it in range(2):
        sp = seps(f['state'])
        obs = [dict(jd=cand[j]['mjd'] + 2400000.5, ra=cand[j]['ra'], dec=cand[j]['dec'], sig=0.15, objID=cand[j]['objID'],
                    night=cand[j]['night']) for j in np.where(sp < 1.0)[0]]
        if len(obs) < 2:
            break
        f = F.fit(dets, secs, obs, f['state'], floor=0.5)
    sp = seps(f['state']); m = sp < 0.7
    nn = len({cand[j]['night'] for j in np.where(m)[0]})
    rms = np.sqrt(np.mean(sp[m] ** 2)) if m.any() else np.nan
    print(f"  cluster -> {m.sum()} detections on {nn} nights within 0.7\" (rms {rms:.2f}\"), chi2_TESS {f['chi2_tess']:.1f}  "
          f"a {f['a']:.2f} e {f['e']:.3f} i {f['i']:.2f} q {f['q']:.2f}")
    out.append(dict(nights=nn, ndet=int(m.sum()), rms=rms, obs=obs, fit={k: v for k, v in f.items() if k not in ('state', 'resid_ground')},
                    state=[list(f['state'][0]), list(f['state'][1]), f['state'][2]]))
json.dump(out, open(f'{OUT}/ps1_{name}_clusters' + (f'_scr{SCR}' if SCR is not None else '') + '.json', 'w'), default=float, indent=1)
