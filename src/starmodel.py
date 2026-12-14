"""Gaia DR3 forward model of the static star field, after TGLC (Han & Brandt 2023; tglc 0.8.1
effective_psf.get_psf / fit_psf), re-implemented for rectangular cutouts and without numba.

Each image I(x,y) is modelled as
    I = sum_i  f_i * ePSF(x - x_i, y - y_i)  +  b0 + bx*x + by*y
where x_i, y_i are Gaia positions (proper motion propagated to the sector epoch) mapped through the
cutout WCS, f_i are fixed Gaia-predicted TESS flux ratios, and the ePSF is a free, bilinearly
interpolated grid oversampled by `factor` and shared by all stars. One linear least-squares fit per
image (3-h bins, as Han et al. 2026b do), weighted by |I|^-power as in TGLC, with TGLC's edge
compression prior on the ePSF wings. Residual = data - model.
"""
import os, json, numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr


def tess_mag_from_gaia(g, bp, rp):
    """Stassun et al. 2019 (TIC-8) G -> T, as used in tglc; T = G - 0.43 without colour."""
    d = bp - rp
    t = g - 0.00522555 * d ** 3 + 0.0891337 * d ** 2 - 0.633923 * d + 0.0324473
    return np.where(np.isfinite(t), t, g - 0.430)


def query_gaia(wcs, H, W, cache, halo=6, gmax=20.0):
    """All Gaia DR3 sources with G < gmax in the cutout footprint plus a halo (cached to JSON)."""
    if cache and os.path.exists(cache):
        return {k: np.array(v, float) for k, v in json.load(open(cache)).items()}
    # Gaia DR3 (I/355/gaiadr3; positions at epoch 2016.0).
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    ra0, dec0 = wcs.pixel_to_world_values(W / 2, H / 2)
    xs = np.array([-halo, W + halo, W + halo, -halo]); ys = np.array([-halo, -halo, H + halo, H + halo])
    rc, dc = wcs.pixel_to_world_values(xs, ys)
    c0 = SkyCoord(float(ra0) * u.deg, float(dec0) * u.deg)
    rad = c0.separation(SkyCoord(np.asarray(rc) * u.deg, np.asarray(dc) * u.deg)).max()
    # Several services serve the same Gaia DR3 table and each has failed at some point (CDS + ESA down 2026-12-09,
    # the CfA mirror's database 2026-12-10, CfA + CDS + ESA all at once 2026-12-14, when GAVO's copy still worked). Try each in turn,
    # accept only a reply that parses as the table, and retry the whole set with backoff before giving up.
    import requests, time as _t
    cols = 'RA_ICRS,DE_ICRS,pmRA,pmDE,Gmag,BPmag,RPmag'
    params = {'-source': 'I/355/gaiadr3', '-c': f'{float(ra0):.6f} {float(dec0):+.6f}', '-c.rd': f'{rad.deg:.5f}',
              '-out': cols, 'Gmag': f'<{gmax}', '-out.max': 'unlimited'}
    q = lambda table: ('SELECT ra, dec, pmra, pmdec, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag FROM ' + table +
                       f" WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {float(ra0):.6f}, {float(dec0):.6f}, {rad.deg:.5f}))"
                       f' AND phot_g_mean_mag < {gmax}')

    def vizier(url):
        txt = requests.get(url, params=params, timeout=(20, 90)).text
        lines = [l for l in txt.splitlines() if l and not l.startswith('#')]
        hdr = lines[0].split('\t') if lines else []
        if 'RA_ICRS' not in hdr:
            raise ValueError(f'no Gaia table in reply: {txt[:80]!r}')
        data = [l.split('\t') for l in lines[3:] if l.count('\t') == len(hdr) - 1]
        m = lambda c: np.array([float(r[hdr.index(c)]) if r[hdr.index(c)].strip() else np.nan for r in data])
        return dict(ra=m('RA_ICRS'), dec=m('DE_ICRS'), pmra=m('pmRA'), pmdec=m('pmDE'),
                    phot_g_mean_mag=m('Gmag'), phot_bp_mean_mag=m('BPmag'), phot_rp_mean_mag=m('RPmag'))

    def tap(url, table):
        r = requests.post(url, timeout=(20, 300), data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=q(table)))
        r.raise_for_status()
        rows = [l.split(',') for l in r.text.strip().splitlines()]
        if not rows or rows[0][:2] != ['ra', 'dec']:
            raise ValueError(f'no Gaia table in reply: {r.text[:80]!r}')
        hdr, data = rows[0], rows[1:]
        return {c: np.array([float(x[j]) if x[j].strip() else np.nan for x in data]) for j, c in enumerate(hdr)}

    sources = [lambda: vizier('https://vizier.cfa.harvard.edu/viz-bin/asu-tsv'),
               lambda: tap('https://dc.g-vo.org/tap/sync', 'gaia.dr3lite'),          # GAVO (Heidelberg): full DR3, these columns
               lambda: tap('https://gea.esac.esa.int/tap-server/tap/sync', 'gaiadr3.gaia_source'),
               lambda: vizier('https://vizier.cds.unistra.fr/viz-bin/asu-tsv')]
    errs = []
    for attempt in range(3):
        for src in sources:
            try:
                out = src(); break
            except (requests.RequestException, ValueError, IndexError) as e:
                errs.append(repr(e)[:120])
        else:
            _t.sleep(30 * (attempt + 1)); continue
        break
    else:
        raise RuntimeError('Gaia query failed on every service: ' + ' | '.join(errs[-3:]))
    x, y = wcs.world_to_pixel_values(out['ra'], out['dec'])
    keep = (np.asarray(x) > -halo) & (np.asarray(x) < W + halo) & (np.asarray(y) > -halo) & (np.asarray(y) < H + halo)
    out = {k: v[keep] for k, v in out.items()}
    if cache:
        json.dump({k: v.tolist() for k, v in out.items()}, open(cache, 'w'))
    return out


def star_positions(gaia, wcs, epoch_yr, ref_epoch=2016.0):
    dt = epoch_yr - ref_epoch
    pmra = np.nan_to_num(gaia['pmra']); pmdec = np.nan_to_num(gaia['pmdec'])
    dec = gaia['dec'] + pmdec * dt / 3.6e6
    ra = gaia['ra'] + pmra * dt / 3.6e6 / np.cos(np.radians(dec))
    x, y = wcs.world_to_pixel_values(ra, dec)
    tmag = tess_mag_from_gaia(gaia['phot_g_mean_mag'], gaia['phot_bp_mean_mag'], gaia['phot_rp_mean_mag'])
    return np.asarray(x), np.asarray(y), tmag


def design_matrix(x, y, tmag, H, W, factor=2, psf_size=11, edge_compression=1e-4):
    """Sparse A (H*W [+ prior rows] x over^2 + 3). Column block 1: ePSF grid nodes; last 3: background."""
    half = psf_size // 2
    over = psf_size * factor + 1
    flux = 10 ** (-0.4 * tmag); flux = flux / np.nanmax(flux)
    rows, cols, vals = [], [], []
    for i in range(len(x)):
        if not (np.isfinite(x[i]) and np.isfinite(y[i])):
            continue
        xr, yr = int(round(x[i])), int(round(y[i]))
        px = np.arange(max(xr - half, 0), min(xr + half + 1, W))
        py = np.arange(max(yr - half, 0), min(yr + half + 1, H))
        if len(px) == 0 or len(py) == 0:
            continue
        cx = (px - x[i]) * factor + over // 2
        cy = (py - y[i]) * factor + over // 2
        nx = np.floor(cx).astype(int); ny = np.floor(cy).astype(int)
        fx = cx - nx; fy = cy - ny
        ok_x = (nx >= 0) & (nx < over - 1); ok_y = (ny >= 0) & (ny < over - 1)
        px, nx, fx = px[ok_x], nx[ok_x], fx[ok_x]
        py, ny, fy = py[ok_y], ny[ok_y], fy[ok_y]
        PX, PY = np.meshgrid(px, py); NX, NY = np.meshgrid(nx, ny); FX, FY = np.meshgrid(fx, fy)
        pix = (PY * W + PX).ravel(); node = (NY * over + NX).ravel(); FX = FX.ravel(); FY = FY.ravel()
        for dn, w in ((0, (1 - FX) * (1 - FY)), (1, FX * (1 - FY)), (over, (1 - FX) * FY), (over + 1, FX * FY)):
            rows.append(pix); cols.append(node + dn); vals.append(flux[i] * w)
    yy, xx = np.mgrid[0:H, 0:W]
    pix = np.arange(H * W)
    nb = over * over
    for k, v in enumerate([np.ones(H * W), (xx - W / 2).ravel() / W, (yy - H / 2).ravel() / H]):
        rows.append(pix); cols.append(np.full(H * W, nb + k)); vals.append(v)
    A = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(H * W, nb + 3))
    # TGLC edge-compression prior: drive the ePSF wings toward zero
    c = np.arange(over) - over // 2
    X, Y = np.meshgrid(c, c)
    d = (1 - np.exp(-0.5 * (X ** 4 + Y ** 4) / psf_size ** 4)) * edge_compression
    prior = sparse.hstack([sparse.diags(d.ravel()), sparse.csr_matrix((nb, 3))]).tocsr()
    return A, prior, over


def fit_and_subtract(images, A, prior, power=0.8, sat=80000.0):
    """Per-image weighted LSQ for ePSF+background; returns residual cube and fitted ePSFs."""
    T, H, W = images.shape
    from scipy.linalg import lstsq as dlstsq
    res = np.empty_like(images); psfs = []
    Ad = A.toarray(); Pd = prior.toarray()
    for k in range(T):
        b = images[k].ravel().astype(float)
        use = np.isfinite(b) & (b < sat)
        use &= b > 0.8 * np.median(b[use])                    # as tglc.fit_psf
        s = np.abs(b[use]) ** power
        M = np.vstack([Ad[use] / s[:, None], Pd])
        rhs = np.concatenate([b[use] / s, np.zeros(Pd.shape[0])])
        sol = dlstsq(M, rhs, lapack_driver='gelsy', check_finite=False)[0]   # as tglc
        model = Ad @ sol
        res[k] = (b - model).reshape(H, W)
        psfs.append(sol[:-3])
    return res.astype(np.float32), np.array(psfs)
