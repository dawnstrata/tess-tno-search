"""Export the daily scan's ledger as public, machine-readable tables in catalog/.

Run after any scan (scan.py's report() also calls it):  .venv/bin/python src/export_public.py

Writes
  catalog/searched_tiles.csv   one row per TESScut tile searched: where, when, cadence, rate grid, counts, footprint
  catalog/searched_tiles.reg   the same footprints as a DS9 region file (ICRS)
  catalog/candidates.csv       every candidate with S/N >= 7, its on-sky motion and what happened to it
  catalog/links.csv            cross-sector links and their third-sector / Pan-STARRS1 outcomes
  catalog/summary.json         totals, thresholds and the pipeline settings the tables depend on
  catalog/coverage.png         sky map of the searched tiles (ecliptic frame)
Columns are described in catalog/README.md. Times are BTJD = BJD - 2457000 (TDB) and MJD.
"""
import csv, glob, json, os, sys, time
import numpy as np

SCAN = os.environ.get('SCAN_DIR', 'scan')
OUT = os.environ.get('CATALOG_DIR', 'catalog')
PIX_ARCSEC = 21.0
SLOW, FAST = (0.15, 1.0), (1.0, 6.0)          # px/day, as in src/fastsearch.py
CAND_SN, MIN_STATES, LINK_CHI2, TRI_CHI2 = 7.0, 20, 4.0, 12.6
STORED_SN = 5.5                               # tile JSONs keep every detection above about this S/N

STATUS_MEANING = {
    'implausible': 'fewer than 20 of 40000 sampled (distance, radial velocity) states give a bound orbit with q>15 au, e<0.9, i<=60 deg',
    'unpredictable': 'plausible orbits exist, but no released TESS sector within ~3 yr lets <=3 tiles cover >=50% of the predicted positions',
    'known': 'matches a known solar-system object (SkyBoT, V<22.5, within 60 arcsec at the tile epoch)',
    'followup': 'follow-up tiles planned, not yet searched',
    'no_link': 'follow-up tiles searched; no detection there links to it (two-sector Lambert fit chi2<4)',
    'linked': 'linked to a detection in another sector; see links.csv for the third-sector / Pan-STARRS1 outcome',
    'dropped': 'removed from the follow-up queue by hand; reason in the notes column',
}


def cadence_s(sector):
    return 1800 if sector <= 26 else (600 if sector <= 55 else 200)


def btjd_to_mjd(t):
    return t + 2457000.0 - 2400000.5


def tile_wcs(d):
    from astropy.io import fits
    from astropy.wcs import WCS
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return WCS(fits.Header.fromstring(d['wcs_hdr']))


def ecliptic(ra, dec):
    from astropy.coordinates import SkyCoord, GeocentricTrueEcliptic
    import astropy.units as u
    e = SkyCoord(ra * u.deg, dec * u.deg).transform_to(GeocentricTrueEcliptic())
    return e.lon.deg, e.lat.deg


def sky_motion(w, det):
    """Sky rate (arcsec/hr) and position angle (deg E of N) of a detection's pixel-rate vector."""
    (r0, r1), (d0, d1) = w.pixel_to_world_values([det['x0'], det['x0'] + det['vx']], [det['y0'], det['y0'] + det['vy']])
    dra = (r1 - r0 + 180) % 360 - 180
    de, dn = dra * np.cos(np.radians(d0)) * 3600, (d1 - d0) * 3600   # arcsec per day
    return np.hypot(de, dn) / 24.0, np.degrees(np.arctan2(de, dn)) % 360


def write_csv(fn, rows, cols):
    with open(fn, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})


def main():
    os.makedirs(OUT, exist_ok=True)
    L = json.load(open(f'{SCAN}/ledger.json'))
    tiles, wcs = {}, {}
    for fn in sorted(glob.glob(f'{SCAN}/tiles/*.json')):
        d = json.load(open(fn)); tiles[d['key']] = d; wcs[d['key']] = tile_wcs(d)

    # ---------------------------------------------------------------- searched tiles
    rows, regs = [], ['# Region file format: DS9 version 4.1', 'global color=green', 'icrs']
    for key, d in tiles.items():
        w, t = wcs[key], d['tile']
        ny, nx = 80, 120
        cx, cy = [-0.5, nx - 0.5, nx - 0.5, -0.5], [-0.5, -0.5, ny - 0.5, ny - 0.5]
        cra, cdec = w.pixel_to_world_values(cx, cy)
        ra, dec = w.pixel_to_world_values(nx / 2 - 0.5, ny / 2 - 0.5)
        lon, lat = ecliptic(float(ra), float(dec))
        led = L['tiles'].get(key, {})
        why = d.get('why', led.get('why', ''))
        purpose = 'field' if why.startswith('field') else ('followup' if 'followup' in why else ('third_sector' if 'third' in why else why))
        r = dict(tile_id=key, sector=d['sector'], camera=d['cam'], ccd=d['ccd'], col_center=round(t['col'], 1), row_center=round(t['row'], 1),
                 ra_center=float(ra), dec_center=float(dec), ecl_lon=float(lon), ecl_lat=float(lat), width_px=nx, height_px=ny,
                 purpose=purpose, reason=why, tref_btjd=d['tref_btjd'], tref_mjd=btjd_to_mjd(d['tref_btjd']),
                 cadence_s=cadence_s(d['sector']), n_frames=d.get('nframes'), n_bins_3h=d['nbins'], span_days=d['nbins'] * 0.125,
                 slow_rate_px_day=f'{SLOW[0]}-{SLOW[1]}', fast_rate_px_day=f'{FAST[0]}-{FAST[1]}',
                 slow_rate_arcsec_hr=f'{SLOW[0] * PIX_ARCSEC / 24:.3f}-{SLOW[1] * PIX_ARCSEC / 24:.3f}',
                 fast_rate_arcsec_hr=f'{FAST[0] * PIX_ARCSEC / 24:.3f}-{FAST[1] * PIX_ARCSEC / 24:.3f}',
                 reflex_px_day_50au=d.get('reflex_rate_50au'),
                 dist_fast_au=f"{d['reflex_rate_50au'] * 50 / FAST[1]:.0f}-{d['reflex_rate_50au'] * 50 / FAST[0]:.0f}" if d.get('reflex_rate_50au') else '',
                 dist_slow_au=f"{d['reflex_rate_50au'] * 50 / SLOW[1]:.0f}-{d['reflex_rate_50au'] * 50 / SLOW[0]:.0f}" if d.get('reflex_rate_50au') else '',
                 fast_searched=int('fast' in d['regimes'] and d['regimes']['fast'].get('n_fine', 0) > 0),
                 n_det_stored=d['n_search'], n_det_pass=d['n_search_pass'], n_ctrl_stored=d['n_control'], n_ctrl_pass=d['n_control_pass'],
                 n_cand_sn7=sum(x['sn'] >= CAND_SN for x in d['search']), max_sn=max([x['sn'] for x in d['search']] or [0.0]),
                 max_sn_control=max([x['sn'] for x in d['control']] or [0.0]), mb_streamed=d['mb_streamed'],
                 date_searched=d.get('date', led.get('date')))
        for k in range(4):
            r[f'ra_c{k + 1}'], r[f'dec_c{k + 1}'] = float(cra[k]), float(cdec[k])
        rows.append(r)
        regs.append('polygon(' + ','.join(f'{a:.5f},{b:.5f}' for a, b in zip(cra, cdec)) + f') # text={{{key}}}')
    tcols = ['tile_id', 'sector', 'camera', 'ccd', 'col_center', 'row_center', 'ra_center', 'dec_center', 'ecl_lon', 'ecl_lat',
             'ra_c1', 'dec_c1', 'ra_c2', 'dec_c2', 'ra_c3', 'dec_c3', 'ra_c4', 'dec_c4', 'width_px', 'height_px', 'purpose', 'reason',
             'tref_btjd', 'tref_mjd', 'cadence_s', 'n_frames', 'n_bins_3h', 'span_days', 'slow_rate_px_day', 'fast_rate_px_day',
             'slow_rate_arcsec_hr', 'fast_rate_arcsec_hr', 'reflex_px_day_50au', 'dist_fast_au', 'dist_slow_au', 'fast_searched', 'n_det_stored', 'n_det_pass', 'n_ctrl_stored', 'n_ctrl_pass',
             'n_cand_sn7', 'max_sn', 'max_sn_control', 'mb_streamed', 'date_searched']
    write_csv(f'{OUT}/searched_tiles.csv', rows, tcols)
    open(f'{OUT}/searched_tiles.reg', 'w').write('\n'.join(regs) + '\n')

    # ---------------------------------------------------------------- candidates
    links_by_cand = {}
    for l in L['links']:
        links_by_cand.setdefault(l['cand'], []).append(l)
    crows = []
    for c in L['candidates']:
        det, d = c['det'], tiles.get(c['tile'])
        rate, pa = sky_motion(wcs[c['tile']], det) if d else (np.nan, np.nan)
        lk = c.get('link') or {}
        fu = c.get('followup') or []
        known = c.get('known') or {}
        note = c.get('why', '')
        final = c['status']
        if final == 'linked':
            ext = [l.get('ext', {}) for l in links_by_cand.get(c['id'], []) if 'ext' in l]
            if ext and all(e.get('result') is not None and not e['result'].get('triplets') for e in ext):
                final, note = 'no_link', 'two-sector link failed the third-sector test (no chain chi2<12.6)'
        crows.append(dict(cand_id=c['id'], tile_id=c['tile'], sector=d['sector'] if d else '', regime=det['regime'], sn=det['sn'],
                          ra=det['ra'], dec=det['dec'], epoch_btjd=d['tref_btjd'] if d else '', epoch_mjd=btjd_to_mjd(d['tref_btjd']) if d else '',
                          x_px=det['x0'], y_px=det['y0'], vx_px_day=det['vx'], vy_px_day=det['vy'], rate_arcsec_hr=rate, pa_deg=pa,
                          n_plausible_states=c.get('n_states'), dist_min_au=(c.get('D_range') or [None, None])[0],
                          dist_max_au=(c.get('D_range') or [None, None])[1], status=c['status'], final_status=final,
                          known_name=known.get('name', ''), known_type=known.get('type', ''), known_V=known.get('V', ''),
                          known_sep_arcsec=known.get('sep', ''), n_followup_tiles=len(fu),
                          followup_sectors=' '.join(sorted({str(t['sector']) for t in fu}, key=int)),
                          n_link_pairs=lk.get('n_pairs', ''), n_links=len(lk['links']) if lk else '',
                          n_control_pairs=lk.get('n_ctrl_pairs', ''), n_control_links=lk.get('ctrl_links', ''),
                          date_found=c.get('date'), notes=note))
    ccols = list(crows[0].keys()) if crows else []
    write_csv(f'{OUT}/candidates.csv', crows, ccols)

    # ---------------------------------------------------------------- links
    lrows = []
    for l in L['links']:
        e, o = l.get('ext') or {}, l.get('orbit') or {}
        res = e.get('result') or {}
        lrows.append(dict(link_id=l['id'], cand_id=l['cand'], n_sectors=len(l['keys']),
                          tiles=' '.join(os.path.basename(k[0])[:-5] for k in l['keys']), chi2=l['chi2'],
                          a_au=o.get('a'), e=o.get('e'), i_deg=o.get('i'), q_au=o.get('q'),
                          third_sector=e.get('sector', ''), third_sector_tiles=len(e.get('tiles', [])) if e.get('ok') else '',
                          third_sector_chains=res.get('n_chains', ''), third_sector_pass=len(res.get('triplets', [])) if res else '',
                          third_sector_control_chains=res.get('n_ctrl_chains', ''), third_sector_control_pass=res.get('ctrl_pass', ''),
                          ps1_nights=(l.get('ps1') or {}).get('nights', ''), outcome=(
                              'failed third sector' if res and not res.get('triplets') else
                              ('pending' if not res else 'passed third sector'))))
    write_csv(f'{OUT}/links.csv', lrows, ['link_id', 'cand_id', 'n_sectors', 'tiles', 'chi2', 'a_au', 'e', 'i_deg', 'q_au', 'third_sector',
                                          'third_sector_tiles', 'third_sector_chains', 'third_sector_pass', 'third_sector_control_chains',
                                          'third_sector_control_pass', 'ps1_nights', 'outcome'])

    # ---------------------------------------------------------------- summary + map
    st = {}
    for r in crows:
        st[r['final_status']] = st.get(r['final_status'], 0) + 1
    summary = dict(
        generated=time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), n_tiles=len(rows),
        n_field_tiles=sum(r['purpose'] == 'field' for r in rows), n_followup_tiles=sum(r['purpose'] != 'field' for r in rows),
        sectors=sorted({r['sector'] for r in rows}), area_deg2_approx=round(len(rows) * 120 * 80 * (PIX_ARCSEC / 3600) ** 2, 2),
        n_candidates=len(crows), candidates_by_final_status=st, n_links=len(lrows),
        n_confirmed_new_objects=0,
        thresholds=dict(candidate_sn=CAND_SN, stored_detection_sn=STORED_SN, min_plausible_states=MIN_STATES,
                        two_sector_link_chi2=LINK_CHI2, three_sector_chi2=TRI_CHI2, known_match_arcsec=60, known_match_vmax=22.5),
        rate_grid_px_day=dict(slow=SLOW, fast=FAST), pixel_arcsec=PIX_ARCSEC, time_binning_hours=3,
        depth_note='Depth was measured by injection-recovery in the validation pilot only: 50% recovery at V=21.33 '
                   '(S/N>=7 plus segment test) in a Sector 19 field at b~+3 deg. Per-tile depth is not yet measured.',
        status_meaning=STATUS_MEANING)
    json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)

    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.2))
    lon = np.array([r['ecl_lon'] for r in rows]); lat = np.array([r['ecl_lat'] for r in rows])
    fld = np.array([r['purpose'] == 'field' for r in rows])
    ax.scatter(lon[fld], lat[fld], s=14, marker='s', color='#2a6fdb', label=f'searched field ({fld.sum()})')
    ax.scatter(lon[~fld], lat[~fld], s=14, marker='s', color='#e07b00', label=f'follow-up tile ({(~fld).sum()})')
    ax.axhline(0, color='0.6', lw=0.8)
    ax.set(xlim=(360, 0), ylim=(-40, 40), xlabel='ecliptic longitude (deg)', ylabel='ecliptic latitude (deg)',
           title=f'TESS TNO scan: {len(rows)} tiles searched, {len(crows)} candidates, 0 confirmed new objects')
    ax.legend(loc='lower left', frameon=False); fig.tight_layout(); fig.savefig(f'{OUT}/coverage.png', dpi=130)
    print(f'exported {len(rows)} tiles, {len(crows)} candidates, {len(lrows)} links -> {OUT}/')


if __name__ == '__main__':
    sys.exit(main())
