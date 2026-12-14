"""Replace raw TESScut cutouts by their 3-h binned stacks (data/binned/*.npz, ~7 MB each).
usage: python src/shrink.py [--delete] data/<cutout>.fits [...]
Every downstream step (Gaia model, stacking, vetting, local S/N, linking) works on the bins. Without --delete the
raw file is kept; with it, the raw file is removed only after the .npz reloads bit-identically.
Not reversible except by re-downloading from TESScut (injection tests then inject into 3-h bins instead of frames)."""
import sys, os, numpy as np
sys.path.insert(0, 'src'); import pipeline as P
from astropy.io import fits
delete = '--delete' in sys.argv
for f in [a for a in sys.argv[1:] if a.endswith('.fits')]:
    t, flux, wcs, hdr = P.load_cutout(f)
    tb, fb, nb = P.bin_frames(t, flux)
    out = P.binned_path(f); os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, t=tb, flux=fb, nb=nb, nframes=len(t), hdr0=hdr.tostring(), hdr2=fits.getheader(f, 2).tostring(), src=os.path.basename(f))
    z = np.load(out); ok = np.array_equal(z['t'], tb) and np.array_equal(z['flux'], fb)
    msg = f'{f}: {os.path.getsize(f) / 1e6:.0f} MB -> {os.path.getsize(out) / 1e6:.1f} MB ({len(t)} frames -> {len(tb)} bins), verified={ok}'
    if delete and ok:
        os.remove(f); msg += ', raw deleted'
    print(msg, flush=True)
