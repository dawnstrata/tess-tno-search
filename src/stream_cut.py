"""Fetch a TESScut cutout and bin it to 3-h stacks *while it downloads*: nothing raw touches the disk.

TESScut returns an uncompressed (STORED) zip holding one FITS file whose PIXELS table is row-per-cadence,
so the HTTP stream can be parsed sequentially: zip local header -> primary header -> table header ->
NAXIS2 fixed-width rows (each row = one cadence: TIME, ..., FLUX, ..., QUALITY) -> APERTURE header (WCS).
Each good row (QUALITY == 0, finite) is added to its 3-h bin immediately, so memory is one bin's sum
(~0.1 MB) whatever the sector's cadence (30 min, 10 min or 200 s).

Binning matches pipeline.load_cutout + pipeline.bin_frames (bin edges anchored at the first good cadence,
bins with < 3 good frames dropped).

usage (test): python src/stream_cut.py <sector> <ra> <dec> [out.npz]
"""
import sys, struct, time, numpy as np, requests
from astropy.io import fits

API = 'https://mast.stsci.edu/tesscut/api/v0.1/astrocut'
BIN_HR = 3.0
MIN_PER_BIN = 3


class _Reader:
    def __init__(self, it):
        self.it, self.buf, self.n = it, bytearray(), 0

    def read(self, k):
        while len(self.buf) < k:
            chunk = next(self.it, None)
            if chunk is None:
                raise EOFError(f'stream ended ({self.n} bytes read, wanted {k} more)')
            self.buf += chunk
        out = bytes(self.buf[:k]); del self.buf[:k]; self.n += k
        return out


def _header(r):
    raw = b''
    while True:
        blk = r.read(2880); raw += blk
        if any(blk[i:i + 80].rstrip() == b'END' for i in range(0, 2880, 80)):
            return fits.Header.fromstring(raw.decode('ascii'))


def _datalen(h):
    n = abs(h.get('BITPIX', 8)) // 8 * int(np.prod([h.get(f'NAXIS{i}', 0) for i in range(1, h.get('NAXIS', 0) + 1)] or [0]))
    n += h.get('PCOUNT', 0) * (1 if h.get('NAXIS', 0) else 0)
    return n, (-n) % 2880


def fetch(sector, ra, dec, ny=80, nx=120, timeout=(30, 120), retries=3, verbose=True):
    """Return dict(t, flux, nb, nframes, hdr0, hdr2, bytes, seconds) of the 3-h binned cutout."""
    params = dict(ra=f'{ra:.6f}', dec=f'{dec:.6f}', y=ny, x=nx, units='px', sector=int(sector))
    for attempt in range(retries):
        try:
            return _fetch(params, timeout, verbose)
        except (requests.RequestException, EOFError) as e:
            if attempt == retries - 1:
                raise
            if verbose:
                print(f'  fetch retry {attempt + 1}: {e}', flush=True)
            time.sleep(30 * (attempt + 1))


def _fetch(params, timeout, verbose):
    t0 = time.time()
    with requests.get(API, params=params, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        r = _Reader(resp.iter_content(1 << 20))
        sig, ver, flag, meth, _, _, crc, cs, us, nl, el = struct.unpack('<IHHHHHIIIHH', r.read(30))
        if sig != 0x04034b50:
            raise EOFError('not a zip stream')
        if meth != 0:
            raise ValueError(f'zip member compressed (method {meth}); streaming parser expects STORED')
        r.read(nl + el)
        h0 = _header(r)
        n, pad = _datalen(h0); r.read(n + pad)
        h1 = _header(r)
        rowlen, nrow = h1['NAXIS1'], h1['NAXIS2']
        size = dict(L=1, B=1, I=2, J=4, K=8, E=4, D=8, A=1)
        offs, o, names = {}, 0, []
        for i in range(1, h1['TFIELDS'] + 1):
            fmt = h1[f'TFORM{i}'].strip(); rep = int(fmt[:-1] or 1)
            offs[h1[f'TTYPE{i}'].strip()] = (o, fmt); names.append(h1[f'TTYPE{i}'].strip())
            o += size[fmt[-1]] * rep
        assert o == rowlen, (o, rowlen)
        dims = tuple(int(v) for v in h1[f'TDIM{names.index("FLUX") + 1}'].strip('()').split(','))[::-1]
        npix = int(np.prod(dims))
        oT, oF, oQ = offs['TIME'][0], offs['FLUX'][0], offs['QUALITY'][0]
        bw = BIN_HR / 24
        tfirst = None; cur = None; s = None; st = 0.0; cnt = 0
        tb, fb, nb = [], [], []

        def close():
            if cur is not None and cnt >= MIN_PER_BIN:
                tb.append(st / cnt); fb.append((s / cnt).astype(np.float32)); nb.append(cnt)
        nframes = 0
        for _ in range(nrow):
            row = r.read(rowlen)
            t = struct.unpack_from('>d', row, oT)[0]
            q = struct.unpack_from('>i', row, oQ)[0]
            if q != 0 or not np.isfinite(t):
                continue
            f = np.frombuffer(row, '>f4', npix, oF)
            if not np.isfinite(f).all():
                continue
            nframes += 1
            if tfirst is None:
                tfirst = t
            k = int(np.floor((t - tfirst) / bw + 1e-9))
            if k != cur:
                close(); cur, s, st, cnt = k, np.zeros(npix), 0.0, 0
            s += f; st += t; cnt += 1
        close()
        r.read((-(rowlen * nrow + h1.get('PCOUNT', 0))) % 2880 + h1.get('PCOUNT', 0))
        h2 = _header(r)
        nbytes = r.n
    if verbose:
        print(f'  streamed {nbytes / 1e6:.0f} MB in {time.time() - t0:.0f} s: {nrow} cadences, {nframes} good -> {len(tb)} bins', flush=True)
    return dict(t=np.array(tb), flux=np.array(fb, np.float32).reshape((len(tb),) + dims), nb=np.array(nb),
                nframes=nframes, hdr0=h0, hdr2=h2, bytes=nbytes, seconds=time.time() - t0)


def save(d, out):
    np.savez_compressed(out, t=d['t'], flux=d['flux'], nb=d['nb'], nframes=d['nframes'],
                        hdr0=d['hdr0'].tostring(), hdr2=d['hdr2'].tostring(), src='tesscut-stream')


if __name__ == '__main__':
    sec, ra, dec = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    d = fetch(sec, ra, dec)
    print(d['flux'].shape, d['hdr0'].get('SECTOR'), d['hdr0'].get('CAMERA'), d['hdr0'].get('CCD'))
    if len(sys.argv) > 4:
        save(d, sys.argv[4])
