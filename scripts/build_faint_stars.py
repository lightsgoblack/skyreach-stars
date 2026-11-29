#!/usr/bin/env python3
"""Build the streamed faint star layer (V 16 to about 20, roughly a billion stars) from ATLAS-REFCAT2.

Source: ATLAS-REFCAT2, The ATLAS All-Sky Stellar Reference Catalog (Tonry et al. 2018, ApJ 867, 105;
MAST HLSP, DOI 10.17909/t9-2p3r-7651), licensed CC BY 4.0 by MAST: free to redistribute and adapt, commercial
use included, with credit. Positions and proper motions are Gaia DR2 (ICRS, epoch 2015.5), magnitudes Gaia
G, BP, RP plus Pan-STARRS griz. The original release is five bzip2 tar files by magnitude slice:
  https://archive.stsci.edu/hlsps/atlas-refcat2/orig/hlsp_atlas-refcat2_atlas_ccd_{00-m-16,16-m-17,17-m-18,18-m-19,19-m-20}_multi_v1_cat.tbz
Each holds one CSV per square degree ("084+56.rc2"), integer units: RA and Dec in 1e-8 degree, magnitudes in
millimag (columns per the HLSP readme and refcat.man).

Only stars fainter than the UCAC4 chart layers (V above 16, `--vmin`) are kept, so the layers never double up.
V comes from Gaia G and BP-RP with the Gaia DR2 transformation (Evans et al. 2018, table A2):
  G - V = -0.01760 - 0.006860 (BP-RP) - 0.1732 (BP-RP)^2
falling back to Pan-STARRS g and r (V = r + 0.006 + 0.474 (g - r), Tonry et al. 2012) when BP or RP is missing.

Two stages, so the 49 GB download never has to sit on disk:
  stage 1, once per slice:
    curl -s <slice url> | lbzip2 -d | python3 -I scripts/build_faint_stars.py bin --work DIR
    reads the tar stream from stdin and appends each star to DIR/band_<nn>.raw (12 bytes: UInt32 RA and Int32
    Dec in 1e-7 degree, UInt16 V in millimag, Int16 BP-RP in millimag, 32767 when unknown).
  stage 2:
    python3 -I scripts/build_faint_stars.py encode --work DIR --out OUTDIR
    writes OUTDIR/faint_<nn>.bin per 10 degree declination band in the "SKF1" format `FaintStarTiles.swift`
    reads (see its header comment) and OUTDIR/faint_stars.json (counts, sizes, SHA-256).
  bright stage: python3 -I scripts/build_faint_stars.py bright < tar stream (the first part of the 00-m-16
  slice is enough) writes Tests/SkyreachCoreTests/Fixtures/devices/refcat2_bright_sample.csv, 400 stars of
  V 6 to 10.5 from many square degrees, so a Swift test checks positions and V against Tycho-2.
  deep stage (#141's V 11 to 16 layers, replacing UCAC4): bin the slices with --vmin 11 --vmax 16 into DIR,
  then python3 -I scripts/build_faint_stars.py deep --work DIR --out Apps/Shared/Resources
    --fixtures Packages/SkyreachCore/Tests/SkyreachCoreTests/Fixtures
  --sample writes Tests/SkyreachCoreTests/Fixtures/devices/faint_sample_04.bin from fixed stars, so the Swift
  test checks this encoder against its reader.
"""
import argparse, hashlib, io, json, math, os, pathlib, struct, sys, tarfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
BAND_DEG, ROW_DEG = 10, 1.0
MAG_BASE, MAG_STEP = 10.0, 0.05
COLOR_BASE, COLOR_STEP, COLOR_UNKNOWN = -0.5, 0.025, 255
RAW = np.dtype([("ra", "<u4"), ("dec", "<i4"), ("v", "<u2"), ("c", "<i2")])


def columns(dec_mid):
    return max(1, math.ceil(360 * math.cos(math.radians(dec_mid)) / ROW_DEG))


def v_from(g, bp, rp, ps_g, ps_r):
    """Arrays in magnitudes (NaN when missing): V and BP-RP (NaN when unknown)."""
    c = bp - rp
    v = g - (-0.01760 - 0.006860 * c - 0.1732 * c * c)
    ok = np.isfinite(c) & (c > -0.6) & (c < 5.5)
    ps = ps_r + 0.006 + 0.474 * (ps_g - ps_r)
    v = np.where(ok, v, np.where(np.isfinite(ps), ps, g + 0.3))
    return v, np.where(ok, c, np.nan)


def parse_member(raw):
    """One .rc2 CSV: (ra 1e-8 deg, dec 1e-8 deg, V, BP-RP)."""
    a = np.loadtxt(io.BytesIO(raw), delimiter=",", usecols=(0, 1, 8, 10, 12, 21, 25), dtype=np.int64, ndmin=2)
    if a.size == 0:
        return None
    mm = lambda col: np.where(a[:, col] > 0, a[:, col] / 1000.0, np.nan)
    v, c = v_from(mm(2), mm(3), mm(4), mm(5), mm(6))
    return a[:, 0], a[:, 1], v, c


def stage_bin(work, vmin, vmax):
    work.mkdir(parents=True, exist_ok=True)
    outs = {}
    n_in = n_kept = 0
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith(".rc2"):
                continue
            p = parse_member(tar.extractfile(m).read())
            if p is None:
                continue
            ra8, dec8, v, c = p
            n_in += len(v)
            keep = (v > vmin) & (v <= vmax)
            if not keep.any():
                continue
            rec = np.empty(int(keep.sum()), RAW)
            rec["ra"] = (ra8[keep] // 10) % 3_600_000_000
            rec["dec"] = dec8[keep] // 10
            rec["v"] = np.round(v[keep] * 1000).astype(np.uint16)
            ck = c[keep]
            rec["c"] = np.where(np.isfinite(ck), np.round(np.clip(ck, -3, 30) * 1000), 32767).astype(np.int16)
            band = np.clip(((rec["dec"] / 1e7 + 90) // BAND_DEG).astype(int), 0, 17)
            for b in np.unique(band):
                f = outs.get(b)
                if f is None:
                    f = outs[b] = open(work / f"band_{b:02d}.raw", "ab")
                rec[band == b].tofile(f)
            n_kept += len(rec)
            if n_in and m.name.endswith("0.rc2"):
                print(f"{m.name}: read {n_in:,}, kept {n_kept:,}", file=sys.stderr, flush=True)
    for f in outs.values():
        f.close()
    print(f"done: read {n_in:,}, kept {n_kept:,}", file=sys.stderr)


def encode_row(band, r, ra, dec, v, c):
    """Stars of one 1 degree row (ra, dec degrees; v, c magnitudes, c NaN when unknown): (counts per cell,
    star records brightest first within each cell)."""
    n = columns(-90 + (band * BAND_DEG + r) * ROW_DEG + ROW_DEG / 2)
    width = 360.0 / n
    col = np.minimum((ra / width).astype(np.int64), n - 1)
    mq = np.clip(np.round((v - MAG_BASE) / MAG_STEP), 0, 254).astype(np.uint8)
    order = np.lexsort((mq, col))
    col, mq, ra, dec, c = col[order], mq[order], ra[order], dec[order], c[order]
    rec = np.empty(len(col), np.dtype([("x", "<u2"), ("y", "<u2"), ("m", "u1"), ("c", "u1")]))
    rec["x"] = np.clip(np.round((ra - col * width) / width * 65535), 0, 65535)
    row_dec0 = -90 + (band * BAND_DEG + r) * ROW_DEG
    rec["y"] = np.clip(np.round((dec - row_dec0) / ROW_DEG * 65535), 0, 65535)
    rec["m"] = mq
    rec["c"] = np.where(np.isfinite(c), np.clip(np.round((c - COLOR_BASE) / COLOR_STEP), 0, 254), COLOR_UNKNOWN)
    return np.bincount(col, minlength=n), rec


def assemble(band, rows):
    """rows: (counts, records) for each of the band's rows. Returns the SKF1 file as a list of byte chunks."""
    cols = [columns(-90 + (band * BAND_DEG + r) * ROW_DEG + ROW_DEG / 2) for r in range(BAND_DEG)]
    counts = np.concatenate([cnt for cnt, _ in rows])
    assert len(counts) == sum(cols)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype("<u4")
    head = b"SKF1" + struct.pack("<II", band, BAND_DEG) + struct.pack(f"<{BAND_DEG}I", *cols)
    return [head, offsets.tobytes()] + [rec.tobytes() for _, rec in rows]


def encode(band, ra, dec, v, c):
    """All stars of one band in memory (small inputs such as the test sample). Returns bytes."""
    row = np.clip(((dec + 90) / ROW_DEG).astype(np.int64) - band * BAND_DEG, 0, BAND_DEG - 1)
    rows = [encode_row(band, r, ra[row == r], dec[row == r], v[row == r], c[row == r]) for r in range(BAND_DEG)]
    return b"".join(assemble(band, rows))


def stage_encode(work, out, version=1):
    """Band by band and row by row from the raw files (memory-mapped), so the biggest band never has to fit
    in memory at once (a few GB of RAM is enough)."""
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"version": version, "format": "SKF1", "source": "ATLAS-REFCAT2 (Tonry et al. 2018), CC BY 4.0",
                "epoch": 2015.5, "bands": []}
    for b in range(18):
        parts = sorted(work.glob(f"*band_{b:02d}.raw")) + sorted(work.glob(f"*/band_{b:02d}.raw"))
        recs = [np.memmap(p, RAW, mode="r") for p in parts if p.stat().st_size > 0]
        n = sum(len(x) for x in recs)
        rows = []
        for r in range(BAND_DEG):
            lo = int(round((-90 + (b * BAND_DEG + r) * ROW_DEG) * 1e7)); hi = lo + int(ROW_DEG * 1e7)
            pick = [x[(x["dec"] >= lo) & ((x["dec"] < hi) | ((r == BAND_DEG - 1) & (x["dec"] <= hi)))] for x in recs]
            sel = np.concatenate(pick) if pick else np.empty(0, RAW)
            ra = sel["ra"] / 1e7
            dec = np.clip(sel["dec"] / 1e7, lo / 1e7, hi / 1e7)
            v = sel["v"] / 1000.0
            c = np.where(sel["c"] == 32767, np.nan, sel["c"] / 1000.0)
            rows.append(encode_row(b, r, ra, dec, v, c))
            del sel, pick, ra, dec, v, c
        name = f"faint_{b:02d}.bin"
        h = hashlib.sha256()
        size = 0
        with open(out / name, "wb") as f:
            for chunk in assemble(b, rows):
                f.write(chunk); h.update(chunk); size += len(chunk)
        entry = {"band": b, "file": name, "stars": int(n), "bytes": size, "sha256": h.hexdigest()}
        manifest["bands"].append(entry)
        print(entry, file=sys.stderr, flush=True)
    manifest["stars"] = sum(e["stars"] for e in manifest["bands"])
    manifest["bytes"] = sum(e["bytes"] for e in manifest["bands"])
    (out / "faint_stars.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"total {manifest['stars']:,} stars, {manifest['bytes'] / 1e9:.2f} GB", file=sys.stderr)


def encode_skd2(band, ra, dec, mag):
    """#141's compact deep star band ("SKD2", read by DeepStarIndex): the same cells, 5 bytes a star (UInt16 RA
    and Dec as floor(fraction x 65536), UInt8 (mag - 10) x 20 rounded half away from zero), brightest first by
    Float32 magnitude with ties in input order. Mirrors scripts/build_deep_stars.py encode(compact=True)."""
    cols = [columns(-90 + (band * BAND_DEG + r) * ROW_DEG + ROW_DEG / 2) for r in range(BAND_DEG)]
    start = np.concatenate([[0], np.cumsum(cols)]).astype(np.int64)
    g = np.clip(np.floor((dec + 90) / ROW_DEG).astype(np.int64), 0, 179)
    keep = g // BAND_DEG == band
    ra, dec, mag, g = ra[keep], dec[keep], mag[keep], g[keep]
    r = g % BAND_DEG
    a = np.mod(ra, 360.0)
    ncol = np.array(cols, dtype=np.int64)[r]
    col = np.minimum(ncol - 1, (a / 360 * ncol).astype(np.int64))
    cell = start[r] + col
    m32 = mag.astype(np.float32)
    order = np.lexsort((np.arange(len(cell)), m32, cell))
    cell, a, dec, m32, r, col, ncol = cell[order], a[order], dec[order], m32[order], r[order], col[order], ncol[order]
    width = 360.0 / ncol
    dec_lo = -90 + (band * BAND_DEG + r) * ROW_DEG
    rec = np.empty(len(cell), np.dtype([("x", "<u2"), ("y", "<u2"), ("m", "u1")]))
    rec["x"] = np.clip(np.floor((a / width - col) * 65536), 0, 65535)
    rec["y"] = np.clip(np.floor((dec - dec_lo) / ROW_DEG * 65536), 0, 65535)
    q = (m32.astype(np.float64) - MAG_BASE) / MAG_STEP
    rec["m"] = np.clip(np.where(q >= 0, np.floor(q + 0.5), -np.floor(-q + 0.5)), 0, 255)
    counts = np.bincount(cell, minlength=int(start[-1]))
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype("<u4")
    return b"SKD2" + struct.pack("<II", band, BAND_DEG) + struct.pack(f"<{BAND_DEG}I", *cols) + offsets.tobytes() + rec.tobytes()


def stage_deep(work, res, fixtures):
    """#141's two UCAC4-replacement layers from raw files binned with --vmin 11 --vmax 16: DeepStars/deep_*.bin
    (V 11 to 14, plate solving), DeepStars16/deep16_*.bin (V 14 to 16, chart), deep_stars.json and the
    every-50,000th-star sample its tests check against."""
    layers = [("deep", "DeepStars", 11.0, 14.0), ("deep16", "DeepStars16", 14.0, 16.0)]
    manifest = {"source": "ATLAS-REFCAT2 (Tonry et al. 2018, ApJ 867, 105), CC BY 4.0", "layers": []}
    sample = []
    for prefix, folder, lo, hi in layers:
        out = res / folder
        out.mkdir(parents=True, exist_ok=True)
        total, sizes = 0, []
        for b in range(18):
            parts = sorted(work.glob(f"*/band_{b:02d}.raw")) + sorted(work.glob(f"band_{b:02d}.raw"))
            rec = np.concatenate([np.fromfile(p, RAW) for p in parts]) if parts else np.empty(0, RAW)
            v = rec["v"] / 1000.0
            sel = rec[(v > lo) & (v <= hi)]
            ra, dec, mag = sel["ra"] / 1e7, sel["dec"] / 1e7, sel["v"] / 1000.0
            data = encode_skd2(b, ra, dec, mag)
            (out / f"{prefix}_{b:02d}.bin").write_bytes(data)
            total += len(sel); sizes.append(len(data))
            idx = np.arange(0, len(sel), 50_000)
            sample += [{"ra": round(float(ra[i]), 7), "dec": round(float(dec[i]), 7), "mag": round(float(mag[i]), 3)} for i in idx]
            print(f"{prefix} band {b:02d}: {len(sel):>10,} stars, {len(data) / 1e6:6.1f} MB", file=sys.stderr, flush=True)
        manifest["layers"].append({"prefix": prefix, "vmin": lo, "vmax": hi, "stars": total,
                                   "megabytes": round(sum(sizes) / 1e6), "bandMegabytes": [round(x / 1e6, 1) for x in sizes]})
    first = manifest["layers"][0]
    manifest.update({"stars": first["stars"], "megabytes": first["megabytes"], "vmax": first["vmax"]})
    (res / "deep_stars.json").write_text(json.dumps(manifest) + "\n")
    (fixtures / "deep_stars_sample.json").write_text(json.dumps(
        {"source": "ATLAS-REFCAT2, every 50,000th star per band kept by scripts/build_faint_stars.py deep", "stars": sample}) + "\n")
    print(manifest, file=sys.stderr)


def stage_bright():
    rows = []
    try:
        with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tar:
            for m in tar:
                if not m.isfile() or not m.name.endswith(".rc2"):
                    continue
                p = parse_member(tar.extractfile(m).read())
                if p is None:
                    continue
                ra8, dec8, v, c = p
                idx = np.where((v > 6) & (v < 10.5))[0][:4]
                rows += [(ra8[i] / 1e8, dec8[i] / 1e8, v[i], c[i]) for i in idx]
                if len(rows) >= 400:
                    break
    except tarfile.ReadError:
        pass  # a truncated download is fine
    path = ROOT / "Packages/SkyreachCore/Tests/SkyreachCoreTests/Fixtures/devices/refcat2_bright_sample.csv"
    with open(path, "w") as f:
        f.write("ra,dec,v,bp_rp\n")
        for ra, dec, v, c in rows[:400]:
            f.write(f"{ra:.8f},{dec:.8f},{v:.3f},{'' if not np.isfinite(c) else f'{c:.3f}'}\n")
    print(path, len(rows[:400]), "stars")


def stage_sample():
    # Five fixed stars in band 4 (-50 to -40), one per corner case: cell edges, faint limit, unknown color.
    stars = [(10.0, -45.5, 16.2, 0.8), (10.4, -45.2, 18.7, np.nan), (359.99, -40.001, 20.5, 2.4),
             (0.0, -49.999, 16.05, -0.3), (180.123456, -44.444444, 19.95, 1.1)]
    ra, dec, v, c = (np.array(x, dtype=float) for x in zip(*stars))
    path = ROOT / "Packages/SkyreachCore/Tests/SkyreachCoreTests/Fixtures/devices/faint_sample_04.bin"
    path.write_bytes(encode(4, ra, dec, v, c))
    print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["bin", "encode", "sample", "bright", "deep"])
    ap.add_argument("--work", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--vmin", type=float, default=16.0)
    ap.add_argument("--vmax", type=float, default=21.0)
    ap.add_argument("--fixtures", type=pathlib.Path, help="deep: where deep_stars_sample.json goes")
    ap.add_argument("--version", type=int, default=1, help="manifest data version (caches are kept per version)")
    a = ap.parse_args()
    if a.stage == "bin":
        stage_bin(a.work, a.vmin, a.vmax)
    elif a.stage == "encode":
        stage_encode(a.work, a.out, a.version)
    elif a.stage == "deep":
        stage_deep(a.work, a.out, a.fixtures or a.out)
    elif a.stage == "bright":
        stage_bright()
    else:
        stage_sample()
