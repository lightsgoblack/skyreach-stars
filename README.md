# Skyreach star tiles

Data files for the faint star layer of Skyreach (V 16 to about 20, roughly a billion stars). The app reads them by HTTP byte range and can save whole bands for nights with no signal.

## Source and license

ATLAS-REFCAT2, The ATLAS All-Sky Stellar Reference Catalog: Tonry, J. L., et al. 2018, ApJ 867, 105. MAST High Level Science Product, DOI [10.17909/t9-2p3r-7651](https://doi.org/10.17909/t9-2p3r-7651). Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by MAST.

These files are an adaptation: positions (Gaia DR2, ICRS, epoch 2015.5) quantized to cells, V computed from Gaia G and BP-RP (Pan-STARRS g and r where BP or RP is missing), stars brighter than V 16 left out. They are licensed CC BY 4.0 as well. Built by `scripts/build_faint_stars.py` in the Skyreach repository.

## Files (each release)

- `faint_stars.json`: manifest (version, optional `base` host, per band file name, star count, bytes, SHA-256).
- `faint_00.bin` ... `faint_17.bin`: one per 10 degree declination band, format "SKF1" (see `FaintStarTiles.swift` in Skyreach).
