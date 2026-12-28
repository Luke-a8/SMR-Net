# Original SEG-Y inputs

Use the SEG Wiki pages below to locate the original survey files. Follow the
data providers' terms and citation guidance. The [MIT License](LICENSE) covers
the software only. The file names and checksums below identify the uncompressed
copies used in the preparation workflow.

| Survey and source page | File used | Bytes | Traces | Samples per trace |
| --- | --- | ---: | ---: | ---: |
| [Mobil AVO Viking Graben Line 12 (MAVO)](https://wiki.seg.org/wiki/Mobil_AVO_viking_graben_line_12) | `seismic.segy` | 749,552,400 | 120,120 | 1,500 |
| [3D 9C synthetic VSP data](https://wiki.seg.org/wiki/3D_9C_synthetic_VSP_data) | `iso_vsp01_zx.sgy` | 1,448,689,400 | 1,302,775 | 218 |

For VSP, use the isotropic `iso_vsp01_zx` volume. A different component
can have identical dimensions. For MAVO, the reference is the original field
record before artificial noise injection, so it retains any noise already
present in the acquisition.

## Check the files

Save both files under `data/raw/`. From the repository root, run the following
command on Linux or use `Get-FileHash` in PowerShell.

```bash
sha256sum data/raw/seismic.segy data/raw/iso_vsp01_zx.sgy
```

Expected SHA-256 digests

```text
64cbb49796b940717c57cddf5c7e0130b56df7061009a770565bdd0978cfccf3  seismic.segy
dfd5084b965303801ea5595176d56cacbfbab8630c64cc05bf9d4927de3aee57  iso_vsp01_zx.sgy
```

A different digest indicates different file contents. Check the component,
trace order and export format before comparing runs. Both extraction commands
also write the digest to a local `extraction.json` file.

Continue to [Data preparation](DATA_PREPARATION.md).
