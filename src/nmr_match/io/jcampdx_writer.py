"""JCAMP-DX format writer.

Generates .jdx files compatible with the existing JCAMPDXReader (nmrglue).
Uses the standard (X++(Y..Y)) format: X values are uniformly spaced, only
Y values are listed sequentially.
"""

import numpy as np


def write_jcampdx(
    path: str,
    real_data: np.ndarray,
    ppm_scale: np.ndarray,
    title: str = "Predicted Spectrum",
    obs_freq: float = 400.13,
    nucleus: str = "1H",
    solvent: str = "CDCl3",
    origin: str = "nmr_match predicted",
) -> None:
    """Write a JCAMP-DX 5.00 file in (X++(Y..Y)) format.

    Only Y-values are written; X is defined by FIRSTX, LASTX, NPOINTS.
    This format is correctly parsed by nmrglue.fileio.jcampdx.read().
    """
    npoints = len(real_data)
    firstx = float(ppm_scale[0])
    lastx = float(ppm_scale[-1])

    # Scale factor: keep y values in a reasonable ASCII range
    y = real_data.astype(np.float64)
    yfactor = 1.0
    ymax = max(abs(y.max()), abs(y.min()), 1e-12)
    if ymax > 1e6:
        yfactor = 1e-6
    elif ymax > 1e3:
        yfactor = 1e-3

    lines = []
    lines.append("##TITLE=" + title)
    lines.append("##JCAMP-DX=5.00")
    lines.append("##DATA TYPE=NMR SPECTRUM")
    lines.append("##DATA CLASS=XYDATA")
    lines.append("##ORIGIN=" + origin)
    lines.append("##OWNER=nmr_match")
    lines.append(f"##.OBSERVEFREQUENCY={obs_freq:.2f}")
    lines.append(f"##.OBSERVENUCLEUS={nucleus}")
    lines.append(f"##SOLVENTNAME={solvent}")
    lines.append("##XUNITS=PPM")
    lines.append("##YUNITS=ARBITRARY UNITS")
    lines.append(f"##FIRSTX={firstx:.6f}")
    lines.append(f"##LASTX={lastx:.6f}")
    lines.append(f"##XFACTOR=1.0")
    lines.append(f"##YFACTOR={yfactor:.6f}")
    lines.append(f"##NPOINTS={npoints}")
    lines.append("##XYDATA=(X++(Y..Y))")

    # Write Y values only (X is linearly interpolated from FIRSTX to LASTX)
    y_scaled = y * yfactor
    # 5 values per line, free-format numeric
    vals_per_line = 5
    for i in range(0, npoints, vals_per_line):
        chunk = y_scaled[i : i + vals_per_line]
        line = " ".join(f"{v:.6f}" for v in chunk)
        lines.append(line)

    lines.append("##END=")
    lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
