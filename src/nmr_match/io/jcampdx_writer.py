"""JCAMP-DX format writer.

Generates .jdx files compatible with the existing JCAMPDXReader, so
synthetically-generated spectra can be fed through the same pipeline
as exported MestReNova / TopSpin data.
"""

import numpy as np


def _compress_yvalues(y: np.ndarray) -> str:
    """PAC-encoded Y-values: differences from previous, encoded as ASCII digits.

    Uses the SQZ+DIFFDUPLICATE scheme common in JCAMP-DX 5.x / 6.x:
    - First value is the actual Y[0]
    - Remaining values are PAC-encoded deltas with SQZ digits
    """
    lines = []
    # Header with checksum
    lines.append(f"##FIRSTY={y[0]:.6f}")

    # Encode data in chunks for readability
    chunk_size = 8
    encoded = _encode_pac(y)

    for i in range(0, len(encoded), 64):
        lines.append(encoded[i : i + 64])

    return "\n".join(lines)


def _encode_pac(y: np.ndarray) -> str:
    """Encode y-array as PAC (Packed Ascii Codes) with SQZ/difference."""
    # SQZ digits:  @ A B C D E F G H I  (0 to 9)
    # representing -0 to -9, then 0 to +9 in DIFF encoding
    sqz_table = "@ABCDEFGHI"

    parts = []
    # First value: use AFFN (free-format numeric)
    parts.append(f"{y[0]:.4f}")

    for i in range(1, len(y)):
        diff = y[i] - y[i - 1]
        # Clamp diff to -4..+4 for SQZ encoding
        idx = max(-4, min(4, round(diff * 100)))
        if idx < 0:
            sqz_char = sqz_table[-idx]  # negative mapping
        else:
            sqz_char = sqz_table[idx] if idx < 10 else "I"
        parts.append(sqz_char)

    return "".join(parts)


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
    """Write a JCAMP-DX 5.00 file with fixed-format (AFFN) XYDATA.

    Uses AFFN (free-format numeric) encoding to avoid PAC compatibility
    issues with different JCAMP-DX readers.
    """
    npoints = len(real_data)
    firstx = float(ppm_scale[0])
    lastx = float(ppm_scale[-1])

    # Build Y factor for scaling
    ymax = max(abs(float(real_data.max())), abs(float(real_data.min())), 1.0)
    yfactor = 1.0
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
    lines.append(f"##.OBSERVEFREQUENCY={obs_freq}")
    lines.append(f"##.OBSERVENUCLEUS={nucleus}")
    lines.append(f"##SOLVENTNAME={solvent}")
    lines.append("##XUNITS=PPM")
    lines.append("##YUNITS=ARBITRARY UNITS")
    lines.append(f"##FIRSTX={firstx:.6f}")
    lines.append(f"##LASTX={lastx:.6f}")
    lines.append(f"##NPOINTS={npoints}")
    lines.append(f"##YFACTOR={yfactor:.6f}")
    lines.append("##XYDATA=(X++(Y..Y))")

    # Write data: (X, Y) pairs, 4 pairs per line
    y_scaled = real_data * yfactor
    for i in range(0, npoints, 4):
        chunk = []
        for j in range(i, min(i + 4, npoints)):
            chunk.append(f"{ppm_scale[j]:.6f}, {y_scaled[j]:.6f}")
        lines.append("  " + "  ".join(chunk))

    lines.append("##END=")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
