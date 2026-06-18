"""Empirical 1H NMR chemical shift prediction using RDKit.

Predicts 1H NMR peaks (shift, multiplicity, J-coupling, relative
intensity) from a SMILES string. Uses implicit-hydrogen RDKit
representation and topological symmetry for grouping equivalent
protons.
"""

from dataclasses import dataclass

import numpy as np

from rdkit import Chem
from rdkit.Chem import Descriptors


@dataclass
class PredictedPeak:
    shift_ppm: float
    intensity: float          # relative (H count normalized to max)
    multiplicity: str          # s, d, t, q, dd, dt, m, etc.
    j_coupling: list[float]    # Hz
    fwhm_hz: float = 0.6
    assignment: str = ""

    def to_dict(self) -> dict:
        return {
            "shift": self.shift_ppm,
            "intensity": self.intensity,
            "multiplicity": self.multiplicity,
            "j_coupling": self.j_coupling,
            "fwhm_hz": self.fwhm_hz,
            "assignment": self.assignment,
        }


# ---------------------------------------------------------------------------
# Chemical shift prediction per heavy atom (implicit H counted)
# ---------------------------------------------------------------------------

def _get_neighbor_h_count(atom, exclude_idx: int = -1) -> int:
    """Count implicit H's on all neighboring heavy atoms (excluding one)."""
    total = 0
    for n in atom.GetNeighbors():
        if n.GetIdx() == exclude_idx:
            continue
        if n.GetAtomicNum() > 1:  # heavy atom
            total += n.GetTotalNumHs(includeNeighbors=False)
    return total


def _predict_CH_shift(c_atom, mol) -> float:
    """Predict chemical shift for H's attached to a carbon atom."""
    n_h = c_atom.GetTotalNumHs()
    if n_h == 0:
        return 0.0  # no H to predict

    is_aro = c_atom.GetIsAromatic()
    in_ring = c_atom.IsInRing()

    # Aromatic
    if is_aro:
        base = 7.3
        # Heteroaromatic effect: adjacent to N, O, S in ring
        for n in c_atom.GetNeighbors():
            if n.GetIsAromatic() and n.GetAtomicNum() in (7, 8, 16):
                base = 7.8
        # Electron withdrawing groups: -NO2, -CN, -CO- reduce shielding
        for n in c_atom.GetNeighbors():
            if n.GetAtomicNum() == 6:
                for nn in n.GetNeighbors():
                    if nn.GetAtomicNum() in (7, 8, 16):
                        b = mol.GetBondBetweenAtoms(n.GetIdx(), nn.GetIdx())
                        if b and b.GetBondType() == Chem.BondType.DOUBLE:
                            base += 0.3  # deshielding
        return base

    # Alkene (sp2 C=C)
    for n in c_atom.GetNeighbors():
        b = mol.GetBondBetweenAtoms(c_atom.GetIdx(), n.GetIdx())
        if b and b.GetBondType() == Chem.BondType.DOUBLE and n.GetAtomicNum() == 6:
            return 5.6

    # Aldehyde
    for n in c_atom.GetNeighbors():
        b = mol.GetBondBetweenAtoms(c_atom.GetIdx(), n.GetIdx())
        if b and b.GetBondType() == Chem.BondType.DOUBLE and n.GetAtomicNum() == 8:
            return 9.8

    # Aliphatic C-H: base shift + substituent effects
    base = 1.2
    if n_h == 3:
        base = 0.9
    elif n_h == 2:
        base = 1.3
    else:
        base = 1.7

    # Alpha substituent effects
    for n in c_atom.GetNeighbors():
        nz = n.GetAtomicNum()
        if nz == 1:
            continue

        # Directly attached: -O-, -N-, halogen
        if nz == 8:   # O
            base += 2.5
            # Differentiate ether vs ester
            for nn in n.GetNeighbors():
                b = mol.GetBondBetweenAtoms(n.GetIdx(), nn.GetIdx())
                if b and b.GetBondType() == Chem.BondType.DOUBLE:
                    base += 0.5  # ester: further deshielding
        elif nz == 7:  # N
            base += 1.5
        elif nz == 9:  # F
            base += 1.8
        elif nz == 17:  # Cl
            base += 1.2
        elif nz == 35:  # Br
            base += 0.8
        elif nz == 16:  # S
            base += 1.0
        elif nz == 6:
            # Beta effects: C-C-X
            for nn in n.GetNeighbors():
                nnz = nn.GetAtomicNum()
                if nnz == 8:
                    b2 = mol.GetBondBetweenAtoms(n.GetIdx(), nn.GetIdx())
                    if b2 and b2.GetBondType() == Chem.BondType.DOUBLE:
                        base += 1.0  # alpha to carbonyl
                    else:
                        base += 0.3  # alpha to ether
                elif _is_aromatic(nn) or (nnz == 6 and nn.GetIsAromatic()):
                    base += 1.0  # benzylic
                elif nn.GetIsAromatic():
                    base += 1.0  # benzylic

    return round(base, 2)


def _predict_OH_shift(o_atom, mol) -> float | None:
    """Predict shift for O-H proton. Returns None if no H attached."""
    n_h = o_atom.GetTotalNumHs()
    if n_h == 0:
        return None

    # Phenol
    for n in o_atom.GetNeighbors():
        if n.GetAtomicNum() == 6 and n.GetIsAromatic():
            return 5.5
        # Carboxyl: O=C-O-H
        b = mol.GetBondBetweenAtoms(o_atom.GetIdx(), n.GetIdx())
        if b and b.GetBondType() == Chem.BondType.DOUBLE and n.GetAtomicNum() == 6:
            return 11.5

    return 2.5  # aliphatic alcohol


def _predict_NH_shift(n_atom, mol) -> float | None:
    """Predict shift for N-H proton. Returns None if no H attached."""
    n_h = n_atom.GetTotalNumHs()
    if n_h == 0:
        return None

    # Check for amide
    for n in n_atom.GetNeighbors():
        b = mol.GetBondBetweenAtoms(n_atom.GetIdx(), n.GetIdx())
        if b and b.GetBondType() == Chem.BondType.DOUBLE:
            return 7.5  # amide NH

    # Aromatic NH (pyrrole, imidazole)
    if n_atom.GetIsAromatic():
        return 8.5

    # Amine
    return 1.2  # aliphatic amine NH


def _predict_SH_shift(s_atom, mol) -> float | None:
    """Predict shift for S-H proton."""
    n_h = s_atom.GetTotalNumHs()
    if n_h == 0:
        return None
    return 1.5  # thiol


def _is_aromatic(atom) -> bool:
    return atom.GetIsAromatic()


# ---------------------------------------------------------------------------
# Multiplicity prediction
# ---------------------------------------------------------------------------

def _predict_multiplicity(c_atom, mol) -> tuple[str, list[float]]:
    """Predict multiplicity for H's on a carbon atom.

    Uses first-order (n+1) rule counting H's on neighboring carbons.
    """
    neighbor_h_counts = {}
    for n in c_atom.GetNeighbors():
        if n.GetAtomicNum() <= 1:
            continue
        # Count implicit H on this neighbor
        hc = n.GetTotalNumHs(includeNeighbors=False)
        if hc > 0:
            neighbor_h_counts[n.GetIdx()] = hc

    # Check for W-coupling (4-bond) in rigid rings — not implemented
    total_n = sum(neighbor_h_counts.values())

    if total_n == 0:
        return ("s", [])
    elif total_n == 1:
        return ("d", [7.0])
    elif total_n == 2:
        vals = list(neighbor_h_counts.values())
        if len(vals) == 1:
            return ("t", [7.0, 7.0])
        else:
            return ("dd", [8.0, 5.0])
    elif total_n == 3:
        vals = list(neighbor_h_counts.values())
        if len(vals) == 1:
            return ("q", [7.0, 7.0, 7.0])
        else:
            return ("dt", [8.0, 5.0, 5.0])
    elif total_n <= 6:
        return ("m", [7.0, 7.0, 7.0])
    else:
        return ("m", [])


# ---------------------------------------------------------------------------
# Topological symmetry for grouping equivalent protons
# ---------------------------------------------------------------------------

def _get_atom_symmetry_ranks(mol) -> list[int]:
    """Get canonical symmetry ranks for heavy atoms.

    Uses RDKit's canonical atom ranking: equivalent atoms get the same rank.
    This naturally groups chemically equivalent protons.
    """
    # Use canonical SMILES atom order to detect symmetry
    # We'll use the atom map number trick
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    return ranks


# ---------------------------------------------------------------------------
# Main predictor
# ---------------------------------------------------------------------------

class ShiftPredictor:
    """Empirical 1H NMR chemical shift predictor for organic compounds."""

    def __init__(self, obs_freq: float = 400.13):
        self.obs_freq = obs_freq

    def predict(self, smiles: str) -> list[PredictedPeak]:
        """Predict 1H NMR peaks from SMILES string."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Cannot parse SMILES: {smiles}")

        # Collect all proton-bearing atom predictions
        raw_predictions = []
        for atom in mol.GetAtoms():
            z = atom.GetAtomicNum()
            h_count = atom.GetTotalNumHs()

            if h_count == 0:
                continue

            if z == 6:  # Carbon
                shift = _predict_CH_shift(atom, mol)
                mult, j_vals = _predict_multiplicity(atom, mol)
                env = "CH"
                raw_predictions.append({
                    "shift": shift,
                    "n_h": h_count,
                    "mult": mult,
                    "j": j_vals,
                    "atom_idx": atom.GetIdx(),
                    "env": env,
                })
            elif z == 8:  # Oxygen
                shift = _predict_OH_shift(atom, mol)
                if shift is not None:
                    raw_predictions.append({
                        "shift": shift,
                        "n_h": h_count,
                        "mult": "s(br)",
                        "j": [],
                        "atom_idx": atom.GetIdx(),
                        "env": "OH",
                    })
            elif z == 7:  # Nitrogen
                shift = _predict_NH_shift(atom, mol)
                if shift is not None:
                    raw_predictions.append({
                        "shift": shift,
                        "n_h": h_count,
                        "mult": "s(br)",
                        "j": [],
                        "atom_idx": atom.GetIdx(),
                        "env": "NH",
                    })
            elif z == 16:  # Sulfur
                shift = _predict_SH_shift(atom, mol)
                if shift is not None:
                    raw_predictions.append({
                        "shift": shift,
                        "n_h": h_count,
                        "mult": "s(br)",
                        "j": [],
                        "atom_idx": atom.GetIdx(),
                        "env": "SH",
                    })

        if not raw_predictions:
            return []

        # Group equivalent protons
        # First pass: group by symmetry (same canonical rank)
        ranks = _get_atom_symmetry_ranks(mol)
        sym_groups = {}
        for pred in raw_predictions:
            rank = ranks[pred["atom_idx"]]
            # Key: rank + shift bin + multi + env type
            shift_bin = round(pred["shift"] * 10) / 10  # 0.1 ppm bins
            key = (rank, shift_bin, pred["mult"][0] if pred["mult"] else "", pred["env"])
            if key not in sym_groups:
                sym_groups[key] = []
            sym_groups[key].append(pred)

        peaks = []
        for key, members in sym_groups.items():
            total_h = sum(m["n_h"] for m in members)
            avg_shift = np.mean([m["shift"] for m in members])
            primary = max(members, key=lambda m: m["n_h"])

            peaks.append(PredictedPeak(
                shift_ppm=round(avg_shift, 3),
                intensity=float(total_h),
                multiplicity=primary["mult"],
                j_coupling=primary["j"],
                fwhm_hz=0.6,
                assignment=primary["env"],
            ))

        # Second pass: merge peaks within 0.04 ppm (likely same environment)
        peaks.sort(key=lambda p: p.shift_ppm, reverse=True)
        merged = []
        for p in peaks:
            if merged and abs(merged[-1].shift_ppm - p.shift_ppm) < 0.04:
                # Merge: weighted average shift, sum intensity, keep more complex mult
                total_i = merged[-1].intensity + p.intensity
                merged[-1].shift_ppm = round(
                    (merged[-1].shift_ppm * merged[-1].intensity +
                     p.shift_ppm * p.intensity) / total_i, 3
                )
                merged[-1].intensity = total_i
                if len(p.multiplicity) > len(merged[-1].multiplicity):
                    merged[-1].multiplicity = p.multiplicity
                    merged[-1].j_coupling = p.j_coupling
            else:
                # Add small random jitter to break exact degeneracy
                p.shift_ppm += np.random.normal(0, 0.003)
                p.shift_ppm = round(p.shift_ppm, 3)
                merged.append(p)

        # Normalize intensities
        max_int = max(p.intensity for p in merged) if merged else 1.0
        for p in merged:
            p.intensity = round(p.intensity / max_int, 2)

        return merged
