"""Hungarian algorithm for optimal peak assignment."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..models.peak import Peak


class HungarianAssigner:
    """Builds cost matrix and finds optimal 1:1 peak assignment."""

    def __init__(self, tolerance_ppm: float):
        self.tolerance = tolerance_ppm

    def assign(
        self,
        query_peaks: list[Peak],
        candidate_peaks: list[Peak],
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        """Find optimal peak assignment using the Hungarian algorithm.

        Args:
            query_peaks: Peaks from the unknown spectrum.
            candidate_peaks: Peaks from the library candidate.

        Returns:
            (query_indices, candidate_indices, total_cost, n_unmatched):
            query_indices[i] is assigned to candidate_indices[i].
        """
        n_q = len(query_peaks)
        n_c = len(candidate_peaks)

        if n_q == 0 or n_c == 0:
            return np.array([], dtype=int), np.array([], dtype=int), 0.0, max(n_q, n_c)

        # Build cost matrix: cost = ppm_distance / tolerance, clipped at 1.0
        # Sentinel for incompatible peaks = 1.0 (max cost)
        sentinel = 1.0
        cost = np.full((n_q, n_c), sentinel)

        for i, qp in enumerate(query_peaks):
            for j, cp in enumerate(candidate_peaks):
                delta = abs(qp.shift_ppm - cp.shift_ppm)
                if delta <= self.tolerance:
                    cost[i, j] = delta / self.tolerance

        # Hungarian algorithm requires square matrix
        max_dim = max(n_q, n_c)
        square_cost = np.full((max_dim, max_dim), sentinel)
        square_cost[:n_q, :n_c] = cost

        row_ind, col_ind = linear_sum_assignment(square_cost)

        # Keep only valid assignments (within tolerance)
        valid_mask = np.array([
            r < n_q and c < n_c and square_cost[r, c] < sentinel
            for r, c in zip(row_ind, col_ind)
        ])

        q_idx = row_ind[valid_mask]
        c_idx = col_ind[valid_mask]
        total_cost = float(np.sum(square_cost[row_ind[valid_mask], col_ind[valid_mask]]))

        # Unmatched = query peaks not assigned + excess assignments
        n_unmatched = n_q - len(q_idx)
        n_unmatched += max(0, len(row_ind) - n_q)

        return q_idx, c_idx, total_cost, max(0, n_unmatched)
