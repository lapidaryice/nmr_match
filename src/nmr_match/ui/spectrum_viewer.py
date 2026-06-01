"""Spectrum overlay viewer for visual comparison."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout,
                              QPushButton, QLabel, QCheckBox)
from PyQt6.QtCore import Qt


class SpectrumOverlayDialog(QDialog):
    """Dialog showing overlaid query and standard spectra."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("谱图叠加对比")
        self.setMinimumSize(900, 550)
        self.resize(1000, 600)

        layout = QVBoxLayout(self)

        # Info label
        self._info_label = QLabel()
        self._info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._info_label)

        # Matplotlib canvas
        self._figure = Figure(figsize=(8, 5), dpi=100)
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._ax = self._figure.add_subplot(111)
        layout.addWidget(self._canvas, 1)

        # Controls
        ctrl_layout = QHBoxLayout()
        self._norm_cb = QCheckBox("归一化显示")
        self._norm_cb.setChecked(True)
        self._norm_cb.stateChanged.connect(self._replot)
        ctrl_layout.addWidget(self._norm_cb)

        self._diff_cb = QCheckBox("显示差谱")
        self._diff_cb.stateChanged.connect(self._replot)
        ctrl_layout.addWidget(self._diff_cb)

        ctrl_layout.addStretch()

        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.close)
        ctrl_layout.addWidget(close_btn)
        layout.addLayout(ctrl_layout)

        self._query_data = None
        self._lib_data = None
        self._query_name = ""
        self._lib_name = ""

    def set_data(self, query_name: str, query_ppm: np.ndarray,
                 query_spec: np.ndarray, lib_name: str,
                 lib_ppm: np.ndarray, lib_spec: np.ndarray):
        """Load spectrum data for overlay."""
        self._query_name = query_name
        self._lib_name = lib_name
        self._query_data = (query_ppm, query_spec)
        self._lib_data = (lib_ppm, lib_spec)
        self._replot()

    def _replot(self):
        if self._query_data is None or self._lib_data is None:
            return

        self._ax.clear()
        q_ppm, q_spec = self._query_data
        l_ppm, l_spec = self._lib_data

        # Normalize if requested
        if self._norm_cb.isChecked():
            q_max = np.max(q_spec)
            l_max = np.max(l_spec)
            if q_max > 0:
                q_spec = q_spec / q_max
            if l_max > 0:
                l_spec = l_spec / l_max

        # Plot query (sample)
        self._ax.plot(q_ppm, q_spec, color="#2196F3", linewidth=0.8,
                      label=f"样品: {self._query_name}", alpha=0.8)

        # Plot library (standard) — offset downward slightly for visibility
        offset = -0.15 * np.max(l_spec) if self._norm_cb.isChecked() else 0
        self._ax.plot(l_ppm, l_spec + offset, color="#F44336", linewidth=0.8,
                      label=f"标准: {self._lib_name}", alpha=0.8)

        # Difference spectrum
        if self._diff_cb.isChecked():
            # Interpolate to common ppm grid
            common_ppm = q_ppm  # use query ppm as reference
            l_interp = np.interp(common_ppm, l_ppm[::-1], l_spec[::-1])
            q_norm = q_spec / np.max(q_spec) if np.max(q_spec) > 0 else q_spec
            l_norm = l_interp / np.max(l_interp) if np.max(l_interp) > 0 else l_interp
            diff = q_norm - l_norm
            self._ax.plot(common_ppm, diff - 0.3, color="#4CAF50", linewidth=0.6,
                          label="差谱 (归一化)", alpha=0.6)
            self._ax.axhline(y=-0.3, color="gray", linewidth=0.5, linestyle="--")

        # Styling
        self._ax.invert_xaxis()  # NMR convention: high ppm on left
        self._ax.set_xlabel("Chemical Shift (ppm)")
        self._ax.set_ylabel("Intensity" + (" (normalized)" if self._norm_cb.isChecked() else ""))
        self._ax.legend(loc="upper right", fontsize=8)
        self._ax.set_title(f"样品: {self._query_name}  vs  标准: {self._lib_name}",
                           fontsize=10)

        self._figure.tight_layout()
        self._canvas.draw()
