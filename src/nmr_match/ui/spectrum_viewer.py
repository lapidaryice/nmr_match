"""Spectrum overlay viewer for visual comparison with X-axis zoom."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout,
                              QPushButton, QLabel, QCheckBox)
from PyQt6.QtCore import Qt


class SpectrumOverlayDialog(QDialog):
    """Dialog showing overlaid query and standard spectra.

    - Drag mouse horizontally to zoom into a ppm region.
    - Click "恢复全图" to reset to full range.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("谱图叠加对比 — 拖拽鼠标框选放大")
        self.setMinimumSize(900, 550)
        self.resize(1000, 600)

        layout = QVBoxLayout(self)

        # Matplotlib canvas
        self._figure = Figure(figsize=(8, 5), dpi=100)
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._ax = self._figure.add_subplot(111)
        layout.addWidget(self._canvas, 1)

        # Hint label
        hint = QLabel("拖拽鼠标框选横坐标范围放大 | 双击空白区域恢复全图")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet("color: #666; font-size: 11px;")
        layout.addWidget(hint)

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

        reset_btn = QPushButton("恢复全图")
        reset_btn.clicked.connect(self._reset_zoom)
        ctrl_layout.addWidget(reset_btn)

        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.close)
        ctrl_layout.addWidget(close_btn)
        layout.addLayout(ctrl_layout)

        # Internal state
        self._query_data = None
        self._lib_data = None
        self._query_name = ""
        self._lib_name = ""
        self._orig_xlim = None
        self._drag_start = None
        self._drag_rect = None

        # Mouse events for zoom
        self._canvas.mpl_connect("button_press_event", self._on_press)
        self._canvas.mpl_connect("button_release_event", self._on_release)
        self._canvas.mpl_connect("motion_notify_event", self._on_motion)

    # ── Public ────────────────────────────────────────────

    def set_data(self, query_name: str, query_ppm: np.ndarray,
                 query_spec: np.ndarray, lib_name: str,
                 lib_ppm: np.ndarray, lib_spec: np.ndarray):
        self._query_name = query_name
        self._lib_name = lib_name
        self._query_data = (query_ppm, query_spec)
        self._lib_data = (lib_ppm, lib_spec)
        self._orig_xlim = None
        self._reset_zoom()

    # ── Plot ──────────────────────────────────────────────

    def _replot(self, keep_zoom=False):
        if self._query_data is None or self._lib_data is None:
            return

        current_xlim = self._ax.get_xlim() if keep_zoom else None

        self._ax.clear()
        q_ppm, q_spec = self._query_data
        l_ppm, l_spec = self._lib_data

        if self._norm_cb.isChecked():
            q_max = np.max(q_spec)
            l_max = np.max(l_spec)
            if q_max > 0:
                q_spec = q_spec / q_max
            if l_max > 0:
                l_spec = l_spec / l_max

        self._ax.plot(q_ppm, q_spec, color="#2196F3", linewidth=0.8,
                      label=f"样品: {self._query_name}", alpha=0.8)

        offset = -0.15 * np.max(l_spec) if self._norm_cb.isChecked() else 0
        self._ax.plot(l_ppm, l_spec + offset, color="#F44336", linewidth=0.8,
                      label=f"标准: {self._lib_name}", alpha=0.8)

        if self._diff_cb.isChecked():
            l_interp = np.interp(q_ppm, l_ppm[::-1], l_spec[::-1])
            q_norm = q_spec / np.max(q_spec) if np.max(q_spec) > 0 else q_spec
            l_norm = l_interp / np.max(l_interp) if np.max(l_interp) > 0 else l_interp
            diff = q_norm - l_norm
            self._ax.plot(q_ppm, diff - 0.3, color="#4CAF50", linewidth=0.6,
                          label="差谱 (归一化)", alpha=0.6)
            self._ax.axhline(y=-0.3, color="gray", linewidth=0.5, linestyle="--")

        self._ax.invert_xaxis()
        self._ax.set_xlabel("Chemical Shift (ppm)")
        self._ax.set_ylabel("Intensity" +
                            (" (normalized)" if self._norm_cb.isChecked() else ""))
        self._ax.legend(loc="upper right", fontsize=8)
        self._ax.set_title(f"样品: {self._query_name}  vs  标准: {self._lib_name}",
                           fontsize=10)

        if current_xlim is not None:
            self._ax.set_xlim(current_xlim)

        self._figure.tight_layout()
        self._canvas.draw()

    # ── Zoom ──────────────────────────────────────────────

    def _reset_zoom(self):
        self._orig_xlim = None
        self._drag_rect = None
        self._replot(keep_zoom=False)

    def _on_press(self, event):
        if event.inaxes != self._ax:
            return
        # Double-click on blank area resets zoom
        if event.dblclick:
            self._reset_zoom()
            return
        self._drag_start = event.xdata
        self._drag_rect = None

    def _on_motion(self, event):
        if self._drag_start is None or event.inaxes != self._ax:
            return
        if event.xdata is None:
            return
        # Remove previous drag rect
        for r in list(self._ax.patches):
            if getattr(r, "_is_zoom_rect", False):
                r.remove()
        # Draw new drag rectangle (x-range only, full y-range)
        ymin, ymax = self._ax.get_ylim()
        x0, x1 = self._drag_start, event.xdata
        from matplotlib.patches import Rectangle
        rect = Rectangle((min(x0, x1), ymin), abs(x1 - x0), ymax - ymin,
                         facecolor="grey", alpha=0.2, edgecolor="grey",
                         linestyle="--", linewidth=0.8)
        rect._is_zoom_rect = True
        self._ax.add_patch(rect)
        self._canvas.draw_idle()

    def _on_release(self, event):
        if self._drag_start is None:
            return
        if event.inaxes != self._ax or event.xdata is None:
            self._drag_start = None
            return
        x0, x1 = self._drag_start, event.xdata
        self._drag_start = None

        # Remove drag rect
        for r in list(self._ax.patches):
            if getattr(r, "_is_zoom_rect", False):
                r.remove()

        # Ignore tiny drags
        if abs(x1 - x0) < 0.05:
            self._canvas.draw_idle()
            return

        # Store original limits on first zoom
        if self._orig_xlim is None:
            self._orig_xlim = self._ax.get_xlim()

        new_xlim = (max(x0, x1), min(x0, x1))  # inverted axis: larger = left
        self._ax.set_xlim(new_xlim)
        self._canvas.draw()
