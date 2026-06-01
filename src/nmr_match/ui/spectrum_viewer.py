"""Spectrum overlay viewer with X-drag zoom and Y-scroll scaling."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout,
                              QPushButton, QLabel, QCheckBox)
from PyQt6.QtCore import Qt


class SpectrumOverlayDialog(QDialog):
    """Overlaid spectrum comparison with interactive zoom.

    - Drag horizontally to zoom X-axis (ppm range).
    - Scroll mouse wheel to scale Y-axis amplitude.
    - Checkboxes control which spectrum the Y-scroll affects.
    - "恢复全图" button or double-click resets all zoom/scale.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("谱图叠加对比")
        self.setMinimumSize(900, 550)
        self.resize(1000, 600)

        layout = QVBoxLayout(self)

        # Matplotlib canvas
        self._figure = Figure(figsize=(8, 5), dpi=100)
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._ax = self._figure.add_subplot(111)
        layout.addWidget(self._canvas, 1)

        # Hint
        hint = QLabel("横轴: 拖拽框选放大 | 纵轴: 滚轮缩放 | 双击空白 恢复全图")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet("color: #666; font-size: 11px;")
        layout.addWidget(hint)

        # Controls row
        ctrl = QHBoxLayout()

        self._norm_cb = QCheckBox("归一化")
        self._norm_cb.setChecked(True)
        self._norm_cb.stateChanged.connect(self._replot)
        ctrl.addWidget(self._norm_cb)

        ctrl.addWidget(QLabel("  |  纵轴缩放:"))

        self._q_scale_cb = QCheckBox("样品")
        self._q_scale_cb.setChecked(True)
        self._q_scale_cb.stateChanged.connect(self._replot)
        ctrl.addWidget(self._q_scale_cb)

        self._l_scale_cb = QCheckBox("标准")
        self._l_scale_cb.setChecked(True)
        self._l_scale_cb.stateChanged.connect(self._replot)
        ctrl.addWidget(self._l_scale_cb)

        self._diff_cb = QCheckBox("差谱")
        self._diff_cb.stateChanged.connect(self._replot)
        ctrl.addWidget(self._diff_cb)

        ctrl.addStretch()

        reset_btn = QPushButton("恢复全图")
        reset_btn.clicked.connect(self._reset_all)
        ctrl.addWidget(reset_btn)

        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.close)
        ctrl.addWidget(close_btn)
        layout.addLayout(ctrl)

        # State
        self._query_data = None
        self._lib_data = None
        self._query_name = ""
        self._lib_name = ""
        self._orig_xlim = None
        self._drag_start = None
        self._query_scale = 1.0
        self._lib_scale = 1.0

        # Events
        self._canvas.mpl_connect("button_press_event", self._on_press)
        self._canvas.mpl_connect("button_release_event", self._on_release)
        self._canvas.mpl_connect("motion_notify_event", self._on_motion)
        self._canvas.mpl_connect("scroll_event", self._on_scroll)

    # ── Public ────────────────────────────────────────────

    def set_data(self, query_name: str, query_ppm: np.ndarray,
                 query_spec: np.ndarray, lib_name: str,
                 lib_ppm: np.ndarray, lib_spec: np.ndarray):
        self._query_name = query_name
        self._lib_name = lib_name
        self._query_data = (query_ppm, query_spec)
        self._lib_data = (lib_ppm, lib_spec)
        self._reset_all()

    # ── Plot ──────────────────────────────────────────────

    def _replot(self, keep_zoom=False):
        if self._query_data is None or self._lib_data is None:
            return

        current_xlim = self._ax.get_xlim() if keep_zoom else None

        self._ax.clear()
        q_ppm, q_spec = self._query_data
        l_ppm, l_spec = self._lib_data

        # Apply Y-scale multipliers
        q_spec = q_spec * self._query_scale
        l_spec = l_spec * self._lib_scale

        if self._norm_cb.isChecked():
            q_max = np.max(q_spec)
            l_max = np.max(l_spec)
            if q_max > 0:
                q_spec = q_spec / q_max
            if l_max > 0:
                l_spec = l_spec / l_max

        self._ax.plot(q_ppm, q_spec, color="#2196F3", linewidth=0.8,
                      label=f"样品: {self._query_name} (x{self._query_scale:.1f})",
                      alpha=0.8)

        offset = -0.15 * np.max(l_spec) if self._norm_cb.isChecked() else 0
        self._ax.plot(l_ppm, l_spec + offset, color="#F44336", linewidth=0.8,
                      label=f"标准: {self._lib_name} (x{self._lib_scale:.1f})",
                      alpha=0.8)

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
        ylabel = "Intensity"
        if self._norm_cb.isChecked():
            ylabel += " (normalized)"
        if self._query_scale != 1.0 or self._lib_scale != 1.0:
            ylabel += f" [Qx{self._query_scale:.1f} Lx{self._lib_scale:.1f}]"
        self._ax.set_ylabel(ylabel)
        self._ax.legend(loc="upper right", fontsize=8)
        self._ax.set_title(f"样品: {self._query_name}  vs  标准: {self._lib_name}",
                           fontsize=10)

        if current_xlim is not None:
            self._ax.set_xlim(current_xlim)

        self._figure.tight_layout()
        self._canvas.draw()

    # ── X-axis Zoom (drag) ────────────────────────────────

    def _reset_all(self):
        self._orig_xlim = None
        self._drag_start = None
        self._query_scale = 1.0
        self._lib_scale = 1.0
        self._replot(keep_zoom=False)

    def _on_press(self, event):
        if event.inaxes != self._ax:
            return
        if event.dblclick:
            self._reset_all()
            return
        self._drag_start = event.xdata

    def _on_motion(self, event):
        if self._drag_start is None or event.inaxes != self._ax or event.xdata is None:
            return
        for r in list(self._ax.patches):
            if getattr(r, "_is_zoom_rect", False):
                r.remove()
        ymin, ymax = self._ax.get_ylim()
        x0, x1 = self._drag_start, event.xdata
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
        for r in list(self._ax.patches):
            if getattr(r, "_is_zoom_rect", False):
                r.remove()
        if abs(x1 - x0) < 0.05:
            self._canvas.draw_idle()
            return
        if self._orig_xlim is None:
            self._orig_xlim = self._ax.get_xlim()
        self._ax.set_xlim((max(x0, x1), min(x0, x1)))
        self._canvas.draw()

    # ── Y-axis Scale (scroll) ─────────────────────────────

    def _on_scroll(self, event):
        if event.inaxes != self._ax:
            return
        factor = 1.3 if event.button == "up" else 0.77  # 1.3 / 0.77 ≈ reciprocal

        if self._q_scale_cb.isChecked():
            self._query_scale *= factor
        if self._l_scale_cb.isChecked():
            self._lib_scale *= factor

        # Clamp to reasonable range
        self._query_scale = max(0.05, min(20.0, self._query_scale))
        self._lib_scale = max(0.05, min(20.0, self._lib_scale))

        self._replot(keep_zoom=True)
