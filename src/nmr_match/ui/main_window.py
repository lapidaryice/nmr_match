"""Main window for NMR spectral screening tool."""

import csv
import os
import sys
from pathlib import Path

import numpy as np
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLineEdit, QLabel, QProgressBar,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QFileDialog, QMessageBox, QGroupBox, QSplitter,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

from ..utils.config import load_config, AppConfig
from ..library.store import LibraryStore, LibraryStoreConfig
from .worker import MatchWorker
from .spectrum_viewer import SpectrumOverlayDialog


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("核磁谱图筛查工具 v1.1")
        self.setMinimumSize(900, 650)
        self.resize(1100, 750)

        self._config: AppConfig | None = None
        self._worker: MatchWorker | None = None
        self._results_data: list[dict] = []
        self._lib_path: str = ""
        self._row_data: dict[int, tuple] = {}  # row -> (sample_name, query_data)
        self._viewer: SpectrumOverlayDialog | None = None

        self._setup_ui()
        self._load_config()

    # ── UI Setup ──────────────────────────────────────────

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # ── File selection group ──
        file_group = QGroupBox("路径设置")
        file_layout = QVBoxLayout(file_group)

        # Unknown folder row
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("未知谱文件夹:"))
        self._unknown_edit = QLineEdit()
        self._unknown_edit.setPlaceholderText("选择包含 Bruker 原始数据的文件夹...")
        self._unknown_edit.setReadOnly(True)
        row1.addWidget(self._unknown_edit, 1)
        btn_unknown = QPushButton("选择...")
        btn_unknown.clicked.connect(self._select_unknown_dir)
        row1.addWidget(btn_unknown)
        file_layout.addLayout(row1)

        # Library row
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("标准谱数据库:"))
        self._lib_edit = QLineEdit()
        self._lib_edit.setPlaceholderText("选择 .h5 谱库文件...")
        self._lib_edit.setReadOnly(True)
        row2.addWidget(self._lib_edit, 1)
        btn_lib = QPushButton("选择...")
        btn_lib.clicked.connect(self._select_library)
        row2.addWidget(btn_lib)
        file_layout.addLayout(row2)

        main_layout.addWidget(file_group)

        # ── Action buttons ──
        action_layout = QHBoxLayout()
        self._start_btn = QPushButton("开始筛查")
        self._start_btn.setMinimumHeight(36)
        self._start_btn.setFont(QFont("", 11, QFont.Weight.Bold))
        self._start_btn.clicked.connect(self._start_screening)
        action_layout.addWidget(self._start_btn)

        self._export_btn = QPushButton("导出结果 (CSV)")
        self._export_btn.setEnabled(False)
        self._export_btn.clicked.connect(self._export_csv)
        action_layout.addWidget(self._export_btn)
        main_layout.addLayout(action_layout)

        # ── Progress bar ──
        self._progress = QProgressBar()
        self._progress.setVisible(False)
        main_layout.addWidget(self._progress)

        # Status label
        self._status_label = QLabel("就绪")
        main_layout.addWidget(self._status_label)

        # ── Results table ──
        table_group = QGroupBox("匹配结果")
        table_layout = QVBoxLayout(table_group)

        self._table = QTableWidget()
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(["排名", "化合物名", "标识符", "相似度得分"])
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._table.setColumnWidth(0, 50)
        self._table.setColumnWidth(2, 180)
        self._table.setColumnWidth(3, 90)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSortingEnabled(False)
        self._table.cellDoubleClicked.connect(self._on_cell_double_clicked)
        table_layout.addWidget(self._table)

        main_layout.addWidget(table_group, 1)

    # ── Config ────────────────────────────────────────────

    def _base_path(self) -> Path:
        """Return the base directory for bundled resources.

        Works in dev mode and PyInstaller one-folder mode.
        """
        if getattr(sys, 'frozen', False):
            if hasattr(sys, '_MEIPASS'):
                return Path(sys._MEIPASS)
            return Path(sys.executable).parent / "_internal"
        return Path(__file__).parent.parent.parent.parent

    def _load_config(self):
        base = self._base_path()
        paths = [
            base / "config" / "default.yaml",
            Path("config/default.yaml"),
            Path(__file__).parent.parent.parent.parent / "config" / "default.yaml",
        ]
        for p in paths:
            if p.exists():
                try:
                    self._config = load_config(str(p))
                    self._status_label.setText(f"配置已加载: {p}")
                    default_lib = base / "data" / "library" / "standards.h5"
                    if default_lib.exists():
                        self._lib_edit.setText(str(default_lib))
                    return
                except Exception:
                    pass
        self._status_label.setText("警告: 未找到配置文件，使用默认参数")
        self._config = AppConfig()

    # ── Slots ─────────────────────────────────────────────

    def _select_unknown_dir(self):
        path = QFileDialog.getExistingDirectory(
            self, "选择未知谱文件夹",
            str(Path.home())
        )
        if path:
            self._unknown_edit.setText(path)

    def _select_library(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择标准谱数据库",
            str(Path.home()),
            "HDF5 文件 (*.h5);;所有文件 (*)"
        )
        if path:
            self._lib_edit.setText(path)

    def _start_screening(self):
        unknown_dir = self._unknown_edit.text().strip()
        lib_path = self._lib_edit.text().strip()

        # Validation
        if not unknown_dir:
            QMessageBox.warning(self, "路径错误", "请先选择未知谱文件夹。")
            return
        if not os.path.isdir(unknown_dir):
            QMessageBox.warning(self, "路径错误",
                                f"文件夹不存在:\n{unknown_dir}")
            return
        if not lib_path:
            QMessageBox.warning(self, "路径错误", "请先选择标准谱数据库文件。")
            return
        if not os.path.isfile(lib_path):
            QMessageBox.warning(self, "路径错误",
                                f"文件不存在:\n{lib_path}")
            return

        # Reset state
        self._results_data = []
        self._row_data = {}
        self._lib_path = lib_path
        self._table.setRowCount(0)
        self._export_btn.setEnabled(False)
        self._start_btn.setEnabled(False)
        self._status_label.setText("正在筛查...")

        # Setup progress
        self._progress.setVisible(True)
        self._progress.setMaximum(0)  # indeterminate for per-candidate

        # Start worker
        self._worker = MatchWorker(unknown_dir, lib_path, self._config)
        self._worker.sample_progress.connect(self._on_sample_progress)
        self._worker.sample_done.connect(self._on_sample_done)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_sample_progress(self, current: int, total: int):
        self._progress.setMaximum(total)
        self._progress.setValue(current)
        self._status_label.setText(f"处理样品 {current}/{total}...")

    def _on_sample_done(self, name: str, results: list,
                         ppm_scale=None, spec_data=None):
        """Show each matched sample in the table as it completes."""
        # Show matches above threshold (lowered for predicted libraries)
        hi_matches = [r for r in results if r.composite_score >= 0.40]
        if not hi_matches:
            self._status_label.setText(f"完成: {name} — 无高置信度匹配")
            return

        self._status_label.setText(
            f"完成: {name} → {hi_matches[0].compound_name} (得分 {hi_matches[0].composite_score:.4f})"
        )

        for m in hi_matches:
            row = self._table.rowCount()
            self._table.insertRow(row)
            self._table.setItem(row, 0, QTableWidgetItem(str(row + 1)))
            name_item = QTableWidgetItem(f"{name}  →  {m.compound_name}")
            self._table.setItem(row, 1, name_item)
            id_item = QTableWidgetItem(m.compound_name)
            self._table.setItem(row, 2, id_item)
            score_item = QTableWidgetItem(f"{m.composite_score:.4f}")
            score_item.setForeground(Qt.GlobalColor.darkGreen)
            self._table.setItem(row, 3, score_item)

            # Store query spectrum data for overlay
            self._row_data[row] = (name, m.entry_id, ppm_scale, spec_data)

    def _on_finished(self, all_results: list[dict]):
        self._results_data = all_results
        self._start_btn.setEnabled(True)
        self._progress.setVisible(False)
        self._export_btn.setEnabled(True)

        # Count summary
        hi_matches = sum(1 for e in all_results
                        if e.get("results") and not e.get("error")
                        and any(m.composite_score >= 0.80 for m in e["results"]))
        errors = sum(1 for e in all_results if e.get("error"))
        unmatched = len(all_results) - hi_matches - errors

        # Log error details
        error_samples = [e for e in all_results if e.get("error")]
        if error_samples:
            for e in error_samples:
                print(f"ERROR: {e['sample']}: {e['error']}")

        self._status_label.setText(
            f"筛查完成 — {len(all_results)} 样品: "
            f"{hi_matches} 匹配 (>=0.80), "
            f"{unmatched} 无高置信度匹配, "
            f"{errors} 错误"
        )

    def _on_cell_double_clicked(self, row: int, col: int):
        """Open spectrum overlay when a result row is double-clicked."""
        if row not in self._row_data:
            return
        sample_name, entry_id, q_ppm, q_spec = self._row_data[row]
        if q_ppm is None or q_spec is None:
            QMessageBox.warning(self, "无法显示", "该样品的谱图数据不可用。")
            return

        # Read standard spectrum from library
        try:
            store = LibraryStore(LibraryStoreConfig(library_path=Path(self._lib_path)))
            store.open("r")
            lib_entry = store.read_entry(entry_id)
            lib_name = lib_entry.source_metadata.get("name", entry_id)
            lib_spec_data = store.read_spectrum(entry_id)
            store.close()

            if lib_spec_data is None:
                QMessageBox.warning(self, "无法显示",
                                    f"标准品 {lib_name} 的谱图数据未存储在库中。\n"
                                    "请用最新代码重建谱库。")
                return
        except Exception as e:
            QMessageBox.warning(self, "读取失败", f"无法读取标准谱图: {e}")
            return

        # Show overlay
        if self._viewer is None:
            self._viewer = SpectrumOverlayDialog(self)
        self._viewer.set_data(
            sample_name, q_ppm, q_spec,
            lib_name, lib_spec_data["ppm_scale"], lib_spec_data["real_data"]
        )
        self._viewer.show()
        self._viewer.raise_()

    def _on_error(self, message: str):
        self._start_btn.setEnabled(True)
        self._progress.setVisible(False)
        QMessageBox.critical(self, "错误", message)

    def _export_csv(self):
        if not self._results_data:
            QMessageBox.information(self, "提示", "没有可导出的数据。")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "导出结果", "screening_results.csv",
            "CSV 文件 (*.csv);;所有文件 (*)"
        )
        if not path:
            return

        try:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f, quoting=csv.QUOTE_ALL)  # text format
                writer.writerow(["样品", "排名", "化合物名", "标识符", "得分", "峰数"])
                for entry in self._results_data:
                    name = entry["sample"]
                    n_peaks = str(entry.get("n_peaks", 0))
                    matches = entry.get("results", [])
                    if entry.get("error"):
                        continue  # skip errors
                    for m in matches:
                        if m.composite_score < 0.80:
                            continue
                        writer.writerow([
                            name, str(m.rank), m.compound_name,
                            m.compound_name,
                            f"{m.composite_score:.4f}", n_peaks,
                        ])
            QMessageBox.information(self, "导出成功", f"结果已保存到:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", str(e))


def main():
    import sys
    from PyQt6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Apply a simple stylesheet for readability
    app.setStyleSheet("""
        QGroupBox { font-weight: bold; }
        QTableWidget { font-size: 13px; }
    """)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
