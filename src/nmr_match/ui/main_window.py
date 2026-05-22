"""Main window for NMR spectral screening tool."""

import csv
import os
from pathlib import Path

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLineEdit, QLabel, QProgressBar,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QFileDialog, QMessageBox, QGroupBox, QSplitter,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

from ..utils.config import load_config, AppConfig
from .worker import MatchWorker


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("核磁谱图筛查工具 v1.0")
        self.setMinimumSize(900, 650)
        self.resize(1100, 750)

        self._config: AppConfig | None = None
        self._worker: MatchWorker | None = None
        self._results_data: list[dict] = []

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
        table_layout.addWidget(self._table)

        main_layout.addWidget(table_group, 1)

    # ── Config ────────────────────────────────────────────

    def _project_root(self) -> Path:
        """Find the project root directory."""
        return Path(__file__).parent.parent.parent.parent

    def _load_config(self):
        root = self._project_root()
        paths = [
            Path("config/default.yaml"),
            root / "config" / "default.yaml",
        ]
        for p in paths:
            if p.exists():
                try:
                    self._config = load_config(str(p))
                    self._status_label.setText(f"配置已加载: {p}")
                    # Set default library path
                    default_lib = root / "data" / "library"
                    if default_lib.is_dir():
                        self._lib_edit.setText(str(default_lib))
                    return
                except Exception as e:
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

    def _on_sample_done(self, name: str, results: list):
        if results:
            top = results[0]
            self._status_label.setText(
                f"完成: {name} — 最佳匹配: {top.compound_name} (得分 {top.composite_score:.4f})"
            )
        else:
            self._status_label.setText(f"完成: {name} — 无匹配")

    def _on_finished(self, all_results: list[dict]):
        self._results_data = all_results
        self._start_btn.setEnabled(True)
        self._progress.setVisible(False)
        self._export_btn.setEnabled(True)

        # Populate table
        self._table.setRowCount(0)
        row = 0
        for sample_entry in all_results:
            name = sample_entry["sample"]
            matches = sample_entry.get("results", [])

            if sample_entry.get("error"):
                self._table.insertRow(row)
                self._table.setItem(row, 0, QTableWidgetItem("-"))
                self._table.setItem(row, 1, QTableWidgetItem(name))
                self._table.setItem(row, 2, QTableWidgetItem("ERROR"))
                item = QTableWidgetItem(sample_entry["error"])
                item.setForeground(Qt.GlobalColor.red)
                self._table.setItem(row, 3, item)
                row += 1
            elif not matches:
                self._table.insertRow(row)
                self._table.setItem(row, 0, QTableWidgetItem("-"))
                self._table.setItem(row, 1, QTableWidgetItem(name))
                self._table.setItem(row, 2, QTableWidgetItem("-"))
                self._table.setItem(row, 3, QTableWidgetItem("无匹配"))
                row += 1
            else:
                for m in matches:
                    if m.composite_score < 0.80:
                        continue
                    self._table.insertRow(row)
                    self._table.setItem(row, 0, QTableWidgetItem(str(m.rank)))

                    # Compound name
                    name_item = QTableWidgetItem(m.compound_name)
                    self._table.setItem(row, 1, name_item)

                    # Identifier (use compound name as CAS placeholder)
                    id_item = QTableWidgetItem(m.compound_name)
                    self._table.setItem(row, 2, id_item)

                    # Score with color coding
                    score = m.composite_score
                    score_item = QTableWidgetItem(f"{score:.4f}")
                    if score >= 0.80:
                        score_item.setForeground(Qt.GlobalColor.darkGreen)
                    elif score >= 0.60:
                        score_item.setForeground(Qt.GlobalColor.darkYellow)
                    else:
                        score_item.setForeground(Qt.GlobalColor.darkRed)
                    self._table.setItem(row, 3, score_item)

                    row += 1

        # Count summary
        matched_hi = sum(1 for e in all_results
                        if e.get("results") and not e.get("error")
                        and any(m.composite_score >= 0.80 for m in e["results"]))
        errors = sum(1 for e in all_results if e.get("error"))
        self._status_label.setText(
            f"筛查完成 — {len(all_results)} 样品: "
            f"{matched_hi} 高置信度匹配 (>=0.80), {errors} 错误"
            f" | 表格仅显示 >=0.80 的结果"
        )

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
                writer = csv.writer(f)
                writer.writerow(["样品", "排名", "化合物名", "标识符", "得分", "峰数"])
                for entry in self._results_data:
                    name = entry["sample"]
                    n_peaks = entry.get("n_peaks", 0)
                    matches = entry.get("results", [])
                    if entry.get("error"):
                        writer.writerow([name, "-", "ERROR", "", entry["error"], n_peaks])
                    elif not matches:
                        writer.writerow([name, "-", "无匹配", "", "", n_peaks])
                    else:
                        for m in matches:
                            writer.writerow([
                                name, m.rank, m.compound_name,
                                m.compound_name,  # identifier placeholder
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
