import sys
import os
import time
import glob
import re
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from PIL import Image
from scipy import ndimage
from scipy.stats import gaussian_kde, gamma, rayleigh

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QPushButton, QFileDialog, QLabel, QComboBox,
    QSplitter, QGroupBox, QFormLayout, QDoubleSpinBox, QSpinBox,
    QCheckBox, QMessageBox, QDialog, QScrollArea, QProgressDialog,
    QLineEdit
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal

import parameters
import fitting
from fitting import compute_track_cve, compute_pooled_sigma2

try:
    from .spatial_map_tab import SpatialMapTab
except ImportError:
    from spatial_map_tab import SpatialMapTab

try:
    from .single_field_inspector_tab import SingleFieldInspectorTab
except ImportError:
    from single_field_inspector_tab import SingleFieldInspectorTab
    
try:
    from .studio_cell_analyser import CellAnalyserTab
except ImportError:
    from studio_cell_analyser import CellAnalyserTab
    
try:
    from .studio_foci_tracker import FociTrackerTab
except ImportError:
    from studio_foci_tracker import FociTrackerTab


# =========================================================================
# BACKGROUND WORKER THREAD FOR RESPONSIVE MODEL FITTING
# =========================================================================

class FitWorkerThread(QThread):
    """Runs jump distance or diffusion MLE fitting in a background thread with cancellation."""
    progress_signal = pyqtSignal(int, int, str)
    finished_signal = pyqtSignal(list)
    error_signal = pyqtSignal(str)

    def __init__(
        self,
        fit_type,
        data,
        max_comp,
        dt=None,
        loc_error=0.0,
        model_type=None,
        fix_d_static=False,
        d_static=0.045,
        fix_shape=False,
        shape_val=4.0,
        n_bootstrap=100,
        parent=None,
    ):
        super().__init__(parent)
        self.fit_type = fit_type  # 'diffusion' or 'jump'
        self.data = data
        self.max_comp = max_comp
        self.dt = dt
        self.loc_error = loc_error
        self.model_type = model_type
        self.fix_d_static = fix_d_static
        self.d_static = d_static
        self.fix_shape = fix_shape
        self.shape_val = shape_val
        self.n_bootstrap = n_bootstrap
        self._is_canceled = False

    def cancel(self):
        self._is_canceled = True

    def is_canceled(self):
        return self._is_canceled

    def run(self):
        try:
            results = []
            for k in range(1, self.max_comp + 1):
                if self._is_canceled:
                    break
                self.progress_signal.emit(
                    k - 1,
                    self.max_comp,
                    f"Fitting component {k} of {self.max_comp}..."
                )

                def _boot_progress(b_cur, b_tot, comp=k):
                    self.progress_signal.emit(
                        comp - 1,
                        self.max_comp,
                        f"Component {comp}/{self.max_comp}: bootstrap {b_cur}/{b_tot}..."
                    )

                if self.fit_type == 'diffusion':
                    res = fitting.fit_gamma_diffusion_mle(
                        self.data,
                        num_components=k,
                        fix_d_static=self.fix_d_static,
                        d_static=self.d_static,
                        fix_shape=self.fix_shape,
                        shape_val=self.shape_val,
                        n_bootstrap=self.n_bootstrap,
                        cancel_check=self.is_canceled,
                        progress_callback=_boot_progress,
                    )
                elif self.fit_type == 'jump':
                    res = fitting.fit_jump_distances_mle(
                        self.data,
                        dt=self.dt,
                        num_components=k,
                        loc_error=self.loc_error,
                        model_type=self.model_type,
                        fix_d_static=self.fix_d_static,
                        d_static=self.d_static,
                        n_bootstrap=self.n_bootstrap,
                        cancel_check=self.is_canceled,
                        progress_callback=_boot_progress,
                    )
                else:
                    res = None

                if self._is_canceled:
                    break

                if res:
                    results.append(res)

            if not self._is_canceled:
                self.progress_signal.emit(self.max_comp, self.max_comp, "Fitting completed.")
                self.finished_signal.emit(results)
        except InterruptedError:
            pass
        except Exception as e:
            self.error_signal.emit(str(e))


# =========================================================================
# CUSTOM INPUT CONTROLS PREVENTING ACCIDENTAL SCROLLING
# =========================================================================

class NoScrollSpinBox(QSpinBox):
    """QSpinBox that ignores mouse wheel scrolling unless explicitly focused by clicking."""
    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class NoScrollDoubleSpinBox(QDoubleSpinBox):
    """QDoubleSpinBox that ignores mouse wheel scrolling unless explicitly focused by clicking."""
    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class NoScrollComboBox(QComboBox):
    """QComboBox that ignores mouse wheel scrolling unless explicitly focused by clicking."""
    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class ConfigSelectionDialog(QDialog):
    """Pop-up dialog asking user to select a config file when conflicts exist."""
    def __init__(self, config_file_map, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Conflicting Configuration Files Found")
        self.setMinimumWidth(580)

        self.config_file_map = config_file_map

        layout = QVBoxLayout(self)

        lbl = QLabel(
            "<b>Multiple configuration files were found with conflicting parameters.</b><br>"
            "Please select which configuration file to apply:"
        )
        lbl.setWordWrap(True)
        layout.addWidget(lbl)

        self.combo = NoScrollComboBox()
        self.combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        for filepath, cfg in config_file_map.items():
            rel_path = os.path.relpath(filepath)
            details = []
            if 'pixel_size' in cfg:
                details.append(f"Pixel: {cfg['pixel_size']} μm")
            if 'frame_time' in cfg:
                details.append(f"Frame: {cfg['frame_time']} ms")
            if 'alex' in cfg:
                details.append(f"ALEX: {cfg['alex']}")
            if 'localisation_precision' in cfg:
                details.append(f"Loc Prec: {cfg['localisation_precision']} μm")
            if 'channel' in cfg:
                details.append(f"Channel: {cfg['channel']}")

            summary = ", ".join(details) if details else "No recognized parameters"
            label = f"{rel_path}  ({summary})"
            self.combo.addItem(label, userData=filepath)

        layout.addWidget(self.combo)

        btn_box = QHBoxLayout()
        btn_ok = QPushButton("Apply Selected Config")
        btn_ok.clicked.connect(self.accept)
        btn_box.addStretch()
        btn_box.addWidget(btn_ok)
        layout.addLayout(btn_box)

    def get_selected_filepath(self):
        return self.combo.currentData()


class MplCanvas(FigureCanvasQTAgg):
    """Reusable Matplotlib Canvas widget."""
    def __init__(self, parent=None, width=6, height=5, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super(MplCanvas, self).__init__(self.fig)


class ResultsViewerTab(QWidget):
    INTENSITY_PLOT_CHOICES = [
        ("Spot Intensity Histogram", "spot_hist"),
        ("Trajectory Mean Intensity Histogram", "traj_hist"),
        ("Log10(Spot Intensity) vs Frame Number", "scatter"),
        ("Field iSingle Peaks Boxplot", "boxplot"),
        ("Spot Precision Histogram", "spot_precision_hist"),
        ("Track Length Histogram", "track_length_hist"),
        ("All Intensity / Track QC Plots", "all"),
        ("None (Disable Plotting)", "none"),
    ]

    def __init__(self, parent=None, root_dir="."):
        super().__init__(parent)
        self.parent = parent

        self.root_dir = os.path.abspath(root_dir) if root_dir else ""
        self.loc_precision = None  # μm
        self.config_channel = "Left Channel (L)"
        self.selected_config_path = None
        self._jump_binning_mode = "bin_size"  # "bin_size" (default, √2·σ or manual) or "num_bins"

        # Data containers
        self.trajectories_df = pd.DataFrame()
        self.linked_trajectories_df = pd.DataFrame()
        self.unlinked_trajectories_df = pd.DataFrame()
        self.colocalisation_pairs_df = pd.DataFrame()
        self._coloc_ready = False
        self.diffusion_summary_df = pd.DataFrame()
        self.precomputed_diff_coeff_map = {}  # global_track_id -> D from *_diff_coeff_data.tsv
        self.diff_loc_precision_map = {}      # global_track_id -> diffusion coeff loc precision
        self.radial_filter_circle = {}    # Saved radial filter circle geometry per field
        self.field_masks = {}             # field_name -> loaded mask info dict
        self.global_mask = None           # fallback/global mask info dict across fields
        self.applied_mask_pattern = ""
        self.field_dirs_map = {}  # field_name -> field_directory_path
        self.field_isingle_data = []  # Scanned field i_single values
        self.field_checkboxes = {}  # field_name -> QCheckBox for multi-field selection
        self.applied_selected_fields = []

        # Fitting results cache
        self.diff_fit_results = []   # List of fit dicts for diffusion models 1..N
        self.best_diff_model = None
        self.jump_fit_results = []   # List of fit dicts for jump distance models 1..N
        self.best_jump_model = None

        # Dirty flags per tab for lazy on-demand rendering
        self._tab_dirty = {}

        self.worker_thread = None
        self.progress_dialog = None

        self.init_ui()
        if self.root_dir and os.path.exists(self.root_dir):
            self.scan_and_load_directory()

    def _get_effective_loc_precision_um(self):
        """Returns localization precision in μm from config/calculated value if set, otherwise from the GUI spinbox."""
        if self.loc_precision is not None:
            return float(self.loc_precision)
        return float(self.spin_loc_prec.value()) / 1000.0

    def get_parameter_default(self, key: str, fallback):
        """Safely retrieves default attribute values directly from the parameters module."""
        if parameters is not None and hasattr(parameters, 'Parameters'):
            try:
                p = parameters.Parameters()
                val = getattr(p, key, fallback)
                return val if val is not None else fallback
            except Exception:
                pass
        return fallback

    def init_ui(self):
        default_pixel = self.get_parameter_default('pixel_size', 0.051)       # μm/px
        raw_frame_time = self.get_parameter_default('frame_time', 0.005)      # seconds
        default_exposure = raw_frame_time * 1000.0 if raw_frame_time < 1.0 else raw_frame_time  # convert to ms
        default_alex = self.get_parameter_default('ALEX', False)
        default_isingle = self.get_parameter_default('I_single', 10000.0)
        default_isingle_frac = self.get_parameter_default('isingle_fraction', 66.0)
        default_loc_prec = self.get_parameter_default('loc_precision', 40.0)
        self.loc_precision = float(default_loc_prec) / 1000.0
        default_jump_bin_width = float(np.sqrt(2.0) * self.loc_precision)

        main_layout = QHBoxLayout(self)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # ================= RIGHT SIDEBAR (SCROLLABLE OPTIONS PANELS) =================
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        sidebar = QWidget()
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(8, 8, 8, 8)
        sidebar_layout.setSpacing(10)

        # 1. Directory Info Group
        env_group = QGroupBox("Directory Info")
        env_layout = QFormLayout()
        env_layout.setVerticalSpacing(6)
        self.lbl_root_dir = QLabel(self.root_dir or "No directory selected")
        self.lbl_root_dir.setWordWrap(True)
        self.lbl_root_dir.setStyleSheet("font-size: 10px; color: #444;")

        self.btn_rescan = QPushButton("Rescan Directory")
        self.btn_rescan.clicked.connect(self.scan_and_load_directory)
        self.btn_change_dir = QPushButton("Open Directory...")
        self.btn_change_dir.clicked.connect(self.select_new_directory)

        env_layout.addRow("Target:", self.lbl_root_dir)
        env_layout.addRow(self.btn_rescan)
        env_layout.addRow(self.btn_change_dir)
        env_group.setLayout(env_layout)
        sidebar_layout.addWidget(env_group)

        # 2. Dataset & Channel Filter
        filter_group = QGroupBox("Sample & Channel Selection")
        filter_layout = QFormLayout()
        filter_layout.setVerticalSpacing(6)

        self.sample_selector = NoScrollComboBox()
        self.sample_selector.currentIndexChanged.connect(self.on_sample_changed)

        self.lbl_channel = QLabel("Channel View:")
        self.channel_selector = NoScrollComboBox()
        self.channel_selector.addItems(["Both Channels (Overlay)", "Left Channel (L)", "Right Channel (R)"])
        self.channel_selector.currentIndexChanged.connect(self.on_channel_changed)

        # Hide channel selector by default until multi-channel data is detected
        self.lbl_channel.setVisible(False)
        self.channel_selector.setVisible(False)

        filter_layout.addRow("Sample / Condition:", self.sample_selector)
        filter_layout.addRow(self.lbl_channel, self.channel_selector)
        filter_group.setLayout(filter_layout)
        sidebar_layout.addWidget(filter_group)

        # 3. Field Selection Dropdown & Multi-Field Checkbox Control
        self.field_group = QGroupBox("Field Selection")
        field_group_layout = QVBoxLayout()
        field_group_layout.setSpacing(6)

        field_form = QFormLayout()
        field_form.setVerticalSpacing(6)
        self.field_selector = NoScrollComboBox()
        self.field_selector.currentIndexChanged.connect(self.on_field_changed)
        field_form.addRow("Field Name:", self.field_selector)
        field_group_layout.addLayout(field_form)

        self.selected_fields_container = QWidget()
        sel_fields_layout = QVBoxLayout(self.selected_fields_container)
        sel_fields_layout.setContentsMargins(0, 4, 0, 0)
        sel_fields_layout.setSpacing(4)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        self.btn_select_all_fields = QPushButton("Select All")
        self.btn_select_all_fields.setStyleSheet("font-size: 10px; padding: 2px 6px;")
        self.btn_select_all_fields.clicked.connect(self.select_all_fields)

        self.btn_deselect_all_fields = QPushButton("Deselect All")
        self.btn_deselect_all_fields.setStyleSheet("font-size: 10px; padding: 2px 6px;")
        self.btn_deselect_all_fields.clicked.connect(self.deselect_all_fields)

        btn_row.addWidget(self.btn_select_all_fields)
        btn_row.addWidget(self.btn_deselect_all_fields)
        sel_fields_layout.addLayout(btn_row)

        self.fields_checkbox_scroll = QScrollArea()
        self.fields_checkbox_scroll.setWidgetResizable(True)
        self.fields_checkbox_scroll.setMaximumHeight(160)
        self.fields_checkbox_scroll.setStyleSheet("QScrollArea { border: 1px solid #ccc; border-radius: 3px; background: #fafafa; }")

        self.fields_checkbox_host = QWidget()
        self.fields_checkbox_layout = QVBoxLayout(self.fields_checkbox_host)
        self.fields_checkbox_layout.setContentsMargins(6, 4, 6, 4)
        self.fields_checkbox_layout.setSpacing(3)
        self.fields_checkbox_layout.addStretch()

        self.fields_checkbox_scroll.setWidget(self.fields_checkbox_host)
        sel_fields_layout.addWidget(self.fields_checkbox_scroll)

        self.btn_update_selected_fields = QPushButton("Update Selected Fields")
        self.btn_update_selected_fields.setStyleSheet(
            "font-weight: bold; background-color: #008080; color: white; padding: 5px;"
        )
        self.btn_update_selected_fields.clicked.connect(self.apply_selected_fields)
        sel_fields_layout.addWidget(self.btn_update_selected_fields)

        self.selected_fields_container.setVisible(False)
        field_group_layout.addWidget(self.selected_fields_container)

        self.field_group.setLayout(field_group_layout)
        sidebar_layout.addWidget(self.field_group)

        # 4. Acquisition Settings
        acq_group = QGroupBox("Acquisition Settings")
        acq_layout = QFormLayout()
        acq_layout.setVerticalSpacing(6)

        self.spin_pixel_size = NoScrollDoubleSpinBox()
        self.spin_pixel_size.setDecimals(4)
        self.spin_pixel_size.setRange(0.0001, 10.0)
        self.spin_pixel_size.setValue(default_pixel)
        self.spin_pixel_size.setSingleStep(0.005)
        self.spin_pixel_size.setSuffix(" μm/px")

        self.spin_exposure = NoScrollDoubleSpinBox()
        self.spin_exposure.setDecimals(3)
        self.spin_exposure.setRange(0.001, 10000.0)
        self.spin_exposure.setValue(default_exposure)
        self.spin_exposure.setSuffix(" ms")

        self.chk_alex = QCheckBox("ALEX Imaging (Alternating Excitation)")
        self.chk_alex.setChecked(default_alex)

        self.combo_estimator = NoScrollComboBox()
        self.combo_estimator.addItems([
            "Precomputed (*_diff_coeff_data.tsv)",
            "1-Step MSD (No Offset)",
            "1-Step MSD (Fixed loc_precision Offset)",
            "1-Step MSD (Track Spot Precision Offset)",
            "CVE (Unknown Loc. Error)",
            "CVE (2-Pass Pooled Loc. Error)",
            "CVE (Trajectory Spot Precision)",
            "CVE (Fixed Loc. Error)",
        ])

        self.spin_loc_prec = NoScrollDoubleSpinBox()
        self.spin_loc_prec.setDecimals(2)
        self.spin_loc_prec.setRange(0.0, 1000.0)
        self.spin_loc_prec.setValue(default_loc_prec)
        self.spin_loc_prec.setSuffix(" nm")
        self.spin_loc_prec.setToolTip(
            "1D localization precision σ (nm). Used for fixed MSD/CVE offsets, "
            "jump distance & MSD curve fitting, and sets jump histogram bin width to √2·σ."
        )

        self.combo_blur_r = NoScrollComboBox()
        self.combo_blur_r.addItem("Full Exposure (R = 1/6)", userData=1.0 / 6.0)
        self.combo_blur_r.addItem("ALEX Half-Cycle (R = 1/12)", userData=1.0 / 12.0)
        self.combo_blur_r.addItem("Stroboscopic / No Blur (R = 0)", userData=0.0)
        self.combo_blur_r.setEnabled(False)

        self.btn_calc_loc_prec = QPushButton("Calculate Loc. Precision from Trajectories")
        self.btn_calc_loc_prec.setStyleSheet(
            "font-weight: bold; background-color: #2e6da4; color: white; padding: 5px;"
        )
        self.btn_calc_loc_prec.setToolTip(
            "Computes median 1D localization precision σ from trajectory precision_x and precision_y columns, "
            "and sets the jump distance histogram bin width to √2·σ."
        )
        self.btn_calc_loc_prec.clicked.connect(self.calculate_loc_precision_from_trajectories)

        acq_layout.addRow("Pixel Size:", self.spin_pixel_size)
        acq_layout.addRow("Frame Interval:", self.spin_exposure)
        acq_layout.addRow(self.chk_alex)
        acq_layout.addRow("D Estimator:", self.combo_estimator)
        acq_layout.addRow("Loc. Precision (σ):", self.spin_loc_prec)
        acq_layout.addRow("Motion Blur (R):", self.combo_blur_r)
        acq_layout.addRow(self.btn_calc_loc_prec)
        acq_group.setLayout(acq_layout)
        sidebar_layout.addWidget(acq_group)

        # 5a. Track filtering (shared by every tab, always visible)
        track_group = QGroupBox("Track Filtering")
        track_layout = QFormLayout()
        track_layout.setVerticalSpacing(6)

        def _make_range_row(min_widget, max_widget):
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(4)
            sep = QLabel("–")
            sep.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row_layout.addWidget(min_widget, 1)
            row_layout.addWidget(sep)
            row_layout.addWidget(max_widget, 1)
            return row_widget

        # Track Length (Min / Max)
        self.spin_min_len = NoScrollSpinBox()
        self.spin_min_len.setRange(2, 10000)
        self.spin_min_len.setValue(4)
        self.spin_min_len.setToolTip("Minimum trajectory length in frames")

        self.spin_max_len = NoScrollSpinBox()
        self.spin_max_len.setRange(0, 10000)
        self.spin_max_len.setValue(0)
        self.spin_max_len.setSpecialValueText("Off")
        self.spin_max_len.setToolTip("Maximum trajectory length in frames (0 = Off)")

        # SNR Threshold (Min / Max)
        self.spin_min_snr = NoScrollDoubleSpinBox()
        self.spin_min_snr.setDecimals(1)
        self.spin_min_snr.setRange(0.0, 1000.0)
        self.spin_min_snr.setValue(0.0)
        self.spin_min_snr.setSingleStep(0.5)
        self.spin_min_snr.setSpecialValueText("Off")
        self.spin_min_snr.setToolTip("Minimum mean trajectory SNR (0.0 = Off)")

        self.spin_max_snr = NoScrollDoubleSpinBox()
        self.spin_max_snr.setDecimals(1)
        self.spin_max_snr.setRange(0.0, 1000.0)
        self.spin_max_snr.setValue(0.0)
        self.spin_max_snr.setSingleStep(0.5)
        self.spin_max_snr.setSpecialValueText("Off")
        self.spin_max_snr.setToolTip("Maximum mean trajectory SNR (0.0 = Off)")

        # Whole-Trajectory Frame Bounds (Start / End Frame)
        self.spin_start_frame = NoScrollSpinBox()
        self.spin_start_frame.setRange(0, 1000000)
        self.spin_start_frame.setValue(0)
        self.spin_start_frame.setToolTip("Minimum start frame for whole trajectories")

        self.spin_end_frame = NoScrollSpinBox()
        self.spin_end_frame.setRange(0, 1000000)
        self.spin_end_frame.setValue(1000000)
        self.spin_end_frame.setToolTip("Maximum end frame for whole trajectories")

        # Diffusion Coefficient Localisation Precision (Min / Max, μm²/s)
        self.spin_min_diff_loc_prec = NoScrollDoubleSpinBox()
        self.spin_min_diff_loc_prec.setDecimals(4)
        self.spin_min_diff_loc_prec.setRange(0.0, 100.0)
        self.spin_min_diff_loc_prec.setValue(0.0)
        self.spin_min_diff_loc_prec.setSingleStep(0.005)
        self.spin_min_diff_loc_prec.setSpecialValueText("Off")
        self.spin_min_diff_loc_prec.setToolTip(
            "Minimum diffusion coefficient localisation precision in μm²/s (0.0 = Off)"
        )

        self.spin_max_diff_loc_prec = NoScrollDoubleSpinBox()
        self.spin_max_diff_loc_prec.setDecimals(4)
        self.spin_max_diff_loc_prec.setRange(0.0, 100.0)
        self.spin_max_diff_loc_prec.setValue(0.0)
        self.spin_max_diff_loc_prec.setSingleStep(0.005)
        self.spin_max_diff_loc_prec.setSpecialValueText("Off")
        self.spin_max_diff_loc_prec.setToolTip(
            "Maximum diffusion coefficient localisation precision in μm²/s (0.0 = Off)"
        )

        # Spot Precision sqrt(x_prec^2 + y_prec^2) (Min / Max, nm)
        self.spin_min_spot_prec = NoScrollDoubleSpinBox()
        self.spin_min_spot_prec.setDecimals(2)
        self.spin_min_spot_prec.setRange(0.0, 10000.0)
        self.spin_min_spot_prec.setValue(0.0)
        self.spin_min_spot_prec.setSingleStep(1.0)
        self.spin_min_spot_prec.setSpecialValueText("Off")
        self.spin_min_spot_prec.setToolTip(
            "Minimum mean spot precision sqrt(precision_x^2 + precision_y^2) in nm (0.0 = Off)"
        )

        self.spin_max_spot_prec = NoScrollDoubleSpinBox()
        self.spin_max_spot_prec.setDecimals(2)
        self.spin_max_spot_prec.setRange(0.0, 10000.0)
        self.spin_max_spot_prec.setValue(0.0)
        self.spin_max_spot_prec.setSingleStep(1.0)
        self.spin_max_spot_prec.setSpecialValueText("Off")
        self.spin_max_spot_prec.setToolTip(
            "Maximum mean spot precision sqrt(precision_x^2 + precision_y^2) in nm (0.0 = Off)"
        )

        self.spin_max_radial_dist = NoScrollDoubleSpinBox()
        self.spin_max_radial_dist.setDecimals(1)
        self.spin_max_radial_dist.setRange(0.0, 100.0)
        self.spin_max_radial_dist.setValue(0.0)
        self.spin_max_radial_dist.setSingleStep(5.0)
        self.spin_max_radial_dist.setSuffix(" %")
        self.spin_max_radial_dist.setSpecialValueText("Off")
        self.spin_max_radial_dist.setToolTip(
            "Maximum mean radial distance from field center as % of field half-width (0.0 = Off)"
        )

        self.chk_remove_neg = QCheckBox("Remove Negative D (D ≤ 0): 0")
        self.chk_remove_neg.setChecked(False)

        # Mask Filtering Controls (Pattern / Prefix Search per Field Folder)
        self.chk_apply_mask = QCheckBox("Apply Mask Filter to Tracks")
        self.chk_apply_mask.setChecked(False)
        self.chk_apply_mask.stateChanged.connect(self.refresh_all_plots)
        
        self.chk_remove_radial_cells = QCheckBox(
            "Remove Entire Cells Crossing Radial Filter"
        )
        self.chk_remove_radial_cells.setChecked(False)
        self.chk_remove_radial_cells.stateChanged.connect(
            self.recalculate_and_refresh)

        mask_pattern_row = QWidget()
        mask_pattern_layout = QHBoxLayout(mask_pattern_row)
        mask_pattern_layout.setContentsMargins(0, 0, 0, 0)
        mask_pattern_layout.setSpacing(4)

        self.edit_mask_pattern = QLineEdit()
        self.edit_mask_pattern.setPlaceholderText("e.g. fits_stack or *mask*.tif")
        self.edit_mask_pattern.setToolTip(
            "Filename prefix or glob pattern searched inside each field's results folder"
        )
        self.edit_mask_pattern.returnPressed.connect(self.search_and_load_masks)

        self.btn_search_masks = QPushButton("Find")
        self.btn_search_masks.setMaximumWidth(50)
        self.btn_search_masks.clicked.connect(self.search_and_load_masks)

        self.btn_clear_mask = QPushButton("Clear")
        self.btn_clear_mask.setMaximumWidth(50)
        self.btn_clear_mask.clicked.connect(self.clear_mask_tif)

        mask_pattern_layout.addWidget(self.edit_mask_pattern, 1)
        mask_pattern_layout.addWidget(self.btn_search_masks)
        mask_pattern_layout.addWidget(self.btn_clear_mask)

        self.combo_mask_channel = NoScrollComboBox()
        self.combo_mask_channel.addItems(["Left Channel (L)", "Right Channel (R)"])
        self.combo_mask_channel.setCurrentIndex(0)
        self.combo_mask_channel.currentIndexChanged.connect(self.on_mask_channel_changed)

        self.lbl_mask_info = QLabel("No mask pattern set")
        self.lbl_mask_info.setWordWrap(True)
        self.lbl_mask_info.setStyleSheet("font-size: 10px; color: #555;")

        # SINGLE BUTTON TO APPLY ALL TRACK FILTERS IN THIS BOX
        self.btn_apply_track_filters = QPushButton("Apply Track Filters")
        self.btn_apply_track_filters.setStyleSheet("font-weight: bold; background-color: #008080; color: white; padding: 6px;")
        self.btn_apply_track_filters.clicked.connect(self.recalculate_and_refresh)

        track_layout.addRow("Track Length:", _make_range_row(self.spin_min_len, self.spin_max_len))
        track_layout.addRow("SNR Threshold:", _make_range_row(self.spin_min_snr, self.spin_max_snr))
        track_layout.addRow("Frame Bounds:", _make_range_row(self.spin_start_frame, self.spin_end_frame))
        track_layout.addRow("D Loc Prec (μm²/s):", _make_range_row(self.spin_min_diff_loc_prec, self.spin_max_diff_loc_prec))
        track_layout.addRow("Spot Prec (nm):", _make_range_row(self.spin_min_spot_prec, self.spin_max_spot_prec))
        track_layout.addRow("Max Radial Dist:", self.spin_max_radial_dist)
        track_layout.addRow(self.chk_remove_neg)
        track_layout.addRow(self.chk_apply_mask)
        track_layout.addRow(self.chk_remove_radial_cells)
        track_layout.addRow("Mask Pattern:", mask_pattern_row)
        track_layout.addRow("Mask Channel:", self.combo_mask_channel)
        track_layout.addRow(self.lbl_mask_info)
        track_layout.addRow(self.btn_apply_track_filters)
        self.btn_save_filters_config = QPushButton("Save Filters to Config")
        self.btn_save_filters_config.clicked.connect(self.save_filters_to_config)
        track_layout.addRow(self.btn_save_filters_config)
        track_group.setLayout(track_layout)
        sidebar_layout.addWidget(track_group)

        # 5a2. Optional trajectory colocalisation
        self.coloc_group = QGroupBox("Trajectory Colocalisation")
        coloc_layout = QFormLayout()
        self.spin_coloc_distance = NoScrollDoubleSpinBox()
        self.spin_coloc_distance.setRange(0.01, 100.0)
        self.spin_coloc_distance.setDecimals(2)
        self.spin_coloc_distance.setValue(2.0)
        self.spin_coloc_distance.setSuffix(" px")
        self.spin_coloc_frames = NoScrollSpinBox()
        self.spin_coloc_frames.setRange(1, 10000)
        self.spin_coloc_frames.setValue(3)
        self.spin_coloc_overlap = NoScrollDoubleSpinBox()
        self.spin_coloc_overlap.setRange(0.0, 1.0)
        self.spin_coloc_overlap.setDecimals(2)
        self.spin_coloc_overlap.setSingleStep(0.05)
        self.spin_coloc_overlap.setValue(0.75)
        self.spin_coloc_offset = NoScrollSpinBox()
        self.spin_coloc_offset.setRange(-1000, 1000)
        self.spin_coloc_offset.setValue(0)
        self.spin_coloc_offset.setToolTip("Compare L frame f with R frame f + offset")
        self.btn_colocalise = QPushButton("Colocalise Tracks")
        self.btn_colocalise.clicked.connect(self.colocalise_tracks)
        self.combo_coloc_population = NoScrollComboBox()
        self.combo_coloc_population.addItems([
            "Total Trajectories", "Linked Trajectories", "Unlinked Trajectories"
        ])
        self.combo_coloc_population.currentIndexChanged.connect(self._on_coloc_selection_changed)
        self.lbl_coloc_status = QLabel("Not run. Showing all trajectories.")
        self.lbl_coloc_status.setWordWrap(True)
        coloc_layout.addRow("Maximum Distance:", self.spin_coloc_distance)
        coloc_layout.addRow("Minimum Linked Frames:", self.spin_coloc_frames)
        coloc_layout.addRow("Minimum Gaussian Overlap:", self.spin_coloc_overlap)
        coloc_layout.addRow("R Frame Offset:", self.spin_coloc_offset)
        coloc_layout.addRow(self.btn_colocalise)
        coloc_layout.addRow("Trajectory Population:", self.combo_coloc_population)
        coloc_layout.addRow(self.lbl_coloc_status)
        self.coloc_group.setLayout(coloc_layout)
        sidebar_layout.addWidget(self.coloc_group)
        for widget in (self.spin_coloc_distance, self.spin_coloc_frames,
                       self.spin_coloc_overlap, self.spin_coloc_offset):
            widget.valueChanged.connect(self._invalidate_colocalisation)

        # 5b. iSINGLE TRACK FILTERING BOX
        # L and R channel cutoffs can be enabled independently.
        self.isingle_filter_group = QGroupBox("iSingle Track Filtering")
        isingle_layout = QFormLayout()
        isingle_layout.setVerticalSpacing(6)
        
        # ---------------------------------------------------------
        # LEFT / SINGLE CHANNEL
        # ---------------------------------------------------------
        self.chk_filter_intensity_L = QCheckBox(
            "Apply L iSingle Cutoff [0.5–1.5×]"
        )
        self.chk_filter_intensity_L.setChecked(False)
        self.chk_filter_intensity_L.setToolTip(
            "Filter Left Channel trajectories using the L-channel iSingle range "
            "0.5×iSingle to 1.5×iSingle. "
            "For single-channel data, this checkbox controls the iSingle filter."
        )
        
        self.lbl_isingle_L = QLabel("iSingle Value:")
        
        self.spin_isingle_L = NoScrollDoubleSpinBox()
        self.spin_isingle_L.setDecimals(1)
        self.spin_isingle_L.setRange(0.0, 1000000.0)
        self.spin_isingle_L.setValue(default_isingle)
        self.spin_isingle_L.setSingleStep(100.0)
        self.spin_isingle_L.setSuffix(" a.u.")
        self.spin_isingle_L.setToolTip(
            "Left/single-channel iSingle value used to define "
            "the trajectory intensity cutoff range."
        )
        
        # ---------------------------------------------------------
        # RIGHT CHANNEL
        # ---------------------------------------------------------
        self.chk_filter_intensity_R = QCheckBox(
            "Apply R iSingle Cutoff [0.5–1.5×]"
        )
        self.chk_filter_intensity_R.setChecked(False)
        self.chk_filter_intensity_R.setToolTip(
            "Filter Right Channel trajectories using the R-channel iSingle range "
            "0.5×iSingle to 1.5×iSingle."
        )
        
        self.lbl_isingle_R = QLabel("iSingle (R):")
        
        self.spin_isingle_R = NoScrollDoubleSpinBox()
        self.spin_isingle_R.setDecimals(1)
        self.spin_isingle_R.setRange(0.0, 1000000.0)
        self.spin_isingle_R.setValue(default_isingle)
        self.spin_isingle_R.setSingleStep(100.0)
        self.spin_isingle_R.setSuffix(" a.u.")
        self.spin_isingle_R.setToolTip(
            "Right-channel iSingle value used to define "
            "the trajectory intensity cutoff range."
        )
        
        # R controls are only relevant when multiple channels exist.
        self.chk_filter_intensity_R.setVisible(False)
        self.lbl_isingle_R.setVisible(False)
        self.spin_isingle_R.setVisible(False)
        
        isingle_layout.addRow(self.chk_filter_intensity_L)
        isingle_layout.addRow(self.lbl_isingle_L, self.spin_isingle_L)
        
        isingle_layout.addRow(self.chk_filter_intensity_R)
        isingle_layout.addRow(self.lbl_isingle_R, self.spin_isingle_R)
        
        self.isingle_filter_group.setLayout(isingle_layout)
        sidebar_layout.addWidget(self.isingle_filter_group)

        # 5c. Diffusion histogram controls (shown on the Diffusion tab)
        self.diff_hist_group = QGroupBox("Diffusion Histogram Controls")
        diff_layout = QFormLayout()
        diff_layout.setVerticalSpacing(6)
        
        self.spin_bin_size = NoScrollDoubleSpinBox()
        self.spin_bin_size.setRange(0.0001, 100.0)
        self.spin_bin_size.setDecimals(4)
        self.spin_bin_size.setValue(0.02)
        self.spin_bin_size.setSingleStep(0.005)
        self.spin_bin_size.setSuffix(" μm²/s")
        
        self.spin_bins = NoScrollSpinBox()
        self.spin_bins.setRange(5, 200)
        self.spin_bins.setValue(35)
        
        # Minimum displayed X-axis value for diffusion histogram.
        # 0 = automatic axis scaling.
        self.spin_diff_xmin = NoScrollDoubleSpinBox()
        self.spin_diff_xmin.setDecimals(3)
        self.spin_diff_xmin.setRange(0.0, 1000.0)
        self.spin_diff_xmin.setValue(0.0)
        self.spin_diff_xmin.setSingleStep(0.1)
        self.spin_diff_xmin.setSuffix(" μm²/s")
        self.spin_diff_xmin.setSpecialValueText("Auto")
        self.spin_diff_xmin.setToolTip(
            "Minimum displayed X-axis value for the diffusion coefficient histogram. "
            "Set to 0 for automatic scaling. This only changes the displayed axis "
            "and does not filter trajectories or affect model fitting."
        )
        
        # Maximum displayed X-axis value for diffusion histogram.
        # 0 = automatic axis scaling.
        self.spin_diff_xmax = NoScrollDoubleSpinBox()
        self.spin_diff_xmax.setDecimals(3)
        self.spin_diff_xmax.setRange(0.0, 1000.0)
        self.spin_diff_xmax.setValue(0.0)
        self.spin_diff_xmax.setSingleStep(0.1)
        self.spin_diff_xmax.setSuffix(" μm²/s")
        self.spin_diff_xmax.setSpecialValueText("Auto")
        self.spin_diff_xmax.setToolTip(
            "Maximum displayed X-axis value for the diffusion coefficient histogram. "
            "Set to 0 for automatic scaling. This only changes the displayed axis "
            "and does not filter trajectories or affect model fitting."
        )
        
        self.chk_log_scale = QCheckBox("Log10 Scale [log10(D)]")
        self.chk_log_scale.setChecked(False)
        
        self.chk_kde = QCheckBox("Kernel Density Estimate (KDE)")
        self.chk_kde.setChecked(False)
        
        diff_layout.addRow("Bin Size (D):", self.spin_bin_size)
        diff_layout.addRow("Histogram Bins:", self.spin_bins)
        diff_layout.addRow("X Axis Minimum:", self.spin_diff_xmin)
        diff_layout.addRow("X Axis Maximum:", self.spin_diff_xmax)
        diff_layout.addRow(self.chk_log_scale)
        diff_layout.addRow(self.chk_kde)
        
        self.diff_hist_group.setLayout(diff_layout)
        sidebar_layout.addWidget(self.diff_hist_group)

        # 5d. Jump distance histogram controls (shown on the Jump Distance tab)
        self.jump_hist_group = QGroupBox("Jump Distance Histogram Controls")
        jump_layout = QFormLayout()
        jump_layout.setVerticalSpacing(6)

        self.spin_jump_lag = NoScrollSpinBox()
        self.spin_jump_lag.setRange(1, 100)
        self.spin_jump_lag.setValue(1)
        self.spin_jump_lag.setSuffix(" frames")

        self.spin_jump_bin_size = NoScrollDoubleSpinBox()
        self.spin_jump_bin_size.setRange(0.0001, 10.0)
        self.spin_jump_bin_size.setDecimals(4)
        self.spin_jump_bin_size.setValue(default_jump_bin_width)
        self.spin_jump_bin_size.setSingleStep(0.005)
        self.spin_jump_bin_size.setSuffix(" μm")
        self.spin_jump_bin_size.setToolTip(
            "Jump distance histogram bin width (μm). Defaults to jump localization error √2·σ."
        )

        self.spin_bins_jump = NoScrollSpinBox()
        self.spin_bins_jump.setRange(2, 500)
        self.spin_bins_jump.setValue(35)
        self.spin_bins_jump.setToolTip(
            "Number of bins for the jump distance histogram."
        )

        self.btn_reset_jump_bin_size = QPushButton("Set Bin Size = Jump Error (√2·σ)")
        self.btn_reset_jump_bin_size.setStyleSheet("font-size: 10px; padding: 3px 6px;")
        self.btn_reset_jump_bin_size.setToolTip(
            "Resets the jump distance bin width to √2·σ using the active localization precision σ."
        )
        self.btn_reset_jump_bin_size.clicked.connect(self.reset_jump_bin_size_to_loc_error)

        self.chk_kde_jump = QCheckBox("Kernel Density Estimate (KDE)")
        self.chk_kde_jump.setChecked(False)

        jump_layout.addRow("Jump Lag (N):", self.spin_jump_lag)
        jump_layout.addRow("Bin Size (r):", self.spin_jump_bin_size)
        jump_layout.addRow("Histogram Bins:", self.spin_bins_jump)
        jump_layout.addRow(self.btn_reset_jump_bin_size)
        jump_layout.addRow(self.chk_kde_jump)
        self.jump_hist_group.setLayout(jump_layout)
        sidebar_layout.addWidget(self.jump_hist_group)
        self.jump_hist_group.setVisible(False)

        # 6a. DIFFUSION MODEL FITTING (shown on the Diffusion tab)
        self.diff_fit_group = QGroupBox("Diffusion Model Fitting (BIC)")
        diff_fit_layout = QFormLayout()
        diff_fit_layout.setVerticalSpacing(6)

        self.spin_max_components = NoScrollSpinBox()
        self.spin_max_components.setRange(1, 4)
        self.spin_max_components.setValue(4)

        self.chk_fix_d_static_diff = QCheckBox("Fix Static D (State 1)")
        self.chk_fix_d_static_diff.setChecked(False)

        self.spin_d_static_diff = NoScrollDoubleSpinBox()
        self.spin_d_static_diff.setDecimals(4)
        self.spin_d_static_diff.setRange(0.0001, 100.0)
        self.spin_d_static_diff.setValue(0.0450)
        self.spin_d_static_diff.setSingleStep(0.005)
        self.spin_d_static_diff.setSuffix(" μm²/s")
        self.spin_d_static_diff.setEnabled(False)
        self.chk_fix_d_static_diff.toggled.connect(self.spin_d_static_diff.setEnabled)
        self.chk_fix_d_static_diff.toggled.connect(self.clear_diff_fits)
        self.spin_d_static_diff.valueChanged.connect(self.clear_diff_fits)

        self.chk_fix_shape_diff = QCheckBox("Fix Gamma Shape (α)")
        self.chk_fix_shape_diff.setChecked(False)

        self.spin_shape_diff = NoScrollDoubleSpinBox()
        self.spin_shape_diff.setDecimals(2)
        self.spin_shape_diff.setRange(0.50, 50.0)
        self.spin_shape_diff.setValue(4.00)
        self.spin_shape_diff.setSingleStep(0.50)
        self.spin_shape_diff.setEnabled(False)
        self.chk_fix_shape_diff.toggled.connect(self.spin_shape_diff.setEnabled)
        self.chk_fix_shape_diff.toggled.connect(self.clear_diff_fits)
        self.spin_shape_diff.valueChanged.connect(self.clear_diff_fits)

        self.spin_n_bootstrap_diff = NoScrollSpinBox()
        self.spin_n_bootstrap_diff.setRange(0, 2000)
        self.spin_n_bootstrap_diff.setValue(100)
        self.spin_n_bootstrap_diff.setSingleStep(25)
        self.spin_n_bootstrap_diff.setSuffix(" runs")
        self.spin_n_bootstrap_diff.setToolTip("Non-parametric bootstrap resamples for parameter error bars (0 = Off)")

        self.chk_show_subcomponents = QCheckBox("Show Sub-components (Best Model)")
        self.chk_show_subcomponents.setChecked(True)

        self.chk_show_non_best = QCheckBox("Show Non-Best Model Fits")
        self.chk_show_non_best.setChecked(False)

        self.btn_run_diff_fitting = QPushButton("Fit Diffusion Models & Compare (1-N)")
        self.btn_run_diff_fitting.setStyleSheet("font-weight: bold; background-color: #008080; color: white; padding: 6px;")
        self.btn_run_diff_fitting.clicked.connect(self.run_diffusion_fitting)

        self.btn_export_fits_diff = QPushButton("Export Fit Parameters (.npy)")
        self.btn_export_fits_diff.clicked.connect(self.export_fit_parameters_npy)

        self.lbl_diff_fit_results = QLabel("No fitting run yet.")
        self.lbl_diff_fit_results.setWordWrap(True)
        self.lbl_diff_fit_results.setStyleSheet("font-size: 10px; background-color: #f8f9fa; padding: 6px; border: 1px solid #ccc; border-radius: 4px;")

        diff_fit_layout.addRow("Max Components:", self.spin_max_components)
        diff_fit_layout.addRow(self.chk_fix_d_static_diff, self.spin_d_static_diff)
        diff_fit_layout.addRow(self.chk_fix_shape_diff, self.spin_shape_diff)
        diff_fit_layout.addRow("Bootstrap Resamples:", self.spin_n_bootstrap_diff)
        diff_fit_layout.addRow(self.chk_show_subcomponents)
        diff_fit_layout.addRow(self.chk_show_non_best)
        diff_fit_layout.addRow(self.btn_run_diff_fitting)
        diff_fit_layout.addRow(self.btn_export_fits_diff)
        diff_fit_layout.addRow(self.lbl_diff_fit_results)
        self.diff_fit_group.setLayout(diff_fit_layout)
        sidebar_layout.addWidget(self.diff_fit_group)

        # 6b. JUMP DISTANCE MODEL FITTING (shown on the Jump Distance tab)
        self.jump_fit_group = QGroupBox("Jump Distance Model Fitting (BIC)")
        jump_fit_layout = QFormLayout()
        jump_fit_layout.setVerticalSpacing(6)

        self.spin_max_components_jump = NoScrollSpinBox()
        self.spin_max_components_jump.setRange(1, 4)
        self.spin_max_components_jump.setValue(4)

        self.lbl_jdd_model = QLabel("JDD Model:")

        self.combo_jdd_model = NoScrollComboBox()
        self.combo_jdd_model.addItems([
            "Rayleigh Distribution (with Loc Precision)",
            "Pure 2D Brownian Motion",
            "Anomalous 2D Diffusion",
            "Mixed (Pure Brownian + Anomalous)"
        ])
        self.combo_jdd_model.currentIndexChanged.connect(self.clear_jump_fits)

        self.chk_fix_d_static_jump = QCheckBox("Fix Static D (State 1)")
        self.chk_fix_d_static_jump.setChecked(False)

        self.spin_d_static_jump = NoScrollDoubleSpinBox()
        self.spin_d_static_jump.setDecimals(4)
        self.spin_d_static_jump.setRange(0.0001, 100.0)
        self.spin_d_static_jump.setValue(0.0450)
        self.spin_d_static_jump.setSingleStep(0.005)
        self.spin_d_static_jump.setSuffix(" μm²/s")
        self.spin_d_static_jump.setEnabled(False)
        self.chk_fix_d_static_jump.toggled.connect(self.spin_d_static_jump.setEnabled)
        self.chk_fix_d_static_jump.toggled.connect(self.clear_jump_fits)
        self.spin_d_static_jump.valueChanged.connect(self.clear_jump_fits)

        self.spin_n_bootstrap_jump = NoScrollSpinBox()
        self.spin_n_bootstrap_jump.setRange(0, 2000)
        self.spin_n_bootstrap_jump.setValue(100)
        self.spin_n_bootstrap_jump.setSingleStep(25)
        self.spin_n_bootstrap_jump.setSuffix(" runs")
        self.spin_n_bootstrap_jump.setToolTip("Non-parametric bootstrap resamples for parameter error bars (0 = Off)")

        self.chk_show_subcomponents_jump = QCheckBox("Show Sub-components (Best Model)")
        self.chk_show_subcomponents_jump.setChecked(True)

        self.chk_show_non_best_jump = QCheckBox("Show Non-Best Model Fits")
        self.chk_show_non_best_jump.setChecked(False)

        self.btn_run_jump_fitting = QPushButton("Fit Jump Distance Models & Compare (1-N)")
        self.btn_run_jump_fitting.setStyleSheet("font-weight: bold; background-color: #008080; color: white; padding: 6px;")
        self.btn_run_jump_fitting.clicked.connect(self.run_jump_fitting)

        self.btn_export_fits_jump = QPushButton("Export Fit Parameters (.npy)")
        self.btn_export_fits_jump.clicked.connect(self.export_fit_parameters_npy)

        self.lbl_jump_fit_results = QLabel("No fitting run yet.")
        self.lbl_jump_fit_results.setWordWrap(True)
        self.lbl_jump_fit_results.setStyleSheet("font-size: 10px; background-color: #f8f9fa; padding: 6px; border: 1px solid #ccc; border-radius: 4px;")

        jump_fit_layout.addRow("Max Components:", self.spin_max_components_jump)
        jump_fit_layout.addRow(self.lbl_jdd_model, self.combo_jdd_model)
        jump_fit_layout.addRow(self.chk_fix_d_static_jump, self.spin_d_static_jump)
        jump_fit_layout.addRow("Bootstrap Resamples:", self.spin_n_bootstrap_jump)
        jump_fit_layout.addRow(self.chk_show_subcomponents_jump)
        jump_fit_layout.addRow(self.chk_show_non_best_jump)
        jump_fit_layout.addRow(self.btn_run_jump_fitting)
        jump_fit_layout.addRow(self.btn_export_fits_jump)
        jump_fit_layout.addRow(self.lbl_jump_fit_results)
        self.jump_fit_group.setLayout(jump_fit_layout)
        sidebar_layout.addWidget(self.jump_fit_group)
        self.jump_fit_group.setVisible(False)

        # 7. SPATIAL MAP OPTIONS PANEL (DELEGATED TO spatial_map_tab.py)
        self.spatial_tab = SpatialMapTab(self)
        sidebar_layout.addWidget(self.spatial_tab.options_group)

        # 8. SINGLE FIELD INSPECTOR TAB & OPTIONS PANEL (DELEGATED TO single_field_inspector_tab.py)
        self.single_field_tab = SingleFieldInspectorTab(self)
        sidebar_layout.addWidget(self.single_field_tab.options_group)

        # 8b. CELL ANALYSER TAB & OPTIONS PANEL (DELEGATED TO studio_cell_analyser.py)
        self.cell_analyser_tab = CellAnalyserTab(self)
        sidebar_layout.addWidget(self.cell_analyser_tab.options_group)
        
        # 8c. FOCI TRACKER TAB & OPTIONS PANEL (DELEGATED TO studio_foci_tracker.py)
        self.foci_tracker_tab = FociTrackerTab(self)
        sidebar_layout.addWidget(self.foci_tracker_tab.options_group)

        # 9. INTENSITY PLOT DISPLAY SETTINGS (SHOWN ONLY ON INTENSITY TAB)
        self.intensity_plot_group = QGroupBox("Intensity Plot Settings")
        intensity_plot_layout = QFormLayout()
        intensity_plot_layout.setVerticalSpacing(6)

        # Plot selector
        self.combo_intensity_dist = NoScrollComboBox()
        for label, code in self.INTENSITY_PLOT_CHOICES:
            self.combo_intensity_dist.addItem(label, userData=code)

        # Dedicated histogram bin control for the Intensity tab.
        # This is intentionally independent of self.spin_bins, which belongs
        # to the Diffusion Coefficient Histogram tab.
        self.spin_intensity_bins = NoScrollSpinBox()
        self.spin_intensity_bins.setRange(5, 500)
        self.spin_intensity_bins.setValue(35)
        self.spin_intensity_bins.setSingleStep(5)
        self.spin_intensity_bins.setToolTip(
            "Number of bins used for histograms in the Intensity Distribution tab, "
            "including intensity, spot precision and track length histograms."
        )

        # Intensity KDE settings
        self.chk_intensity_kde = QCheckBox("Fit KDE & Detect Peak (iSingle)")
        self.chk_intensity_kde.setChecked(False)

        # Individual log axis controls
        self.chk_log_x_intensity = QCheckBox("Log X Axis")
        self.chk_log_x_intensity.setChecked(False)

        self.chk_log_y_intensity = QCheckBox("Log Y Axis")
        self.chk_log_y_intensity.setChecked(False)

        # Frame cutoff
        self.spin_frame_cutoff = NoScrollSpinBox()
        self.spin_frame_cutoff.setRange(0, 1000000)
        self.spin_frame_cutoff.setValue(0)
        self.spin_frame_cutoff.setSuffix(" frames")

        self.chk_apply_frame_cutoff = QCheckBox(
            "Filter Spot Plot by Frame Cutoff (Frame ≥ N)"
        )
        self.chk_apply_frame_cutoff.setChecked(False)

        # Automatic iSingle cutoff percentage
        self.spin_isingle_fraction = NoScrollDoubleSpinBox()
        self.spin_isingle_fraction.setDecimals(1)
        self.spin_isingle_fraction.setRange(0.0, 100.0)
        self.spin_isingle_fraction.setValue(default_isingle_frac)
        self.spin_isingle_fraction.setSingleStep(5.0)
        self.spin_isingle_fraction.setSuffix(" %")

        # Select whether iSingle KDE is calculated from individual spots
        # or trajectory-mean intensities
        self.chk_use_traj_mean_isingle = QCheckBox(
            "Use Average Trajectory Intensity for iSingle KDE"
        )
        self.chk_use_traj_mean_isingle.setChecked(False)
        self.chk_use_traj_mean_isingle.setToolTip(
            "Unchecked (default): fit KDE to individual spot intensities.\n"
            "Checked: fit KDE to per-trajectory mean intensities."
        )

        # Recalculate iSingle from the loaded trajectory data
        self.btn_recalc_isingle = QPushButton(
            "Calculate iSingle from Spot KDE"
        )
        self.btn_recalc_isingle.setStyleSheet(
            "font-weight: bold; "
            "background-color: #008080; "
            "color: white; "
            "padding: 6px;"
        )
        self.btn_recalc_isingle.clicked.connect(
            self.recalculate_isingle_from_spots
        )

        self.chk_use_traj_mean_isingle.toggled.connect(
            lambda checked: self.btn_recalc_isingle.setText(
                "Calculate iSingle from Traj Mean KDE"
                if checked
                else "Calculate iSingle from Spot KDE"
            )
        )

        # Recalculate iSingle from PySTACHIO output .dat files
        self.btn_calc_pystachio_isingle = QPushButton(
            "Calculate iSingle from PySTACHIO .dat Files"
        )
        self.btn_calc_pystachio_isingle.setStyleSheet(
            "font-weight: bold; "
            "background-color: #2e6da4; "
            "color: white; "
            "padding: 6px;"
        )
        self.btn_calc_pystachio_isingle.clicked.connect(
            self.recalculate_isingle_from_pystachio_dat
        )

        # Add widgets to Intensity Plot Settings panel
        intensity_plot_layout.addRow(
            "Plot Selector:",
            self.combo_intensity_dist
        )
        intensity_plot_layout.addRow(
            "Histogram Bins:",
            self.spin_intensity_bins
        )
        intensity_plot_layout.addRow(
            self.chk_intensity_kde
        )
        intensity_plot_layout.addRow(
            self.chk_log_x_intensity
        )
        intensity_plot_layout.addRow(
            self.chk_log_y_intensity
        )
        intensity_plot_layout.addRow(
            "Frame Cutoff (N):",
            self.spin_frame_cutoff
        )
        intensity_plot_layout.addRow(
            self.chk_apply_frame_cutoff
        )
        intensity_plot_layout.addRow(
            "Auto Cutoff (% Frame):",
            self.spin_isingle_fraction
        )
        intensity_plot_layout.addRow(
            self.chk_use_traj_mean_isingle
        )
        intensity_plot_layout.addRow(
            self.btn_recalc_isingle
        )
        intensity_plot_layout.addRow(
            self.btn_calc_pystachio_isingle
        )

        self.intensity_plot_group.setLayout(
            intensity_plot_layout
        )

        sidebar_layout.addWidget(
            self.intensity_plot_group
        )

        self.intensity_plot_group.setVisible(False)


        # 10. MSD VS TIME LAG SETTINGS (SHOWN ONLY ON MSD TAB)
        self.msd_options_group = QGroupBox("MSD vs Time Lag Options")
        msd_opt_layout = QFormLayout()
        msd_opt_layout.setVerticalSpacing(6)

        # Dedicated Channel Filter Dropdown for MSD tab
        self.lbl_msd_channel = QLabel("Channel Filter:")
        self.combo_msd_channel = NoScrollComboBox()
        self.combo_msd_channel.addItems([
            "Both Channels (Overlay)",
            "Left Channel (L)",
            "Right Channel (R)"
        ])
        self.combo_msd_channel.currentIndexChanged.connect(lambda: self.plot_msd_vs_timelag())

        self.spin_msd_max_lag = NoScrollSpinBox()
        self.spin_msd_max_lag.setRange(2, 200)
        self.spin_msd_max_lag.setValue(20)
        self.spin_msd_max_lag.setSuffix(" frames")
        self.spin_msd_max_lag.valueChanged.connect(lambda: self.plot_msd_vs_timelag())

        # Number of initial MSD points to fit (Jin et al. 2021 uses initial 4 points by default)
        self.spin_msd_fit_points = NoScrollSpinBox()
        self.spin_msd_fit_points.setRange(2, 100)
        self.spin_msd_fit_points.setValue(4)
        self.spin_msd_fit_points.setSuffix(" points")
        self.spin_msd_fit_points.valueChanged.connect(lambda: self.plot_msd_vs_timelag())

        # Model selector: Linear (4D·τ) vs Confined 2D Diffusion (Jin et al. 2021)
        self.combo_msd_model = NoScrollComboBox()
        self.combo_msd_model.addItems([
            "Linear Fit (4D·τ + 4σ²)",
            "Confined 2D Diffusion (Circular Domain r)"
        ])
        self.combo_msd_model.currentIndexChanged.connect(lambda: self.plot_msd_vs_timelag())

        self.chk_msd_show_individual = QCheckBox("Show Individual Trajectory MSDs")
        self.chk_msd_show_individual.setChecked(True)
        self.chk_msd_show_individual.stateChanged.connect(lambda: self.plot_msd_vs_timelag())

        self.chk_msd_fit_linear = QCheckBox("Show Ensemble MSD Fit")
        self.chk_msd_fit_linear.setChecked(True)
        self.chk_msd_fit_linear.stateChanged.connect(lambda: self.plot_msd_vs_timelag())

        self.btn_run_msd_fitting = QPushButton("Fit Ensemble MSD Model")
        self.btn_run_msd_fitting.setStyleSheet(
            "font-weight: bold; background-color: #008080; color: white; padding: 6px;"
        )
        self.btn_run_msd_fitting.clicked.connect(self.run_msd_fitting)

        self.lbl_msd_fit_results = QLabel("MSD fit summary will appear here.")
        self.lbl_msd_fit_results.setWordWrap(True)
        self.lbl_msd_fit_results.setStyleSheet(
            "font-size: 10px; background-color: #f8f9fa; padding: 6px; border: 1px solid #ccc; border-radius: 4px;"
        )

        msd_opt_layout.addRow(self.lbl_msd_channel, self.combo_msd_channel)
        msd_opt_layout.addRow("Max Time Lag:", self.spin_msd_max_lag)
        msd_opt_layout.addRow("Fit Points (N):", self.spin_msd_fit_points)
        msd_opt_layout.addRow("MSD Model:", self.combo_msd_model)
        msd_opt_layout.addRow(self.chk_msd_show_individual)
        msd_opt_layout.addRow(self.chk_msd_fit_linear)
        msd_opt_layout.addRow(self.btn_run_msd_fitting)
        msd_opt_layout.addRow(self.lbl_msd_fit_results)
        self.msd_options_group.setLayout(msd_opt_layout)
        sidebar_layout.addWidget(self.msd_options_group)
        self.msd_options_group.setVisible(False)

        # Event connections
        self.spin_pixel_size.valueChanged.connect(self.recalculate_and_refresh)
        self.spin_exposure.valueChanged.connect(self.on_frame_time_or_alex_changed)
        self.chk_alex.stateChanged.connect(self.on_frame_time_or_alex_changed)
        self.combo_estimator.currentIndexChanged.connect(self.on_estimator_changed)
        self.spin_loc_prec.valueChanged.connect(self.on_loc_prec_changed)
        self.combo_blur_r.currentIndexChanged.connect(self.recalculate_and_refresh)

        self.spin_jump_lag.valueChanged.connect(self.refresh_all_plots)
        self.spin_jump_bin_size.valueChanged.connect(self.on_jump_bin_size_changed)
        self.spin_bins_jump.valueChanged.connect(self.on_jump_bins_changed)
        
        self.spin_bin_size.valueChanged.connect(self.refresh_all_plots)
        self.spin_bins.valueChanged.connect(self.refresh_all_plots)
        self.spin_diff_xmin.valueChanged.connect(self.refresh_all_plots)
        self.spin_diff_xmax.valueChanged.connect(self.refresh_all_plots)
        self.chk_log_scale.stateChanged.connect(self.refresh_all_plots)
        self.chk_kde.stateChanged.connect(self.refresh_all_plots)
        
        self.chk_show_subcomponents.stateChanged.connect(self.refresh_all_plots)
        self.chk_show_non_best.stateChanged.connect(self.refresh_all_plots)
        self.chk_show_subcomponents_jump.stateChanged.connect(self.refresh_all_plots)
        self.chk_kde_jump.stateChanged.connect(self.refresh_all_plots)
        self.chk_show_non_best_jump.stateChanged.connect(self.refresh_all_plots)
        self.chk_filter_intensity_L.stateChanged.connect(self.on_intensity_filter_changed)
        self.chk_filter_intensity_R.stateChanged.connect(
            self.on_intensity_filter_changed)
        self.spin_isingle_L.valueChanged.connect(
            self.on_intensity_filter_changed)
        self.spin_isingle_R.valueChanged.connect(
            self.on_intensity_filter_changed)

        # Synchronized Cutoff Signal Connections
        self.spin_isingle_fraction.valueChanged.connect(
            self.on_isingle_fraction_changed
        )

        self.spin_frame_cutoff.valueChanged.connect(
            self.on_frame_cutoff_changed
        )

        # Keep top and sidebar Intensity plot selectors synchronized
        self.combo_intensity_dist.currentIndexChanged.connect(
            self._on_sidebar_intensity_plot_changed
        )

        # Intensity-tab histogram bin control.
        # Any change immediately redraws the currently visible plot.
        self.spin_intensity_bins.valueChanged.connect(
            self.refresh_all_plots
        )

        # Intensity plot controls
        self.chk_intensity_kde.stateChanged.connect(
            self.refresh_all_plots
        )

        self.chk_log_x_intensity.stateChanged.connect(
            self.refresh_all_plots
        )

        self.chk_log_y_intensity.stateChanged.connect(
            self.refresh_all_plots
        )

        self.chk_apply_frame_cutoff.stateChanged.connect(
            self.refresh_all_plots
        )

        # Enforce strong focus policy so widgets only receive input when clicked
        for widget in sidebar.findChildren(
            (NoScrollSpinBox, NoScrollDoubleSpinBox, NoScrollComboBox)
        ):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # 11. Summary Info Panel
        self.lbl_stats = QLabel("No data loaded")
        self.lbl_stats.setStyleSheet("font-size: 11px; background-color: #f5f5f5; padding: 6px; border: 1px solid #ddd; border-radius: 4px;")
        self.lbl_stats.setWordWrap(True)
        sidebar_layout.addWidget(self.lbl_stats)

        sidebar_layout.addStretch()

        scroll_area.setWidget(sidebar)

        # ================= LEFT PANEL (PLOTS) =================
        self.tabs = QTabWidget()
        splitter.addWidget(self.tabs)

        # =========================================================
        # TAB 1: DIFFUSION DISTRIBUTION PLOTS
        # =========================================================
        
        self.tab_diff = QWidget()
        layout_diff = QVBoxLayout(self.tab_diff)
        
        # ---------------------------------------------------------
        # Plot selector above the graph
        # ---------------------------------------------------------
        diff_top_bar = QHBoxLayout()
        diff_top_bar.setSpacing(8)
        
        lbl_diff_plot = QLabel("Plot Selector:")
        lbl_diff_plot.setStyleSheet("font-weight: bold;")
        
        self.combo_diff_plot = NoScrollComboBox()
        self.combo_diff_plot.setFocusPolicy(
            Qt.FocusPolicy.StrongFocus
        )
        
        self.combo_diff_plot.addItem(
            "Diffusion Coefficient Histogram",
            userData="histogram"
        )
        
        self.combo_diff_plot.addItem(
            "Diffusion Coefficient Jitter Violin Plot",
            userData="violin"
        )
        
        self.combo_diff_plot.addItem(
            "Diffusion Coefficient Jitter Boxplot",
            userData="boxplot"
        )
        
        diff_top_bar.addWidget(lbl_diff_plot)
        diff_top_bar.addWidget(self.combo_diff_plot, 1)
        
        layout_diff.addLayout(diff_top_bar)
        
        # ---------------------------------------------------------
        # Full-size Matplotlib canvas
        # ---------------------------------------------------------
        self.diff_canvas = MplCanvas(
            self,
            width=8,
            height=6,
            dpi=100
        )
        
        self.diff_toolbar = NavigationToolbar(
            self.diff_canvas,
            self
        )
        
        layout_diff.addWidget(self.diff_toolbar)
        layout_diff.addWidget(self.diff_canvas, 1)
        
        # ---------------------------------------------------------
        # Plot selection event
        # ---------------------------------------------------------
        self.combo_diff_plot.currentIndexChanged.connect(
            self.on_diffusion_plot_changed
        )
        
        self.tabs.addTab(
            self.tab_diff,
            "Diffusion Coefficient Histogram (D)"
        )

        # TAB 2: Jump Distance Histogram
        self.tab_jump = QWidget()
        self.jump_canvas = MplCanvas(self)
        self.jump_toolbar = NavigationToolbar(self.jump_canvas, self)
        layout_jump = QVBoxLayout(self.tab_jump)
        layout_jump.addWidget(self.jump_toolbar)
        layout_jump.addWidget(self.jump_canvas)
        self.tabs.addTab(self.tab_jump, "Jump Distance Histogram")

        # TAB 3: Spatial Trajectories Map
        self.tabs.addTab(self.spatial_tab, "Spatial Map")

        # TAB 4: Single Field Inspector (DELEGATED TO single_field_inspector_tab.py)
        self.tabs.addTab(self.single_field_tab, "Single Field Inspector")

        # TAB 4b: Cell Analyser (DELEGATED TO studio_cell_analyser.py)
        self.tabs.addTab(self.cell_analyser_tab, "Cell Analyser")
        
        # TAB 4c: Foci Tracker (DELEGATED TO studio_foci_tracker.py)
        self.tabs.addTab(self.foci_tracker_tab, "Foci Tracker")

        # TAB 5: Intensity Distribution (with Top Bar Plot Selector)
        self.tab_stoich = QWidget()
        layout_stoich = QVBoxLayout(self.tab_stoich)

        intensity_top_bar = QHBoxLayout()
        intensity_top_bar.setSpacing(8)
        lbl_intensity_sel = QLabel("Plot Selector:")
        lbl_intensity_sel.setStyleSheet("font-weight: bold;")

        self.combo_intensity_top = NoScrollComboBox()
        self.combo_intensity_top.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        for label, code in self.INTENSITY_PLOT_CHOICES:
            self.combo_intensity_top.addItem(label, userData=code)
        self.combo_intensity_top.currentIndexChanged.connect(self._on_top_intensity_plot_changed)

        intensity_top_bar.addWidget(lbl_intensity_sel)
        intensity_top_bar.addWidget(self.combo_intensity_top, 1)

        self.stoich_canvas = MplCanvas(self)
        self.stoich_toolbar = NavigationToolbar(self.stoich_canvas, self)
        layout_stoich.addLayout(intensity_top_bar)
        layout_stoich.addWidget(self.stoich_toolbar)
        layout_stoich.addWidget(self.stoich_canvas)
        self.tabs.addTab(self.tab_stoich, "Intensity Distribution")

        # TAB 6: MSD vs Time Lag
        self.tab_msd = QWidget()
        self.msd_canvas = MplCanvas(self)
        self.msd_toolbar = NavigationToolbar(self.msd_canvas, self)
        layout_msd = QVBoxLayout(self.tab_msd)
        layout_msd.addWidget(self.msd_toolbar)
        layout_msd.addWidget(self.msd_canvas)
        self.tabs.addTab(self.tab_msd, "MSD vs Time Lag")

        # Add scrollable options panel to the RIGHT side of the splitter
        splitter.addWidget(scroll_area)
        splitter.setSizes([960, 340])

        self.tabs.currentChanged.connect(self.on_tab_changed)
        self.on_tab_changed(self.tabs.currentIndex())

    def _on_top_intensity_plot_changed(self, index):
        self.combo_intensity_dist.blockSignals(True)
        self.combo_intensity_dist.setCurrentIndex(index)
        self.combo_intensity_dist.blockSignals(False)
        self._render_tab_widget(self.tab_stoich)

    def _on_sidebar_intensity_plot_changed(self, index):
        self.combo_intensity_top.blockSignals(True)
        self.combo_intensity_top.setCurrentIndex(index)
        self.combo_intensity_top.blockSignals(False)
        self._render_tab_widget(self.tab_stoich)

    def on_tab_changed(self, index):
        """Swaps sidebar control boxes to match the active tab, synchronizes spatial map coloring mode,
        and renders the newly selected tab if its plot is out-of-date."""
        active_tab = self.tabs.widget(index)
        is_diff = active_tab is self.tab_diff
        is_jump = active_tab is self.tab_jump
        is_spatial = active_tab is self.spatial_tab
        is_field = active_tab is self.single_field_tab
        is_cell = active_tab is self.cell_analyser_tab
        is_foci = active_tab is self.foci_tracker_tab
        is_intensity = active_tab is self.tab_stoich
        is_msd = active_tab is self.tab_msd

        if is_diff:
            self.active_analysis_mode = 'diffusion'
            self.spatial_tab.sync_from_analysis_mode('diffusion', redraw=False)
        elif is_jump:
            self.active_analysis_mode = 'jump'
            self.spatial_tab.sync_from_analysis_mode(
                'jump', jump_lag=self.spin_jump_lag.value(), redraw=False
            )
        elif is_spatial:
            mode = getattr(self, 'active_analysis_mode', 'diffusion')
            self.spatial_tab.sync_from_analysis_mode(
                mode, jump_lag=self.spin_jump_lag.value(), redraw=True
            )
            self._tab_dirty[self.spatial_tab] = False

        self.field_group.setVisible(not is_spatial)
        self.diff_hist_group.setVisible(is_diff)
        self.diff_fit_group.setVisible(is_diff)
        self.jump_hist_group.setVisible(is_jump)
        self.jump_fit_group.setVisible(is_jump)
        self.spatial_tab.options_group.setVisible(is_spatial)
        self.single_field_tab.options_group.setVisible(is_field)
        self.cell_analyser_tab.options_group.setVisible(is_cell)
        self.foci_tracker_tab.options_group.setVisible(is_foci)
        self.intensity_plot_group.setVisible(is_intensity)
        self.msd_options_group.setVisible(is_msd)

        if self._tab_dirty.get(active_tab, False):
            self._render_tab_widget(active_tab)

    def update_channel_visibility(self):
        """
        Shows or hides the channel selector based on the existing multi-channel
        behaviour, while showing L/R iSingle controls according to which
        channels are actually present.
        """
    
        if self.trajectories_df.empty or 'channel' not in self.trajectories_df.columns:
            has_multiple_channels = False
            has_L = False
            has_R = False
    
        else:
            selected_sample = self.sample_selector.currentText()
    
            if selected_sample == "All Samples Combined" or not selected_sample:
                active_df = self.trajectories_df
            else:
                active_df = self.trajectories_df[
                    self.trajectories_df['sample'] == selected_sample
                ]
    
            # ---------------------------------------------------------
            # KEEP EXISTING CHANNEL SELECTOR LOGIC
            # ---------------------------------------------------------
            unique_channels = active_df['channel'].nunique()
            has_multiple_channels = unique_channels > 1
    
            # ---------------------------------------------------------
            # NEW: determine which actual channels are present
            # This is used ONLY for the iSingle controls.
            # ---------------------------------------------------------
            available_channels = set(
                active_df['channel']
                .dropna()
                .astype(str)
                .unique()
            )
    
            has_L = "Left Channel (L)" in available_channels
            has_R = "Right Channel (R)" in available_channels
    
        # ============================================================
        # EXISTING CHANNEL SELECTOR VISIBILITY
        # ============================================================
        self.lbl_channel.setVisible(has_multiple_channels)
        self.channel_selector.setVisible(has_multiple_channels)
    
        # ============================================================
        # NEW: iSingle controls are independently visible for L and R
        # ============================================================
    
        # L controls
        self.chk_filter_intensity_L.setVisible(has_L)
        self.lbl_isingle_L.setVisible(has_L)
        self.spin_isingle_L.setVisible(has_L)
    
        # R controls
        self.chk_filter_intensity_R.setVisible(has_R)
        self.lbl_isingle_R.setVisible(has_R)
        self.spin_isingle_R.setVisible(has_R)
    
        # Use explicit channel labels
        self.lbl_isingle_L.setText("iSingle (L):")
        self.lbl_isingle_R.setText("iSingle (R):")
    
        self.chk_filter_intensity_L.setText(
            "Apply L iSingle Cutoff [0.5–1.5×]"
        )
    
        self.chk_filter_intensity_R.setText(
            "Apply R iSingle Cutoff [0.5–1.5×]"
        )
    
        # If a channel isn't present, make sure an old hidden
        # checkbox cannot leave its filter active.
        if not has_L:
            self.chk_filter_intensity_L.blockSignals(True)
            self.chk_filter_intensity_L.setChecked(False)
            self.chk_filter_intensity_L.blockSignals(False)
    
        if not has_R:
            self.chk_filter_intensity_R.blockSignals(True)
            self.chk_filter_intensity_R.setChecked(False)
            self.chk_filter_intensity_R.blockSignals(False)
    
        # ============================================================
        # KEEP EXISTING MULTI-CHANNEL SELECTION BEHAVIOUR
        # ============================================================
        if has_multiple_channels:
            target_chan = (
                getattr(
                    self,
                    'config_channel',
                    "Left Channel (L)"
                )
                or "Left Channel (L)"
            )
    
            idx = self.channel_selector.findText(target_chan)
    
            if idx >= 0:
                self.channel_selector.blockSignals(True)
                self.channel_selector.setCurrentIndex(idx)
                self.channel_selector.blockSignals(False)
    
        else:
            # Single-channel dataset: keep selector hidden but make its
            # internal value agree with the channel that actually exists.
            if has_L:
                target_chan = "Left Channel (L)"
            elif has_R:
                target_chan = "Right Channel (R)"
            else:
                target_chan = "Both Channels (Overlay)"
        
            idx = self.channel_selector.findText(target_chan)
        
            if idx >= 0:
                self.channel_selector.blockSignals(True)
                self.channel_selector.setCurrentIndex(idx)
                self.channel_selector.blockSignals(False)

# ================= BIDIRECTIONAL CUTOFF SYNCHRONIZATION HELPERS =================

    def get_max_dataset_frame(self):
        """Returns maximum frame in the loaded trajectory dataset."""
        if not self.trajectories_df.empty and 'frame' in self.trajectories_df.columns:
            return max(1, int(self.trajectories_df['frame'].max()))
        return 1

    def on_isingle_fraction_changed(self, value):
        """Recalculates frame cutoff number when percentage fraction changes."""
        max_f = self.get_max_dataset_frame()
        calc_cutoff = int(np.round(max_f * (value / 100.0)))

        self.spin_frame_cutoff.blockSignals(True)
        self.spin_frame_cutoff.setValue(calc_cutoff)
        self.spin_frame_cutoff.blockSignals(False)
        self.refresh_all_plots()

    def on_frame_cutoff_changed(self, value):
        """Recalculates percentage fraction when frame cutoff number changes."""
        max_f = self.get_max_dataset_frame()
        calc_frac = float(np.clip((value / max_f) * 100.0, 0.0, 100.0))

        self.spin_isingle_fraction.blockSignals(True)
        self.spin_isingle_fraction.setValue(calc_frac)
        self.spin_isingle_fraction.blockSignals(False)
        self.refresh_all_plots()

# ================= ISINGLE RECALCULATION & KDE PEAK DETECTION ROUTINES =================

    def recalculate_isingle_from_spots(self):
        """Reruns KDE fitting on spot intensity distributions (or trajectory mean intensities
        if checked) independently for L and R channels to calculate single fluorophore
        intensity (iSingle) from the peak location.
        """
        if self.trajectories_df.empty:
            QMessageBox.warning(self, "No Data", "No trajectory data available to calculate iSingle.")
            return

        selected_sample = self.sample_selector.currentText()
        if selected_sample == "All Samples Combined" or not selected_sample:
            active_df = self.trajectories_df.copy()
        else:
            active_df = self.trajectories_df[self.trajectories_df['sample'] == selected_sample].copy()

        min_start = self.spin_start_frame.value()
        max_end = self.spin_end_frame.value()
        if min_start > 0 or max_end < self.get_max_dataset_frame():
            track_bounds = active_df.groupby('global_track_id')['frame'].agg(['min', 'max'])
            valid_ids = track_bounds[
                (track_bounds['min'] >= min_start) & (track_bounds['max'] <= max_end)
            ].index
            active_df = active_df[active_df['global_track_id'].isin(valid_ids)]

        active_df = self.filter_df_by_field(active_df)

        if active_df.empty:
            QMessageBox.warning(self, "No Data", "No matching spot data for current selection.")
            return

        intensity_col = 'integrated_intensity' if 'integrated_intensity' in active_df.columns else (
            'intensity' if 'intensity' in active_df.columns else (
                'spot_intensity' if 'spot_intensity' in active_df.columns else None
            )
        )

        if not intensity_col or intensity_col not in active_df.columns:
            QMessageBox.warning(self, "Missing Column", "Intensity column not found in trajectory dataset.")
            return

        cutoff_frame = self.spin_frame_cutoff.value()
        use_traj_mean = self.chk_use_traj_mean_isingle.isChecked()
        mode_label = "Trajectory Mean KDE" if use_traj_mean else "Spot KDE"
        unit_label = "trajectories" if use_traj_mean else "spots"

        # Auto-check frame cutoff box so plot KDE matches iSingle calculation subset
        self.chk_apply_frame_cutoff.blockSignals(True)
        self.chk_apply_frame_cutoff.setChecked(True)
        self.chk_apply_frame_cutoff.blockSignals(False)

        cutoff_df = active_df[active_df['frame'] >= cutoff_frame]

        has_multi = active_df['channel'].nunique() > 1
        calculated_peaks = {}

        channels_to_process = ["Left Channel (L)", "Right Channel (R)"] if has_multi else [
            active_df['channel'].iloc[0] if 'channel' in active_df.columns else "Single Channel"
        ]

        for chan in channels_to_process:
            if has_multi:
                chan_df = cutoff_df[cutoff_df['channel'] == chan]
            else:
                chan_df = cutoff_df

            if use_traj_mean:
                intensities = (
                    chan_df.groupby('global_track_id')[intensity_col]
                    .mean()
                    .dropna()
                    .values
                )
            else:
                intensities = chan_df[intensity_col].dropna().values

            intensities = intensities[intensities > 1]

            if len(intensities) >= 10:
                try:
                    kde = gaussian_kde(intensities, bw_method=0.1)
                    x_grid = np.linspace(np.min(intensities), np.max(intensities), 1000)
                    pdf = kde.evaluate(x_grid)
                    peak = float(x_grid[np.argmax(pdf)])
                    calculated_peaks[chan] = (peak, len(intensities))
                except Exception as e:
                    print(f"Error computing KDE peak for {chan}: {e}")

        if not calculated_peaks:
            QMessageBox.warning(
                self, "Insufficient Data",
                f"Need at least 10 {unit_label} on or after frame {cutoff_frame}."
            )
            return

        info_lines = []        
        # Left channel
        if "Left Channel (L)" in calculated_peaks:
            peak_L, n_L = calculated_peaks["Left Channel (L)"]
        
            self.spin_isingle_L.blockSignals(True)
            self.spin_isingle_L.setValue(peak_L)
            self.spin_isingle_L.blockSignals(False)
        
            info_lines.append(
                f"• <b>iSingle (L):</b> "
                f"{peak_L:.1f} a.u. "
                f"(KDE Peak, n={n_L} {unit_label})"
            )
        
        # Right channel
        if "Right Channel (R)" in calculated_peaks:
            peak_R, n_R = calculated_peaks["Right Channel (R)"]
        
            self.spin_isingle_R.blockSignals(True)
            self.spin_isingle_R.setValue(peak_R)
            self.spin_isingle_R.blockSignals(False)
        
            info_lines.append(
                f"• <b>iSingle (R):</b> "
                f"{peak_R:.1f} a.u. "
                f"(KDE Peak, n={n_R} {unit_label})"
            )
        
        # Generic single-channel fallback, only if the data genuinely
        # does not identify itself as L or R.
        for chan, (peak, n_vals) in calculated_peaks.items():
            if chan not in ("Left Channel (L)", "Right Channel (R)"):
                self.spin_isingle_L.blockSignals(True)
                self.spin_isingle_L.setValue(peak)
                self.spin_isingle_L.blockSignals(False)
        
                info_lines.append(
                    f"• <b>iSingle:</b> "
                    f"{peak:.1f} a.u. "
                    f"(KDE Peak, n={n_vals} {unit_label})"
                )

        QMessageBox.information(
            self,
            "KDE iSingle Peak Recalculation Successful",
            f"Calculated iSingle Peaks from {mode_label} Fit (Frame Cutoff ≥ {cutoff_frame}):<br>" + "<br>".join(info_lines)
        )
        self.clear_fits()
        self.refresh_all_plots()

    def recalculate_isingle_from_pystachio_dat(self):
        """Calculates iSingle values from scanned PySTACHIO .dat output files (*_channel_i_single_peak.dat) using KDE peak detection."""
        if not self.field_isingle_data:
            QMessageBox.warning(
                self, "No PySTACHIO dat files",
                "No scanned PySTACHIO iSingle .dat files found in the loaded experiment directory."
            )
            return

        df_is = pd.DataFrame(self.field_isingle_data)
        info_lines = []

        # Left / Single Channel
        df_L = df_is[df_is['channel'].isin(['Left Channel (L)', 'Single Channel'])]
        if not df_L.empty:
            vals_L = df_L['i_single'].dropna().values
            vals_L = vals_L[vals_L > 0]
            if len(vals_L) >= 3:
                try:
                    kde_L = gaussian_kde(vals_L, bw_method=0.15)
                    x_grid_L = np.linspace(vals_L.min() * 0.5, vals_L.max() * 1.5, 1000)
                    pdf_L = kde_L.evaluate(x_grid_L)
                    peak_L = float(x_grid_L[np.argmax(pdf_L)])
                    self.spin_isingle_L.blockSignals(True)
                    self.spin_isingle_L.setValue(peak_L)
                    self.spin_isingle_L.blockSignals(False)
                    info_lines.append(f"• <b>iSingle (L) [PySTACHIO dat KDE]:</b> {peak_L:.1f} a.u. (n={len(vals_L)} files)")
                except Exception as e:
                    print(f"Error computing KDE on PySTACHIO L dat files: {e}")

        # Right Channel
        df_R = df_is[df_is['channel'] == 'Right Channel (R)']
        if not df_R.empty:
            vals_R = df_R['i_single'].dropna().values
            vals_R = vals_R[vals_R > 0]
            if len(vals_R) >= 3:
                try:
                    kde_R = gaussian_kde(vals_R, bw_method=0.15)
                    x_grid_R = np.linspace(vals_R.min() * 0.5, vals_R.max() * 1.5, 1000)
                    pdf_R = kde_R.evaluate(x_grid_R)
                    peak_R = float(x_grid_R[np.argmax(pdf_R)])
                    self.spin_isingle_R.blockSignals(True)
                    self.spin_isingle_R.setValue(peak_R)
                    self.spin_isingle_R.blockSignals(False)
                    info_lines.append(f"• <b>iSingle (R) [PySTACHIO dat KDE]:</b> {peak_R:.1f} a.u. (n={len(vals_R)} files)")
                except Exception as e:
                    print(f"Error computing KDE on PySTACHIO R dat files: {e}")

        if info_lines:
            QMessageBox.information(
                self,
                "PySTACHIO .dat File KDE Successful",
                "Calculated iSingle values from PySTACHIO .dat outputs:<br><br>" + "<br>".join(info_lines)
            )
            self.clear_fits()
            self.refresh_all_plots()
        else:
            QMessageBox.warning(
                self, "Insufficient Data",
                "Not enough PySTACHIO .dat values found to perform KDE peak detection."
            )

# ================= MLE FITTING & BIC EVALUATION =================

    def _on_fit_progress(self, current, total, message):
        """Updates progress dialog step count and status text."""
        if self.progress_dialog:
            self.progress_dialog.setLabelText(message)
            self.progress_dialog.setValue(current)

    def _on_fit_error(self, error_msg):
        """Handles background fitting errors."""
        self.btn_run_diff_fitting.setEnabled(True)
        self.btn_run_jump_fitting.setEnabled(True)
        if self.progress_dialog:
            self.progress_dialog.close()
        QMessageBox.critical(self, "Fitting Error", f"An error occurred during fitting:\n{error_msg}")

    @staticmethod
    def _format_param_with_errors(val, fit_err, boot_err, decimals=3, is_fixed=False, unit=""):
        """Formats a fitted parameter alongside its asymptotic MLE (fit) and bootstrap (boot) errors."""
        suffix = f" {unit}" if unit else ""
        if is_fixed:
            return f"{val:.{decimals}f}{suffix} (fixed)"

        parts = [f"{val:.{decimals}f}"]
        err_parts = []
        if fit_err is not None and np.isfinite(fit_err):
            err_parts.append(f"± {fit_err:.{decimals}f} fit")
        if boot_err is not None and np.isfinite(boot_err):
            err_parts.append(f"± {boot_err:.{decimals}f} boot")

        if err_parts:
            parts.append(f"({' / '.join(err_parts)})")
        return f"{' '.join(parts)}{suffix}"

    def run_diffusion_fitting(self):
        """Spawns background thread to fit gamma-mixture models 1..max_components."""
        summary_df = self.get_filtered_summary_df()

        if summary_df.empty:
            QMessageBox.warning(self, "No Data", "No valid trajectory data available to fit.")
            return

        max_comp = self.spin_max_components.value()
        d_values = summary_df['D'].dropna().values
        d_clean = d_values[d_values > 0]

        if len(d_clean) < 10:
            QMessageBox.warning(self, "Insufficient Data", "Need at least 10 positive D values to fit mixture models.")
            return

        self.diff_fit_results = []

        self.progress_dialog = QProgressDialog("Initializing diffusion fitting...", "Cancel", 0, max_comp, self)
        self.progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self.progress_dialog.setAutoClose(True)
        self.progress_dialog.setValue(0)

        self.worker_thread = FitWorkerThread(
            fit_type='diffusion',
            data=d_clean,
            max_comp=max_comp,
            fix_d_static=self.chk_fix_d_static_diff.isChecked(),
            d_static=self.spin_d_static_diff.value(),
            fix_shape=self.chk_fix_shape_diff.isChecked(),
            shape_val=self.spin_shape_diff.value(),
            n_bootstrap=self.spin_n_bootstrap_diff.value(),
            parent=self
        )

        self.worker_thread.progress_signal.connect(self._on_fit_progress)
        self.worker_thread.finished_signal.connect(self._on_diffusion_fit_finished)
        self.worker_thread.error_signal.connect(self._on_fit_error)
        self.progress_dialog.canceled.connect(self.worker_thread.cancel)

        self.btn_run_diff_fitting.setEnabled(False)
        self.worker_thread.start()

    def _on_diffusion_fit_finished(self, results):
        """Callback executed on the UI thread when diffusion fitting completes."""
        self.btn_run_diff_fitting.setEnabled(True)
        self.diff_fit_results = results

        if not self.diff_fit_results:
            self.best_diff_model = None
            self.lbl_diff_fit_results.setText("Diffusion fitting was canceled or failed to converge.")
            return

        valid_models = [m for m in self.diff_fit_results if not m.get('has_degenerate', False)]
        if valid_models:
            self.best_diff_model = min(valid_models, key=lambda x: x['bic'])
        else:
            self.best_diff_model = min(self.diff_fit_results, key=lambda x: x['bic'])

        best_diff_k = self.best_diff_model['components']

        chan_label = self.channel_selector.currentText() if self.channel_selector.isVisible() else "Single Channel"
        summary_lines = [
            f"<b>Best Diffusion Model ({chan_label}): {best_diff_k}-Component(s)</b>"
        ]
        for res in self.diff_fit_results:
            k = res['components']
            bic = res['bic']
            delta_bic = bic - self.best_diff_model['bic']
            is_best = (k == best_diff_k)
            is_degen = res.get('has_degenerate', False)
            degen_tag = " [Degenerate <1%]" if is_degen else ""
            mark = "★ BEST" if is_best else f"(ΔBIC: +{delta_bic:.1f}){degen_tag}"
            summary_lines.append(f"• <b>{k}-Comp:</b> BIC = {bic:.1f} {mark}")

            if is_best:
                for idx, p in enumerate(res['params'], 1):
                    w = p.get('weight', 1.0) * 100.0
                    w_fit = p.get('weight_fit_err', 0.0) * 100.0
                    w_boot = p.get('weight_boot_err', np.nan) * 100.0
                    w_str = self._format_param_with_errors(
                        w, w_fit, w_boot, decimals=1, is_fixed=(k == 1), unit="%"
                    )

                    mean_d = p.get('mean_D', p.get('D', 0.0))
                    d_str = self._format_param_with_errors(
                        mean_d,
                        p.get('D_fit_err', 0.0),
                        p.get('D_boot_err', np.nan),
                        decimals=4 if p.get('is_static', False) else 3,
                        is_fixed=p.get('is_static', False),
                        unit="μm²/s",
                    )

                    shape_v = p.get('shape', p.get('n', 4.0))
                    shape_str = self._format_param_with_errors(
                        shape_v,
                        p.get('shape_fit_err', 0.0),
                        p.get('shape_boot_err', np.nan),
                        decimals=2,
                        is_fixed=p.get('is_fixed_shape', False),
                    )

                    state_tag = " [Static]" if p.get('is_static', False) else ""
                    summary_lines.append(
                        f"  └ State {idx}{state_tag}: {w_str}<br>"
                        f"     D = {d_str}<br>"
                        f"     α (shape) = {shape_str}"
                    )

        self.lbl_diff_fit_results.setText("<br>".join(summary_lines))
        self.refresh_all_plots()

    def run_jump_fitting(self):
        """Spawns background thread to fit jump distance models 1..max_components."""
        summary_df = self.get_filtered_summary_df()

        if summary_df.empty:
            QMessageBox.warning(self, "No Data", "No valid trajectory data available to fit.")
            return

        max_comp = self.spin_max_components_jump.value()

        dt_ms = self.spin_exposure.value()
        dt = (dt_ms / 1000.0) * (2.0 if self.chk_alex.isChecked() else 1.0)
        lag_N = self.spin_jump_lag.value()
        dt_lag = dt * lag_N

        jumps = self.extract_jump_distances(summary_df)
        if len(jumps) < 10:
            QMessageBox.warning(self, "Insufficient Data", "Need at least 10 jump distances to fit mixture models.")
            return

        sigma_loc = self._get_effective_loc_precision_um()
        selected_model = self.combo_jdd_model.currentText()

        self.jump_fit_results = []

        self.progress_dialog = QProgressDialog("Initializing jump distance fitting...", "Cancel", 0, max_comp, self)
        self.progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self.progress_dialog.setAutoClose(True)
        self.progress_dialog.setValue(0)

        self.worker_thread = FitWorkerThread(
            fit_type='jump',
            data=jumps,
            max_comp=max_comp,
            dt=dt_lag,
            loc_error=sigma_loc,
            model_type=selected_model,
            fix_d_static=self.chk_fix_d_static_jump.isChecked(),
            d_static=self.spin_d_static_jump.value(),
            n_bootstrap=self.spin_n_bootstrap_jump.value(),
            parent=self
        )

        self.worker_thread.progress_signal.connect(self._on_fit_progress)
        self.worker_thread.finished_signal.connect(self._on_jump_fit_finished)
        self.worker_thread.error_signal.connect(self._on_fit_error)
        self.progress_dialog.canceled.connect(self.worker_thread.cancel)

        self.btn_run_jump_fitting.setEnabled(False)
        self.worker_thread.start()

    def _on_jump_fit_finished(self, results):
        """Callback executed on the UI thread when jump distance fitting completes."""
        self.btn_run_jump_fitting.setEnabled(True)
        self.jump_fit_results = results

        if not self.jump_fit_results:
            self.best_jump_model = None
            self.lbl_jump_fit_results.setText("Jump distance fitting was canceled or failed to converge.")
            return

        valid_models = [m for m in self.jump_fit_results if not m.get('has_degenerate', False)]
        if valid_models:
            self.best_jump_model = min(valid_models, key=lambda x: x['bic'])
        else:
            self.best_jump_model = min(self.jump_fit_results, key=lambda x: x['bic'])

        best_j_k = self.best_jump_model['components']
        selected_model = self.best_jump_model.get('model_type', self.combo_jdd_model.currentText())
        chan_label = self.channel_selector.currentText() if self.channel_selector.isVisible() else "Single Channel"

        summary_lines = [
            f"<b>JDD Model:</b> {selected_model}",
            f"<b>Best Jump Distance Model ({chan_label}): {best_j_k}-Component(s)</b>"
        ]

        best_params = self.best_jump_model.get('params', [])
        if selected_model == "Mixed (Pure Brownian + Anomalous)":
            if best_j_k == 1:
                pure_pct = 100.0
                anom_pct = 0.0
                summary_lines.append(f"📊 <b>Proportions:</b> Pure Brownian: <b>{pure_pct:.1f}%</b> | Anomalous: <b>{anom_pct:.1f}%</b>")
            else:
                anom_p = best_params[-1]
                anom_w = anom_p.get('weight', 0.0) * 100.0
                anom_fit = anom_p.get('weight_fit_err', 0.0) * 100.0
                anom_boot = anom_p.get('weight_boot_err', np.nan) * 100.0
                pure_w = sum(p.get('weight', 0.0) for p in best_params[:-1]) * 100.0
                pure_str = self._format_param_with_errors(pure_w, anom_fit, anom_boot, decimals=1, unit="%")
                anom_str = self._format_param_with_errors(anom_w, anom_fit, anom_boot, decimals=1, unit="%")
                summary_lines.append(f"📊 <b>Proportions:</b> Pure: <b>{pure_str}</b> | Anomalous: <b>{anom_str}</b>")

        elif "Pure" in selected_model or "Rayleigh" in selected_model:
            summary_lines.append("📊 <b>Proportions:</b> Pure Brownian: <b>100.0%</b> | Anomalous: <b>0.0%</b>")

        elif selected_model == "Anomalous 2D Diffusion":
            summary_lines.append("📊 <b>Proportions:</b> Pure Brownian: <b>0.0%</b> | Anomalous: <b>100.0%</b>")

        for res in self.jump_fit_results:
            k = res['components']
            bic = res['bic']
            delta_bic = bic - self.best_jump_model['bic']
            is_best = (k == best_j_k)
            is_degen = res.get('has_degenerate', False)

            degen_tag = " [Degenerate <1%]" if is_degen else ""
            mark = "★ BEST" if is_best else f"(ΔBIC: +{delta_bic:.1f}){degen_tag}"
            summary_lines.append(f"• <b>{k}-Comp:</b> BIC = {bic:.1f} {mark}")

            if is_best:
                for idx, p in enumerate(res['params'], 1):
                    w = p.get('weight', 1.0) * 100.0
                    w_fit = p.get('weight_fit_err', 0.0) * 100.0
                    w_boot = p.get('weight_boot_err', np.nan) * 100.0
                    w_str = self._format_param_with_errors(
                        w, w_fit, w_boot, decimals=1, is_fixed=(k == 1), unit="%"
                    )

                    d_val = p.get('D', p.get('mean_D', 0.0))
                    d_str = self._format_param_with_errors(
                        d_val,
                        p.get('D_fit_err', 0.0),
                        p.get('D_boot_err', np.nan),
                        decimals=4 if p.get('is_static', False) else 3,
                        is_fixed=p.get('is_static', False),
                        unit="μm²/s",
                    )

                    alpha_val = p.get('alpha', 1.0)
                    alpha_str = self._format_param_with_errors(
                        alpha_val,
                        p.get('alpha_fit_err', 0.0),
                        p.get('alpha_boot_err', np.nan),
                        decimals=2,
                        is_fixed=False,
                    )

                    static_tag = ", Static" if p.get('is_static', False) else ""

                    if selected_model == "Mixed (Pure Brownian + Anomalous)":
                        is_anom = (best_j_k > 1) and (idx == len(res['params']))
                        comp_type = "Anomalous" if is_anom else f"Pure{static_tag}"
                        if is_anom:
                            summary_lines.append(
                                f"  └ State {idx} ({comp_type}): {w_str}<br>"
                                f"     D = {d_str}<br>"
                                f"     α = {alpha_str}"
                            )
                        else:
                            summary_lines.append(
                                f"  └ State {idx} ({comp_type}): {w_str}<br>"
                                f"     D = {d_str}"
                            )
                    elif selected_model == "Anomalous 2D Diffusion":
                        state_tag = " [Static]" if p.get('is_static', False) else ""
                        summary_lines.append(
                            f"  └ State {idx}{state_tag}: {w_str}<br>"
                            f"     D = {d_str}<br>"
                            f"     α = {alpha_str}"
                        )
                    else:
                        state_tag = " [Static]" if p.get('is_static', False) else ""
                        summary_lines.append(
                            f"  └ State {idx}{state_tag}: {w_str}<br>"
                            f"     D = {d_str}"
                        )

        self.lbl_jump_fit_results.setText("<br>".join(summary_lines))
        self.refresh_all_plots()

    def export_fit_parameters_npy(self):
        """Exports model fit parameters, fitting/bootstrap errors, and acquisition metadata to a NumPy .npy binary file."""
        if not self.diff_fit_results and not self.jump_fit_results:
            QMessageBox.warning(
                self,
                "No Fit Results",
                "No model fit parameters are available to export. Please run a fit first."
            )
            return

        default_filename = "model_fit_parameters.npy"
        default_path = os.path.join(self.root_dir, default_filename) if self.root_dir else default_filename

        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Export Model Fit Parameters",
            default_path,
            "NumPy Files (*.npy);;All Files (*)"
        )

        if not filepath:
            return

        if not filepath.endswith('.npy'):
            filepath += '.npy'

        def sanitize_params(param_list):
            sanitized = []
            for p in param_list:
                clean_p = {k: v for k, v in p.items() if not callable(v)}
                sanitized.append(clean_p)
            return sanitized

        field_meta = (
            f"Selected Fields ({', '.join(self.get_selected_fields())})"
            if self.field_selector.currentText() == "-- Selected Fields --"
            else self.field_selector.currentText()
        )

        export_dict = {
            'metadata': {
                'sample': self.sample_selector.currentText(),
                'channel': (
                    self.channel_selector.currentText()
                    if self.channel_selector.isVisible()
                    else "Single Channel"
                ),
                'field': field_meta,
                'pixel_size_um': self.spin_pixel_size.value(),
                'frame_interval_ms': self.spin_exposure.value(),
                'alex_mode': self.chk_alex.isChecked(),
                'd_estimator': self.combo_estimator.currentText(),
                'loc_precision_nm': self.spin_loc_prec.value(),
                'cve_motion_blur_R': float(self.combo_blur_r.currentData()),
                'localisation_precision_um': self._get_effective_loc_precision_um(),
                'min_track_length': self.spin_min_len.value(),
                'max_track_length': self.spin_max_len.value(),
                'min_snr_threshold': self.spin_min_snr.value(),
                'max_snr_threshold': self.spin_max_snr.value(),
                'min_track_start_frame': self.spin_start_frame.value(),
                'max_track_end_frame': self.spin_end_frame.value(),
                'min_diff_loc_precision': self.spin_min_diff_loc_prec.value(),
                'max_diff_loc_precision': self.spin_max_diff_loc_prec.value(),
                'min_spot_precision': self.spin_min_spot_prec.value(),
                'max_spot_precision': self.spin_max_spot_prec.value(),
                'max_radial_dist_pct': self.spin_max_radial_dist.value(),
                'radial_filter_circle': self.radial_filter_circle,
                'negative_D_removed': self.chk_remove_neg.isChecked(),
                'mask_edge_tolerance_px': 3.0,
                'mask_assignment_method': 'nearest_eligible_cell',
                'remove_cells_crossing_radial_boundary': (
                    self.chk_remove_radial_cells.isChecked()),
                'jdd_model': self.combo_jdd_model.currentText(),
                'jump_lag_frames': self.spin_jump_lag.value(),
                'spatial_jump_lag_frames': self.spatial_tab.spin_spatial_jump_lag.value(),
                'spatial_color_mode': self.spatial_tab.combo_spatial_color_mode.currentText(),
                'effective_dt_seconds': (
                    (self.spin_exposure.value() / 1000.0)
                    * (2.0 if self.chk_alex.isChecked() else 1.0)
                    * self.spin_jump_lag.value()
                ),
                'histogram_bins': self.spin_bins.value(),
                'jump_histogram_bins': self.spin_bins_jump.value(),
                'jump_bin_size_um': self.spin_jump_bin_size.value(),
                'jump_binning_mode': self._jump_binning_mode,
                'diffusion_bin_size': self.spin_bin_size.value(),
                'log_scale_enabled': self.chk_log_scale.isChecked(),
                'kde_enabled': self.chk_kde.isChecked(),
                'jump_kde_enabled': self.chk_kde_jump.isChecked(),
                'intensity_filter_L_enabled': self.chk_filter_intensity_L.isChecked(),
                'intensity_filter_R_enabled': self.chk_filter_intensity_R.isChecked(),
                'isingle_value_L': self.spin_isingle_L.value(),
                'isingle_value_R': self.spin_isingle_R.value(),
                'isingle_fraction': self.spin_isingle_fraction.value(),
                'intensity_frame_cutoff': self.spin_frame_cutoff.value(),
                'max_components_tested': self.spin_max_components.value(),
                'max_components_tested_jump': self.spin_max_components_jump.value(),
                'fix_d_static_diff': self.chk_fix_d_static_diff.isChecked(),
                'd_static_diff_um2_s': self.spin_d_static_diff.value(),
                'fix_shape_diff': self.chk_fix_shape_diff.isChecked(),
                'fixed_shape_val_diff': self.spin_shape_diff.value(),
                'n_bootstrap_diff': self.spin_n_bootstrap_diff.value(),
                'fix_d_static_jump': self.chk_fix_d_static_jump.isChecked(),
                'd_static_jump_um2_s': self.spin_d_static_jump.value(),
                'n_bootstrap_jump': self.spin_n_bootstrap_jump.value(),
                'num_tracks_used': len(self.get_filtered_summary_df()),
                'num_jump_distances': len(
                    self.extract_jump_distances(
                        self.get_filtered_summary_df()
                    )
                )
            },
            'diffusion_coefficient_fits': {
                'all_models': [
                    {
                        'components': fit.get('components'),
                        'bic': fit.get('bic'),
                        'aic': fit.get('aic'),
                        'log_likelihood': fit.get(
                            'log_likelihood',
                            fit.get('log_lh', None)
                        ),
                        'has_degenerate': fit.get('has_degenerate', False),
                        'params': sanitize_params(
                            fit.get('params', [])
                        )
                    }
                    for fit in self.diff_fit_results
                ],
                'best_model': {
                    'components': self.best_diff_model.get('components'),
                    'bic': self.best_diff_model.get('bic'),
                    'aic': self.best_diff_model.get('aic'),
                    'log_likelihood': self.best_diff_model.get(
                        'log_likelihood',
                        self.best_diff_model.get('log_lh', None)
                    ),
                    'params': sanitize_params(
                        self.best_diff_model.get('params', [])
                    )
                } if self.best_diff_model else None
            },
            'jump_distance_fits': {
                'all_models': [
                    {
                        'model_type': fit.get('model_type', self.combo_jdd_model.currentText()),
                        'components': fit.get('components'),
                        'bic': fit.get('bic'),
                        'aic': fit.get('aic'),
                        'log_likelihood': fit.get(
                            'log_likelihood',
                            fit.get('log_lh', None)
                        ),
                        'has_degenerate': fit.get('has_degenerate', False),
                        'params': sanitize_params(
                            fit.get('params', [])
                        )
                    }
                    for fit in self.jump_fit_results
                ],
                'best_model': {
                    'model_type': self.best_jump_model.get('model_type', self.combo_jdd_model.currentText()),
                    'components': self.best_jump_model.get('components'),
                    'bic': self.best_jump_model.get('bic'),
                    'aic': self.best_jump_model.get('aic'),
                    'log_likelihood': self.best_jump_model.get(
                        'log_likelihood',
                        self.best_jump_model.get('log_lh', None)
                    ),
                    'params': sanitize_params(
                        self.best_jump_model.get('params', [])
                    )
                } if self.best_jump_model else None
            }
        }

        try:
            np.save(filepath, export_dict, allow_pickle=True)
            QMessageBox.information(
                self,
                "Export Successful",
                f"Model fit parameters successfully exported to:\n{filepath}"
            )
        except Exception as e:
            QMessageBox.critical(
                self,
                "Export Error",
                f"Failed to export model fit parameters:\n{str(e)}"
            )
            
    def clear_diff_fits(self):
        """Resets cached diffusion fitting models."""
        self.diff_fit_results = []
        self.best_diff_model = None
        self.lbl_diff_fit_results.setText("No fitting run yet.")

    def clear_jump_fits(self):
        """Resets cached jump distance fitting models."""
        self.jump_fit_results = []
        self.best_jump_model = None
        self.lbl_jump_fit_results.setText("No fitting run yet.")

    def clear_fits(self):
        """Resets all cached fitting models."""
        self.clear_diff_fits()
        self.clear_jump_fits()

    def extract_jump_distances(self, summary_df):
        """Extracts jump distances array matching current sidebar filtering."""
        if self.trajectories_df.empty or summary_df.empty:
            return np.array([])

        allowed_ids = set(summary_df['global_track_id'].unique())
        df = self.trajectories_df[self.trajectories_df['global_track_id'].isin(allowed_ids)]

        pixel_size = self.spin_pixel_size.value()
        lag_N = self.spin_jump_lag.value()

        jumps = []
        for track_id, track in df.groupby('global_track_id'):
            if len(track) <= lag_N:
                continue

            track_sorted = track.sort_values('frame')
            frames = track_sorted['frame'].values
            x = track_sorted['x'].values * pixel_size
            y = track_sorted['y'].values * pixel_size

            frame_diffs = frames[lag_N:] - frames[:-lag_N]
            valid_mask = (frame_diffs == lag_N)

            if not np.any(valid_mask):
                continue

            dx = (x[lag_N:] - x[:-lag_N])[valid_mask]
            dy = (y[lag_N:] - y[:-lag_N])[valid_mask]
            step_distances = np.sqrt(dx**2 + dy**2)
            jumps.extend(step_distances)

        return np.array(jumps)

    # ================= TRANSFORMATION MATRIX HELPERS =================

    def find_transformation_matrix(self, field_name=None):
        """Looks for transformation_matrix.npy first in relevant field results folder, then in directory where config is located."""
        candidates = []
        if field_name and field_name in self.field_dirs_map:
            for s_dir in self.get_search_dirs_for_field(field_name):
                candidates.append(os.path.join(s_dir, "transformation_matrix.npy"))

        if self.root_dir:
            candidates.append(os.path.join(self.root_dir, "transformation_matrix.npy"))
            glob_matches = glob.glob(os.path.join(self.root_dir, "**", "transformation_matrix.npy"), recursive=True)
            for gm in glob_matches:
                if gm not in candidates:
                    candidates.append(gm)

        for path in candidates:
            if os.path.exists(path):
                try:
                    tmat = np.load(path)
                    return tmat, path
                except Exception as e:
                    print(f"Error loading transformation matrix from {path}: {e}")
        return None, None

    def transform_track_coordinates(self, x, y, tmat):
        """Transforms coordinate arrays (x, y) using transformation_matrix.npy."""
        if tmat is None:
            return x, y
        try:
            x_arr = np.asarray(x, dtype=np.float64)
            y_arr = np.asarray(y, dtype=np.float64)
            pts = np.vstack([x_arr, y_arr, np.ones_like(x_arr)])

            # Ensure 3x3 matrix shape for inverse calculation
            if tmat.shape == (2, 3):
                tmat_3x3 = np.vstack([tmat, [0, 0, 1]])
            elif tmat.shape == (3, 3):
                tmat_3x3 = tmat
            else:
                return x, y

            # StackReg matrices map Target (L) -> Source (R) for image resampling.
            # To map track coordinates from Source (R) -> Target (L), invert the matrix.
            inv_tmat = np.linalg.inv(tmat_3x3)
            res = inv_tmat @ pts

            if np.any(res[2] != 0):
                return res[0] / res[2], res[1] / res[2]
            return res[0], res[1]
        except Exception as e:
            print(f"Error transforming track coordinates: {e}")
            return x, y

    # ================= FILTER CONFIGURATION =================
    def _filter_config_widgets(self):
        return {
            'filter_min_track_length': self.spin_min_len,
            'filter_max_track_length': self.spin_max_len,
            'filter_min_snr': self.spin_min_snr,
            'filter_max_snr': self.spin_max_snr,
            'filter_start_frame': self.spin_start_frame,
            'filter_end_frame': self.spin_end_frame,
            'filter_min_diff_loc_precision': self.spin_min_diff_loc_prec,
            'filter_max_diff_loc_precision': self.spin_max_diff_loc_prec,
            'filter_min_spot_precision': self.spin_min_spot_prec,
            'filter_max_spot_precision': self.spin_max_spot_prec,
            'filter_max_radial_distance': self.spin_max_radial_dist,
            'filter_remove_negative_d': self.chk_remove_neg,
            'filter_apply_mask': self.chk_apply_mask,
            'filter_remove_radial_cells': self.chk_remove_radial_cells,
            'filter_mask_pattern': self.edit_mask_pattern,
            'filter_mask_channel': self.combo_mask_channel,
            'filter_isingle_l_enabled': self.chk_filter_intensity_L,
            'filter_isingle_r_enabled': self.chk_filter_intensity_R,
            'filter_isingle_l_value': self.spin_isingle_L,
            'filter_isingle_r_value': self.spin_isingle_R,
        }
    def _filter_config_values(self):
        values = {}
        for key, widget in self._filter_config_widgets().items():
            if isinstance(widget, QCheckBox):
                values[key] = widget.isChecked()
            elif isinstance(widget, QLineEdit):
                values[key] = widget.text().strip()
            elif isinstance(widget, QComboBox):
                values[key] = widget.currentText()
            else:
                values[key] = widget.value()
        return values
    def _restore_filter_config(self, config):
        widgets = self._filter_config_widgets()
        for key, widget in widgets.items():
            if key not in config:
                continue
            value = config[key]
            previous = widget.blockSignals(True)
            try:
                if isinstance(widget, QCheckBox):
                    widget.setChecked(bool(value))
                elif isinstance(widget, QLineEdit):
                    widget.setText(str(value))
                elif isinstance(widget, QComboBox):
                    idx = widget.findText(str(value))
                    if idx >= 0:
                        widget.setCurrentIndex(idx)
                else:
                    widget.setValue(value)
            finally:
                widget.blockSignals(previous)
        # Mask search normally enables the checkbox automatically; restore the
        # explicitly saved enabled state after searching.
        if 'filter_mask_pattern' in config:
            self.search_and_load_masks(refresh=False)
            if 'filter_apply_mask' in config:
                wanted = bool(config['filter_apply_mask'])
                available = bool(self.field_masks) or self.global_mask is not None
                self.chk_apply_mask.blockSignals(True)
                self.chk_apply_mask.setChecked(wanted and available)
                self.chk_apply_mask.blockSignals(False)
                if wanted and not available:
                    QMessageBox.warning(self, "Mask Filter Not Restored",
                                        "Saved mask filtering was enabled, but no matching masks were found. The mask filter is disabled.")
        self.update_mask_info_label()
    def save_filters_to_config(self):
        filepath = self.selected_config_path
        if not filepath or not os.path.isfile(filepath):
            QMessageBox.warning(self, "No Config Selected",
                                "No existing experiment configuration file is selected. Load an experiment with a config file first.")
            return
        values = self._filter_config_values()
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                original = f.readlines()
            # Preserve unrelated lines verbatim, including their whitespace.
            # Replace previously saved filter keys without creating duplicates.
            remaining = dict(values)
            output = []
            for line in original:
                match = re.match(r'^(\s*)(filter_[a-z0-9_]+)(\s*[=:]\s*)(.*?)(\r?\n?)$', line, re.I)
                if match and match.group(2).lower() in values:
                    key = match.group(2).lower()
                    if key in remaining:
                        output.append(f"{match.group(1)}{match.group(2)}{match.group(3)}{values[key]}{match.group(5)}")
                        remaining.pop(key)
                    continue
                output.append(line)
            if remaining:
                if output and not output[-1].endswith(('\n', '\r')):
                    output.append('\n')
                output.extend(f"{key} = {value}\n" for key, value in remaining.items())
            # Atomic replacement avoids leaving a partially written config.
            import tempfile
            fd, temp_path = tempfile.mkstemp(prefix='.filters_', suffix='.tmp', dir=os.path.dirname(filepath))
            try:
                with os.fdopen(fd, 'w', encoding='utf-8', newline='') as f:
                    f.writelines(output)
                os.replace(temp_path, filepath)
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
        except Exception as e:
            QMessageBox.critical(self, "Save Filters Failed", f"Could not save filters to config:\n{e}")
            return
        QMessageBox.information(self, "Filters Saved", f"Saved current filters to:\n{filepath}")
    # ================= CONFIG PARSING =================

    def parse_config_file(self, filepath):
        config = {}
        PIXEL_KEYS = {'pixel_size', 'pixel_length', 'pixelsize', 'px_size', 'pixel_sz', 'pixel', 'px'}
        FRAME_KEYS = {'frame_time', 'frame_interval', 'frametime', 'exposure_time', 'exposure', 'time_step', 'timestep', 'dt', 'frame_duration', 'frame_period'}
        ALEX_KEYS = {'alex', 'alex_flag', 'alex_mode', 'use_alex', 'is_alex'}
        PRECISION_KEYS = {'localisation_precision', 'localization_precision', 'loc_prec', 'loc_precision', 'precision', 'sigma'}
        CHANNEL_KEYS = {'channel', 'channel_name', 'chan', 'channels', 'active_channel', 'target_channel', 'im_channel', 'image_channel'}

        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.split('#')[0].split('//')[0].strip()
                    if not line:
                        continue

                    if '=' in line:
                        key, val = line.split('=', 1)
                    elif ':' in line:
                        key, val = line.split(':', 1)
                    elif '\t' in line:
                        key, val = line.split('\t', 1)
                    else:
                        parts = line.split(maxsplit=1)
                        if len(parts) == 2:
                            key, val = parts
                        else:
                            continue

                    key = key.strip().lower().replace(' ', '_')
                    val = val.strip()

                    if key in self._filter_config_widgets():
                        widget = self._filter_config_widgets()[key]
                        try:
                            if isinstance(widget, QCheckBox):
                                if val.lower() not in ('true', 'false', '1', '0', 'yes', 'no', 'on', 'off'):
                                    continue
                                config[key] = val.lower() in ('true', '1', 'yes', 'on')
                            elif isinstance(widget, (QLineEdit, QComboBox)):
                                config[key] = val
                            elif isinstance(widget, QSpinBox):
                                config[key] = int(val)
                            else:
                                config[key] = float(val)
                        except ValueError:
                            print(f"Invalid filter config value for {key}: {val}")
                    elif key in PIXEL_KEYS:
                        m = re.search(r"[-+]?\d*\.\d+|\d+", val)
                        if m:
                            config['pixel_size'] = float(m.group())
                    elif key in FRAME_KEYS:
                        m = re.search(r"[-+]?\d*\.\d+|\d+", val)
                        if m:
                            ft = float(m.group())
                            if ft < 0.1:
                                ft *= 1000.0
                            config['frame_time'] = ft
                    elif key in ALEX_KEYS:
                        val_lower = val.lower()
                        if val_lower in ['true', '1', 'yes', 't', 'on']:
                            config['alex'] = True
                        elif val_lower in ['false', '0', 'no', 'f', 'off']:
                            config['alex'] = False
                    elif key in PRECISION_KEYS:
                        m = re.search(r"[-+]?\d*\.\d+|\d+", val)
                        if m:
                            config['localisation_precision'] = float(m.group())
                    elif key in CHANNEL_KEYS:
                        val_lower = val.lower()
                        if 'right' in val_lower or val_lower == 'r' or val_lower == '2':
                            config['channel'] = "Right Channel (R)"
                        elif 'left' in val_lower or val_lower == 'l' or val_lower == '1':
                            config['channel'] = "Left Channel (L)"
                        elif 'both' in val_lower or 'overlay' in val_lower or val_lower == '0':
                            config['channel'] = "Both Channels (Overlay)"
                        else:
                            config['channel'] = val.strip()
        except Exception as e:
            print(f"Error parsing config file {filepath}: {e}")
        return config

    def has_config_conflicts(self, parsed_configs):
        configs = list(parsed_configs.values())
        if len(configs) <= 1:
            return False

        keys = ['pixel_size', 'frame_time', 'alex', 'localisation_precision', 'channel']
        for k in keys:
            vals = [c[k] for c in configs if k in c]
            if len(vals) > 1:
                first = vals[0]
                for v in vals[1:]:
                    if isinstance(first, float) or isinstance(v, float):
                        if abs(first - v) > 1e-6:
                            return True
                    else:
                        if first != v:
                            return True
        return False

    def update_default_bin_size(self):
        dt_ms = self.spin_exposure.value()
        is_alex = self.chk_alex.isChecked()

        dt_sec = (dt_ms / 1000.0) * (2.0 if is_alex else 1.0)

        # Set a clean, realistic default bin size in um^2/s
        if self.loc_precision is not None:
            sigma = self.loc_precision
            bin_size = (sigma ** 2) / (4.0 * dt_sec) if dt_sec > 0 else 0.02
        else:
            bin_size = 0.02

        bin_size = float(np.clip(bin_size, 0.001, 2.0))

        self.spin_bin_size.blockSignals(True)
        self.spin_bin_size.setValue(bin_size)
        self.spin_bin_size.blockSignals(False)

    def on_estimator_changed(self):
        mode = self.combo_estimator.currentText()
        is_cve = mode.startswith("CVE")

        # CVE requires >= 3 frames (N >= 2 contiguous displacements) for lag-1 covariance
        if is_cve:
            self.spin_min_len.setMinimum(3)
            if self.spin_min_len.value() < 3:
                self.spin_min_len.blockSignals(True)
                self.spin_min_len.setValue(3)
                self.spin_min_len.blockSignals(False)
        else:
            self.spin_min_len.setMinimum(2)

        self.combo_blur_r.setEnabled(is_cve)
        self.recalculate_and_refresh()

    def update_jump_bin_size_from_loc_prec(self, loc_prec_um=None):
        """Sets jump distance bin width to the propagated 2D jump localization error √2·σ (μm)."""
        sigma_um = self._get_effective_loc_precision_um() if loc_prec_um is None else float(loc_prec_um)
        jump_err_um = float(np.clip(np.sqrt(2.0) * sigma_um, 0.0001, 10.0))
        self._jump_binning_mode = "bin_size"
        self.spin_jump_bin_size.blockSignals(True)
        self.spin_jump_bin_size.setValue(jump_err_um)
        self.spin_jump_bin_size.blockSignals(False)

    def reset_jump_bin_size_to_loc_error(self):
        """Handler for resetting jump distance bin width back to √2·σ."""
        self.update_jump_bin_size_from_loc_prec()
        self.refresh_all_plots()

    def on_jump_bin_size_changed(self, value):
        """Switches jump distance histogram to explicit bin-width mode when edited manually."""
        self._jump_binning_mode = "bin_size"
        self.refresh_all_plots()

    def on_jump_bins_changed(self, value):
        """Switches jump distance histogram to explicit bin-count mode when edited manually."""
        self._jump_binning_mode = "num_bins"
        self.refresh_all_plots()

    def on_loc_prec_changed(self, value_nm):
        """Keeps self.loc_precision (μm) and jump bin width (√2·σ) synced when spin_loc_prec is edited."""
        self.loc_precision = float(value_nm) / 1000.0
        self.update_jump_bin_size_from_loc_prec(self.loc_precision)
        self.recalculate_and_refresh()

    def calculate_loc_precision_from_trajectories(self):
        """Calculates 1D localization precision σ from trajectory precision data on user request,
        updates localization precision controls, and sets jump distance bin width to √2·σ."""
        if self.trajectories_df.empty:
            QMessageBox.warning(self, "No Data", "No trajectory data loaded to calculate localization precision.")
            return

        selected_sample = self.sample_selector.currentText()
        if selected_sample == "All Samples Combined" or not selected_sample:
            active_df = self.trajectories_df
        else:
            active_df = self.trajectories_df[self.trajectories_df['sample'] == selected_sample]

        if self.channel_selector.isVisible():
            selected_chan = self.channel_selector.currentText()
            if selected_chan in ("Left Channel (L)", "Right Channel (R)"):
                active_df = active_df[active_df['channel'] == selected_chan]

        active_df = self.filter_df_by_field(active_df)

        if active_df.empty:
            QMessageBox.warning(self, "No Data", "No trajectory spots match the active sample/channel/field selection.")
            return

        if {'precision_x', 'precision_y'}.issubset(active_df.columns):
            px_nm = pd.to_numeric(active_df['precision_x'], errors='coerce').dropna()
            py_nm = pd.to_numeric(active_df['precision_y'], errors='coerce').dropna()
            px_nm = px_nm[(px_nm > 0) & (px_nm < 1000.0)]
            py_nm = py_nm[(py_nm > 0) & (py_nm < 1000.0)]
            if px_nm.empty or py_nm.empty:
                QMessageBox.warning(
                    self, "Invalid Precision Data",
                    "No valid positive values found in 'precision_x' and 'precision_y'."
                )
                return
            med_x_nm = float(np.median(px_nm))
            med_y_nm = float(np.median(py_nm))
            sigma_1d_nm = 0.5 * (med_x_nm + med_y_nm)
            detail_msg = (
                f"• <b>Median σ_x:</b> {med_x_nm:.2f} nm (n={len(px_nm)})<br>"
                f"• <b>Median σ_y:</b> {med_y_nm:.2f} nm (n={len(py_nm)})<br>"
            )
        elif 'precision' in active_df.columns:
            p_nm = pd.to_numeric(active_df['precision'], errors='coerce').dropna()
            p_nm = p_nm[(p_nm > 0) & (p_nm < 1000.0)]
            if p_nm.empty:
                QMessageBox.warning(
                    self, "Invalid Precision Data",
                    "No valid positive values found in 'precision'."
                )
                return
            sigma_1d_nm = float(np.median(p_nm))
            detail_msg = f"• <b>Median σ:</b> {sigma_1d_nm:.2f} nm (n={len(p_nm)})<br>"
        else:
            QMessageBox.warning(
                self, "Missing Columns",
                "Trajectory data does not contain 'precision_x'/'precision_y' or 'precision' columns."
            )
            return

        sigma_1d_um = sigma_1d_nm / 1000.0
        jump_err_um = float(np.sqrt(2.0) * sigma_1d_um)

        self.loc_precision = sigma_1d_um
        self.spin_loc_prec.blockSignals(True)
        self.spin_loc_prec.setValue(sigma_1d_nm)
        self.spin_loc_prec.blockSignals(False)

        self.update_jump_bin_size_from_loc_prec(sigma_1d_um)
        self.update_default_bin_size()
        self.recalculate_and_refresh()

        QMessageBox.information(
            self,
            "Localization Precision Calculated",
            f"Calculated localization precision from trajectory data:<br><br>"
            f"{detail_msg}"
            f"• <b>1D Loc. Precision (σ):</b> {sigma_1d_nm:.2f} nm ({sigma_1d_um:.4f} μm)<br>"
            f"• <b>2D Jump Error (√2·σ):</b> {jump_err_um * 1000.0:.2f} nm ({jump_err_um:.4f} μm)<br><br>"
            f"Jump distance histogram bin width has been set to <b>{jump_err_um:.4f} μm</b>."
        )

    def on_frame_time_or_alex_changed(self):
        self.update_default_bin_size()
        self.recalculate_and_refresh()

    def on_sample_changed(self):
        self._invalidate_colocalisation()
        self.clear_fits()
        self.update_field_selector_items()
        self.update_channel_visibility()
        self.recalculate_and_refresh()

    def on_channel_changed(self):
        self.clear_fits()
        self.refresh_all_plots()
        
    def on_intensity_filter_changed(self):
        self._invalidate_colocalisation()
        self.clear_fits()
        self.refresh_all_plots()

    def _get_checked_fields(self):
        """Returns list of field names currently checked in the UI checkboxes."""
        return [fname for fname, cb in self.field_checkboxes.items() if cb.isChecked()]

    def get_selected_fields(self):
        """Returns list of field names currently applied in the multi-field selector."""
        return list(self.applied_selected_fields)

    def _update_selected_fields_button_state(self):
        """Updates the Update Selected Fields button appearance when pending changes exist."""
        if not hasattr(self, 'btn_update_selected_fields'):
            return
        has_pending = (self._get_checked_fields() != self.applied_selected_fields)
        if has_pending:
            self.btn_update_selected_fields.setText("Update Selected Fields*")
            self.btn_update_selected_fields.setStyleSheet(
                "font-weight: bold; background-color: #d97706; color: white; padding: 5px;"
            )
        else:
            self.btn_update_selected_fields.setText("Update Selected Fields")
            self.btn_update_selected_fields.setStyleSheet(
                "font-weight: bold; background-color: #008080; color: white; padding: 5px;"
            )

    def filter_df_by_field(self, df):
        """Filters a DataFrame containing a 'field' column according to the active Field Selection mode."""
        if df.empty or 'field' not in df.columns:
            return df
        selected_field = self.field_selector.currentText()
        if selected_field == "-- Selected Fields --":
            return df[df['field'].isin(self.get_selected_fields())]
        elif selected_field and selected_field != "-- All Fields --":
            return df[df['field'] == selected_field]
        return df

    def get_field_title_suffix(self):
        """Builds a concise title suffix describing the active field selection."""
        selected_field = self.field_selector.currentText()
        if not selected_field or selected_field == "-- All Fields --":
            return ""
        if selected_field == "-- Selected Fields --":
            chosen = self.get_selected_fields()
            total = len(self.field_checkboxes)
            if len(chosen) <= 3:
                return f" | Fields: {', '.join(chosen) if chosen else 'None'}"
            return f" | Selected Fields ({len(chosen)}/{total})"
        return f" | Field: {selected_field}"

    def select_all_fields(self):
        for cb in self.field_checkboxes.values():
            cb.blockSignals(True)
            cb.setChecked(True)
            cb.blockSignals(False)
        self._update_selected_fields_button_state()

    def deselect_all_fields(self):
        for cb in self.field_checkboxes.values():
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)
        self._update_selected_fields_button_state()

    def apply_selected_fields(self):
        """Applies checked fields and refreshes fits and plots."""
        self.applied_selected_fields = self._get_checked_fields()
        self._invalidate_colocalisation()
        self._update_selected_fields_button_state()
        self.clear_fits()
        self.cell_analyser_tab.sync_field_from_parent()
        self.foci_tracker_tab.sync_field_from_parent()
        self.refresh_all_plots()

    def on_field_changed(self):
        self._invalidate_colocalisation()
        is_multi = (self.field_selector.currentText() == "-- Selected Fields --")
        self.selected_fields_container.setVisible(is_multi)
        self.update_mask_info_label()
        self.clear_fits()
        self.populate_field_images()
        self.cell_analyser_tab.sync_field_from_parent()
        self.refresh_all_plots()

    def update_field_selector_items(self):
        self.field_selector.blockSignals(True)
        self.field_selector.clear()

        # Clear existing checkboxes
        for cb in self.field_checkboxes.values():
            self.fields_checkbox_layout.removeWidget(cb)
            cb.deleteLater()
        self.field_checkboxes.clear()
        self.applied_selected_fields = []

        if not self.trajectories_df.empty:
            selected_sample = self.sample_selector.currentText()
            if selected_sample == "All Samples Combined" or not selected_sample:
                fields = sorted(self.trajectories_df['field'].unique().tolist())
            else:
                sample_df = self.trajectories_df[self.trajectories_df['sample'] == selected_sample]
                fields = sorted(sample_df['field'].unique().tolist())

            self.field_selector.addItem("-- All Fields --")
            if len(fields) > 1:
                self.field_selector.addItem("-- Selected Fields --")

            for f in fields:
                self.field_selector.addItem(f)
                cb = QCheckBox(f)
                cb.setChecked(True)
                cb.stateChanged.connect(self._update_selected_fields_button_state)
                self.fields_checkbox_layout.insertWidget(self.fields_checkbox_layout.count() - 1, cb)
                self.field_checkboxes[f] = cb

            self.applied_selected_fields = list(fields)

        self._update_selected_fields_button_state()
        self.selected_fields_container.setVisible(False)
        self.spatial_tab.populate_fields()
        self.field_selector.blockSignals(False)
        self.populate_field_images()
        self.cell_analyser_tab.populate_fields()
        self.foci_tracker_tab.populate_fields()
        self.refresh_all_plots()

    # ================= DIRECTORY & TRAJECTORY SCANNING =================

    def _iter_field_result_files(self, pattern: str, exclude_substr: str = None):
        """Yields (filepath, sample_label, sample_dir, field_name, field_dir, channel, chan_code)
        for matching files under self.root_dir, skipping per-cell subdirectories."""
        search_pattern = os.path.join(self.root_dir, "**", pattern)
        for filepath in glob.glob(search_pattern, recursive=True):
            norm_path = os.path.normpath(filepath)
            path_parts = norm_path.split(os.sep)

            if any(part.startswith("cell_") or part.startswith("cell") for part in path_parts[:-1]):
                continue

            filename = os.path.basename(norm_path)
            if exclude_substr and exclude_substr in filename:
                continue

            parent_dir = os.path.dirname(norm_path)
            parent_folder = os.path.basename(parent_dir)

            if parent_folder == "results":
                field_dir = os.path.dirname(parent_dir)
                field_name = os.path.basename(field_dir)
                sample_dir = os.path.dirname(field_dir)
            elif parent_folder.endswith("_results"):
                field_dir = parent_dir
                field_name = parent_folder[:-8].rstrip('_')
                sample_dir = os.path.dirname(parent_dir)
            else:
                field_dir = parent_dir
                field_name = parent_folder
                sample_dir = os.path.dirname(parent_dir)

            sample_label = os.path.basename(sample_dir)

            if "R_channel" in filename or "_R_" in filename or "_R." in filename:
                channel, chan_code = "Right Channel (R)", "R"
            else:
                channel, chan_code = "Left Channel (L)", "L"

            yield norm_path, sample_label, sample_dir, field_name, field_dir, channel, chan_code

    def _load_track_metric_map(self, pattern: str, exclude_substr: str = None, label: str = "metric") -> dict:
        """Loads 2-column (track_id, value) TSV files into a {global_track_id: float} dictionary."""
        metric_map = {}
        for fpath, _, _, field_name, _, _, chan_code in self._iter_field_result_files(pattern, exclude_substr):
            try:
                df = pd.read_csv(fpath, sep='\t', header=None)
                if df.shape[1] >= 2:
                    tids = pd.to_numeric(df.iloc[:, 0], errors='coerce')
                    vals = pd.to_numeric(df.iloc[:, 1], errors='coerce')
                    for tid_val, val in zip(tids, vals):
                        if pd.notna(tid_val) and pd.notna(val):
                            tid_str = str(int(round(tid_val))) if float(tid_val).is_integer() else str(tid_val)
                            metric_map[f"{field_name}_{chan_code}_{tid_str}"] = float(val)
            except Exception as e:
                print(f"Error reading {label} file {fpath}: {e}")
        return metric_map
    
    def scan_and_load_directory(self):
        self._invalidate_colocalisation()
        """Scans directory for config files and field results folders containing trajectories."""
        if not self.root_dir or not os.path.exists(self.root_dir):
            return

        config_pattern = os.path.join(self.root_dir, "**", "*config*.txt")
        config_files = [f for f in glob.glob(config_pattern, recursive=True) if f.endswith('.txt')]

        parsed_configs = {}
        for cfg_file in config_files:
            cfg = self.parse_config_file(cfg_file)
            if cfg:
                parsed_configs[cfg_file] = cfg

        selected_cfg = {}
        self.selected_config_path = None
        cached_path = getattr(QApplication.instance(), '_pystachio_selected_config', None)

        if isinstance(cached_path, str) and cached_path in parsed_configs:
            selected_cfg = parsed_configs[cached_path]
            self.selected_config_path = cached_path
        elif len(parsed_configs) == 1:
            self.selected_config_path = next(iter(parsed_configs))
            selected_cfg = parsed_configs[self.selected_config_path]
        elif len(parsed_configs) > 1:
            if self.has_config_conflicts(parsed_configs):
                self.selected_config_path = next(iter(parsed_configs))
                selected_cfg = parsed_configs[self.selected_config_path]
            else:
                # Keep the existing merged acquisition values, but use one
                # concrete file as the filter save/load target.
                self.selected_config_path = next(iter(parsed_configs))
                for cfg in parsed_configs.values():
                    selected_cfg.update({k: v for k, v in cfg.items() if not k.startswith('filter_')})
                selected_cfg.update({k: v for k, v in parsed_configs[self.selected_config_path].items() if k.startswith('filter_')})

        if selected_cfg:
            if 'pixel_size' in selected_cfg:
                self.spin_pixel_size.blockSignals(True)
                self.spin_pixel_size.setValue(selected_cfg['pixel_size'])
                self.spin_pixel_size.blockSignals(False)
            if 'frame_time' in selected_cfg:
                self.spin_exposure.blockSignals(True)
                self.spin_exposure.setValue(selected_cfg['frame_time'])
                self.spin_exposure.blockSignals(False)
            if 'alex' in selected_cfg:
                self.chk_alex.blockSignals(True)
                self.chk_alex.setChecked(selected_cfg['alex'])
                self.chk_alex.blockSignals(False)
            if 'localisation_precision' in selected_cfg:
                self.loc_precision = selected_cfg['localisation_precision']
                loc_prec_nm = self.loc_precision * 1000.0  # um -> nm
                self.spin_loc_prec.blockSignals(True)
                self.spin_loc_prec.setValue(loc_prec_nm)
                self.spin_loc_prec.blockSignals(False)
            else:
                self.loc_precision = float(self.spin_loc_prec.value()) / 1000.0
            self.config_channel = selected_cfg.get('channel', "Left Channel (L)")

        self.update_jump_bin_size_from_loc_prec(self._get_effective_loc_precision_um())
        self.update_default_bin_size()

        # Load per-track auxiliary TSV tables
        self.diff_loc_precision_map = self._load_track_metric_map(
            "*diff_coeff_loc_precision_data*.tsv", label="diffusion loc precision"
        )
        self.precomputed_diff_coeff_map = self._load_track_metric_map(
            "*diff_coeff_data*.tsv", exclude_substr="loc_precision", label="diffusion coeff"
        )

        # Scan Trajectories
        traj_entries = list(self._iter_field_result_files("*_trajectories.tsv"))
        print(f"\n[INFO] Found {len(traj_entries)} trajectory file(s) in '{self.root_dir}'\n", flush=True)

        if not traj_entries:
            self.lbl_stats.setText("No *_trajectories.tsv files found.")
            self.trajectories_df = pd.DataFrame()
            self.field_dirs_map = {}
            self.field_isingle_data = []
            self.populate_sample_dropdown([])
            self.update_channel_visibility()
            return

        traj_list = []
        self.field_dirs_map = {}

        for traj_path, sample_label, sample_dir, field_name, field_dir, channel, chan_code in traj_entries:
            self.field_dirs_map[field_name] = {
                "traj_dir": field_dir,
                "sample_dir": sample_dir,
            }

            try:
                df = pd.read_csv(traj_path, sep='\t')
                df['sample'] = sample_label
                df['field'] = field_name
                df['channel'] = channel

                raw_id_col = next((c for c in ('trajectory', 'track_id') if c in df.columns), None)
                if raw_id_col:
                    df['global_track_id'] = f"{field_name}_{chan_code}_" + df[raw_id_col].astype(str)
                else:
                    df['global_track_id'] = f"{field_name}_{chan_code}_tr" + df.index.astype(str)

                traj_list.append(df)
            except Exception as e:
                print(f"Error reading {traj_path}: {e}")

        # Scan and process field iSingle dat files across discovered fields
        self.load_and_process_field_isingle_files()
        if hasattr(self, 'edit_mask_pattern') and self.edit_mask_pattern.text().strip():
            self.search_and_load_masks(refresh=False)

        if traj_list:
            self.trajectories_df = pd.concat(traj_list, ignore_index=True)

            # Dynamically set whole-track frame bounds and synchronized cutoff frame
            if 'frame' in self.trajectories_df.columns and not self.trajectories_df.empty:
                max_dataset_frame = int(self.trajectories_df['frame'].max())

                self.spin_start_frame.blockSignals(True)
                self.spin_start_frame.setValue(0)
                self.spin_start_frame.blockSignals(False)

                self.spin_end_frame.blockSignals(True)
                self.spin_end_frame.setValue(max_dataset_frame)
                self.spin_end_frame.blockSignals(False)

                initial_cutoff = int(np.round(max_dataset_frame * (self.spin_isingle_fraction.value() / 100.0)))
                self.spin_frame_cutoff.blockSignals(True)
                self.spin_frame_cutoff.setValue(initial_cutoff)
                self.spin_frame_cutoff.blockSignals(False)

            samples = sorted(self.trajectories_df['sample'].unique().tolist())
            self.populate_sample_dropdown(samples)
        else:
            self.trajectories_df = pd.DataFrame()
            self.populate_sample_dropdown([])

        self.update_channel_visibility()
        if selected_cfg:
            self._restore_filter_config(selected_cfg)
        self.recalculate_and_refresh()

    def _read_dat_floats(self, filepath):
        """Helper to parse numeric float values from iSingle .dat files."""
        vals = []
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                matches = re.findall(r"[-+]?(?:\d*\.\d+|\d+)", content)
                for m in matches:
                    v = float(m)
                    if v > 0:
                        vals.append(v)
        except Exception as e:
            print(f"Error reading i_single dat file {filepath}: {e}")
        return vals

    def load_and_process_field_isingle_files(self):
        """Scans trajectory directories for channel i_single peak files, calculates channel-specific averages,
        updates spinbox values independently for L and R, and prepares boxplot data.
        """
        self.field_isingle_data = []

        if not self.field_dirs_map:
            return

        for field_name, field_dir in self.field_dirs_map.items():
            search_dirs = self.get_search_dirs_for_field(field_name)

            for s_dir in search_dirs:
                if not os.path.exists(s_dir):
                    continue

                l_files = (
                    glob.glob(os.path.join(s_dir, "*L_channel_i_single_peak.dat")) +
                    glob.glob(os.path.join(s_dir, "*L_channel_i_single.dat"))
                )
                r_files = (
                    glob.glob(os.path.join(s_dir, "*R_channel_i_single_peak.dat")) +
                    glob.glob(os.path.join(s_dir, "*R_channel_i_single.dat"))
                )
                gen_files = (
                    glob.glob(os.path.join(s_dir, "*_channel_i_single_peak.dat")) +
                    glob.glob(os.path.join(s_dir, "*_channel_i_single.dat")) +
                    glob.glob(os.path.join(s_dir, "*_i_single_peak.dat")) +
                    glob.glob(os.path.join(s_dir, "*_i_single.dat"))
                )

                for fpath in set(l_files):
                    vals = self._read_dat_floats(fpath)
                    for v in vals:
                        self.field_isingle_data.append({
                            'field': field_name,
                            'channel': 'Left Channel (L)',
                            'i_single': v
                        })

                for fpath in set(r_files):
                    vals = self._read_dat_floats(fpath)
                    for v in vals:
                        self.field_isingle_data.append({
                            'field': field_name,
                            'channel': 'Right Channel (R)',
                            'i_single': v
                        })

                if not l_files and not r_files:
                    for fpath in set(gen_files):
                        vals = self._read_dat_floats(fpath)
                        for v in vals:
                            self.field_isingle_data.append({
                                'field': field_name,
                                'channel': 'Single Channel',
                                'i_single': v
                            })

        if self.field_isingle_data:
            df_is = pd.DataFrame(self.field_isingle_data)

            # Left channel / Single channel average
            df_L = df_is[df_is['channel'].isin(['Left Channel (L)', 'Single Channel'])]
            if not df_L.empty:
                mean_L = df_L['i_single'].mean()
                if not np.isnan(mean_L) and mean_L > 0:
                    self.spin_isingle_L.blockSignals(True)
                    self.spin_isingle_L.setValue(float(mean_L))
                    self.spin_isingle_L.blockSignals(False)

            # Right channel average
            df_R = df_is[df_is['channel'] == 'Right Channel (R)']
            if not df_R.empty:
                mean_R = df_R['i_single'].mean()
                if not np.isnan(mean_R) and mean_R > 0:
                    self.spin_isingle_R.blockSignals(True)
                    self.spin_isingle_R.setValue(float(mean_R))
                    self.spin_isingle_R.blockSignals(False)

    def select_new_directory(self):
        selected_dir = QFileDialog.getExistingDirectory(self, "Select Experiment Directory", self.root_dir or ".")
        if selected_dir:
            self.root_dir = os.path.abspath(selected_dir)
            self.lbl_root_dir.setText(self.root_dir)
            self.scan_and_load_directory()

    def populate_sample_dropdown(self, samples):
        self.sample_selector.blockSignals(True)
        self.sample_selector.clear()

        if samples:
            if len(samples) > 1:
                self.sample_selector.addItem("All Samples Combined")
            for s in samples:
                self.sample_selector.addItem(s)

        self.sample_selector.blockSignals(False)
        self.update_field_selector_items()
        self.update_channel_visibility()
        self.recalculate_and_refresh()

    def populate_field_images(self):
        """Delegates image list population to SingleFieldInspectorTab."""
        if hasattr(self, 'single_field_tab'):
            self.single_field_tab.populate_field_images()

    # ================= DIFFUSION & SNR CALCULATIONS =================

    def _get_field_geometry(self, fields):
        """Returns a dict mapping field_name -> {'center_x', 'center_y', 'ref_radius_px', 'width', 'height'}."""
        geom_map = {}
        default_frame_size = self.get_parameter_default('frame_size', None)
        for field in fields:
            geom = None
            for s_dir in self.get_search_dirs_for_field(field):
                for pat in ("*L_avg*.[tT][iI][fF]*", "*R_avg*.[tT][iI][fF]*", "*BF*.[tT][iI][fF]*", "*.[tT][iI][fF]*"):
                    matches = glob.glob(os.path.join(s_dir, pat))
                    if matches:
                        try:
                            with Image.open(matches[0]) as im:
                                w, h = im.size
                                if w > 0 and h > 0:
                                    geom = {
                                        'center_x': w / 2.0,
                                        'center_y': h / 2.0,
                                        'ref_radius_px': min(w, h) / 2.0,
                                        'width': float(w),
                                        'height': float(h),
                                    }
                                    break
                        except Exception:
                            pass
                if geom is not None:
                    break

            if geom is None and default_frame_size is not None:
                try:
                    if isinstance(default_frame_size, (tuple, list)) and len(default_frame_size) >= 2:
                        w, h = float(default_frame_size[0]), float(default_frame_size[1])
                        if w > 0 and h > 0:
                            geom = {
                                'center_x': w / 2.0,
                                'center_y': h / 2.0,
                                'ref_radius_px': min(w, h) / 2.0,
                                'width': w,
                                'height': h,
                            }
                    elif isinstance(default_frame_size, (int, float)) and default_frame_size > 0:
                        w = h = float(default_frame_size)
                        geom = {
                            'center_x': w / 2.0,
                            'center_y': h / 2.0,
                            'ref_radius_px': w / 2.0,
                            'width': w,
                            'height': h,
                        }
                except Exception:
                    pass

            if geom is None and not self.trajectories_df.empty:
                f_df = self.trajectories_df[self.trajectories_df['field'] == field]
                if not f_df.empty and 'x' in f_df.columns and 'y' in f_df.columns:
                    min_x, max_x = float(f_df['x'].min()), float(f_df['x'].max())
                    min_y, max_y = float(f_df['y'].min()), float(f_df['y'].max())
                    cx = (min_x + max_x) / 2.0
                    cy = (min_y + max_y) / 2.0
                    ref_r = max((max_x - min_x) / 2.0, (max_y - min_y) / 2.0, 1.0)
                    geom = {
                        'center_x': cx,
                        'center_y': cy,
                        'ref_radius_px': ref_r,
                        'width': max_x - min_x,
                        'height': max_y - min_y,
                    }

            geom_map[field] = geom if geom is not None else {
                'center_x': 0.0,
                'center_y': 0.0,
                'ref_radius_px': 1.0,
                'width': 0.0,
                'height': 0.0,
            }
        return geom_map

    def _save_radial_filter_circle(self, field_geom_map):
        """Builds and saves the radial filter circle specification as radial_filter_circle.npy for SpatialMapTab overlay."""
        radial_pct = float(self.spin_max_radial_dist.value())
        fields_circles = {}
        for field, geom in field_geom_map.items():
            ref_r = float(geom.get('ref_radius_px', 0.0))
            radius_px = (radial_pct / 100.0) * ref_r if (radial_pct > 0 and ref_r > 0) else 0.0
            fields_circles[field] = {
                'center_x': float(geom.get('center_x', 0.0)),
                'center_y': float(geom.get('center_y', 0.0)),
                'radius_px': float(radius_px),
                'radius_pct': radial_pct,
                'ref_radius_px': ref_r,
                'width': float(geom.get('width', 0.0)),
                'height': float(geom.get('height', 0.0)),
            }

        first_circle = next(iter(fields_circles.values()), {
            'center_x': 0.0,
            'center_y': 0.0,
            'radius_px': 0.0,
            'radius_pct': radial_pct,
            'ref_radius_px': 0.0,
        })

        self.radial_filter_circle = {
            'enabled': radial_pct > 0,
            'radius_pct': radial_pct,
            'center_x': first_circle['center_x'],
            'center_y': first_circle['center_y'],
            'radius_px': first_circle['radius_px'],
            'ref_radius_px': first_circle['ref_radius_px'],
            'fields': fields_circles,
        }

        if radial_pct > 0 and self.root_dir and os.path.exists(self.root_dir):
            try:
                out_root = os.path.join(self.root_dir, "radial_filter_circle.npy")
                np.save(out_root, self.radial_filter_circle, allow_pickle=True)
            except Exception as e:
                print(f"Error saving radial_filter_circle.npy to root_dir: {e}")

            for field, c_data in fields_circles.items():
                for s_dir in self.get_search_dirs_for_field(field):
                    try:
                        np.save(os.path.join(s_dir, "radial_filter_circle.npy"), c_data, allow_pickle=True)
                        break
                    except Exception:
                        pass

    def get_radial_filter_circle(self, field_name=None):
        """Returns circle dict {'center_x', 'center_y', 'radius_px', 'radius_pct'} for the requested field,
        checking active state first and falling back to saved radial_filter_circle.npy on disk."""
        data = self.radial_filter_circle if isinstance(self.radial_filter_circle, dict) else {}

        if not data or data.get('radius_px', 0.0) <= 0:
            candidate_paths = []
            if field_name and field_name in self.field_dirs_map:
                for s_dir in self.get_search_dirs_for_field(field_name):
                    candidate_paths.append(os.path.join(s_dir, "radial_filter_circle.npy"))
            if self.root_dir:
                candidate_paths.append(os.path.join(self.root_dir, "radial_filter_circle.npy"))

            for p in candidate_paths:
                if os.path.exists(p):
                    try:
                        loaded = np.load(p, allow_pickle=True)
                        if hasattr(loaded, 'item'):
                            loaded = loaded.item()
                        if isinstance(loaded, dict):
                            data = loaded
                            break
                    except Exception as e:
                        print(f"Error loading radial_filter_circle.npy from {p}: {e}")

        if not data:
            return None

        fields_dict = data.get('fields', {})
        if field_name and field_name in fields_dict:
            c_info = fields_dict[field_name]
        elif fields_dict:
            c_info = next(iter(fields_dict.values()))
        else:
            c_info = data

        if c_info.get('radius_px', 0.0) > 0:
            return c_info
        return None

    def _load_tif_mask_objects(self, filepath):
        """Loads a single 2D TIFF mask (binary or integer-labeled) or a multi-frame TIFF
        stack of separate objects into a list of 2D boolean object masks.
        """
        slices = []
        with Image.open(filepath) as im:
            n_frames = getattr(im, "n_frames", 1)
            for frame_idx in range(n_frames):
                im.seek(frame_idx)
                arr = np.array(im)
                if arr.ndim == 3 and arr.shape[-1] in (3, 4):
                    arr = np.max(arr[..., :3], axis=-1)
                slices.append(arr)

        if not slices:
            return [], {}

        # Handle case where a 3D stack was read as a single 3D array (Z, H, W)
        if len(slices) == 1 and slices[0].ndim == 3:
            slices = [slices[0][z] for z in range(slices[0].shape[0])]

        is_stack = len(slices) > 1
        object_masks = []

        if is_stack:
            for sl in slices:
                obj_bool = sl > 0
                if np.any(obj_bool):
                    object_masks.append(obj_bool)
        else:
            arr = slices[0]
            pos_vals = arr[arr > 0]
            unique_vals = np.unique(pos_vals) if pos_vals.size > 0 else np.array([])
            if len(unique_vals) > 1 and np.issubdtype(arr.dtype, np.integer):
                for uid in unique_vals:
                    obj_bool = (arr == uid)
                    if np.any(obj_bool):
                        object_masks.append(obj_bool)
            elif pos_vals.size > 0:
                labeled, num_features = ndimage.label(arr > 0)
                for lbl_id in range(1, num_features + 1):
                    obj_bool = (labeled == lbl_id)
                    if np.any(obj_bool):
                        object_masks.append(obj_bool)

        h, w = slices[0].shape[:2]
        info = {
            'filepath': filepath,
            'filename': os.path.basename(filepath),
            'is_stack': is_stack,
            'n_slices': len(slices),
            'num_objects': len(object_masks),
            'shape': (h, w),
            'object_masks': object_masks,
        }
        return object_masks, info

    @staticmethod
    def _build_mask_glob_patterns(raw_pattern):
        """Converts a user prefix/filename/glob into TIFF glob patterns."""
        raw = os.path.basename(raw_pattern.strip())
        if not raw:
            return []
        has_ext = raw.lower().endswith(('.tif', '.tiff'))
        has_wild = any(ch in raw for ch in ('*', '?', '['))
        if has_ext:
            return [raw]
        if has_wild:
            return [f"{raw}.[tT][iI][fF]*"]
        return [f"{raw}*.[tT][iI][fF]*"]

    def search_and_load_masks(self, refresh=True):
        """Searches each field's results directories for a TIFF mask matching edit_mask_pattern."""
        raw_text = self.edit_mask_pattern.text().strip() if hasattr(self, 'edit_mask_pattern') else ""
        self.field_masks.clear()
        self.global_mask = None
        self.applied_mask_pattern = raw_text

        if not raw_text:
            self.chk_apply_mask.blockSignals(True)
            self.chk_apply_mask.setChecked(False)
            self.chk_apply_mask.blockSignals(False)
            self.update_mask_info_label()
            if refresh:
                self.recalculate_and_refresh()
            return

        patterns = self._build_mask_glob_patterns(raw_text)
        stem_target = os.path.splitext(os.path.basename(raw_text))[0].lower()

        for field_name in self.field_dirs_map:
            matched_file = None
            for s_dir in self.get_search_dirs_for_field(field_name):
                candidates = []
                for pat in patterns:
                    candidates.extend(glob.glob(os.path.join(s_dir, pat)))
                if candidates:
                    # Prefer exact stem match (e.g. fits_stack.tif over fits_stack_2.tif)
                    candidates = sorted(
                        set(candidates),
                        key=lambda p: (
                            os.path.splitext(os.path.basename(p))[0].lower() != stem_target,
                            os.path.basename(p).lower(),
                        ),
                    )
                    matched_file = candidates[0]
                    break

            if matched_file:
                try:
                    object_masks, info = self._load_tif_mask_objects(matched_file)
                    if object_masks:
                        self.field_masks[field_name] = info
                except Exception as e:
                    print(f"Error loading mask {matched_file} for field {field_name}: {e}")

        has_matches = bool(self.field_masks)
        self.chk_apply_mask.blockSignals(True)
        self.chk_apply_mask.setChecked(has_matches)
        self.chk_apply_mask.blockSignals(False)

        self.update_mask_info_label()
        if refresh:
            self.recalculate_and_refresh()

    def clear_mask_tif(self):
        """Clears mask pattern and loaded per-field masks."""
        if hasattr(self, 'edit_mask_pattern'):
            self.edit_mask_pattern.blockSignals(True)
            self.edit_mask_pattern.clear()
            self.edit_mask_pattern.blockSignals(False)

        self.applied_mask_pattern = ""
        self.field_masks.clear()
        self.global_mask = None

        self.chk_apply_mask.blockSignals(True)
        self.chk_apply_mask.setChecked(False)
        self.chk_apply_mask.blockSignals(False)

        self.update_mask_info_label()
        self.recalculate_and_refresh()

    def update_mask_info_label(self):
        """Updates the sidebar mask status label for the active pattern and field."""
        if not hasattr(self, 'lbl_mask_info'):
            return
        selected_field = self.field_selector.currentText() if hasattr(self, 'field_selector') else ""
        field_arg = None if selected_field in ("-- All Fields --", "-- Selected Fields --", "") else selected_field
        info = self.get_mask_for_field(field_arg)
        total_fields = len(self.field_dirs_map)

        if info is not None:
            h, w = info['shape']
            kind = "stack" if info['is_stack'] else "2D"
            self.lbl_mask_info.setText(
                f"{info['filename']} ({w}×{h}, {info['num_objects']} obj, {kind}) — "
                f"matched {len(self.field_masks)}/{total_fields} field(s)"
            )
        elif self.field_masks:
            self.lbl_mask_info.setText(
                f"Matched {len(self.field_masks)}/{total_fields} field(s) (none in current field)"
            )
        elif self.applied_mask_pattern:
            self.lbl_mask_info.setText(f"No masks matching '{self.applied_mask_pattern}'")
        else:
            self.lbl_mask_info.setText("No mask pattern set")

    def on_mask_channel_changed(self):
        """Re-evaluates track mask membership and updates spatial overlay when mask channel changes."""
        self.recalculate_and_refresh()

    def get_mask_for_field(self, field_name=None):
        """Returns active mask info dict for the given field (or global fallback)."""
        if field_name and field_name in self.field_masks:
            return self.field_masks[field_name]
        if self.global_mask is not None:
            return self.global_mask
        if field_name is None and len(self.field_masks) == 1:
            return next(iter(self.field_masks.values()))
        return None
    
    def assign_track_to_mask_object(
        self,
        tx,
        ty,
        mask_entry,
        tolerance_px=3.0):
        """
        Assign a trajectory to the closest cell mask.
    
        A trajectory qualifies for a cell when at least 50% of its
        localisations are inside that cell or within tolerance_px
        outside its boundary.
    
        If multiple cells qualify, choose the cell with the lowest
        mean distance from the trajectory's localisations.
    
        Returns
        -------
        in_mask : bool
        mask_object_id : int
            1-based cell ID, or 0 if unassigned.
        """
    
        object_distances = mask_entry['object_distances']
    
        if not object_distances:
            return False, 0
    
        tx = np.asarray(tx, dtype=float)
        ty = np.asarray(ty, dtype=float)
    
        rows = np.rint(ty).astype(int)
        cols = np.rint(tx).astype(int)
    
        height, width = object_distances[0].shape
    
        valid = (
            np.isfinite(tx)
            & np.isfinite(ty)
            & (rows >= 0)
            & (rows < height)
            & (cols >= 0)
            & (cols < width)
        )
    
        if not np.any(valid):
            return False, 0
    
        best_object_id = 0
        best_score = np.inf
    
        for object_id, distance_map in enumerate(
            object_distances, start=1
        ):
    
            distances = np.full(
                len(tx),
                np.inf,
                dtype=float
            )
    
            distances[valid] = distance_map[
                rows[valid],
                cols[valid]
            ]
    
            accepted = distances <= tolerance_px
    
            fraction_accepted = np.mean(accepted)
    
            if fraction_accepted < 0.5:
                continue
    
            # Compare distances for the full trajectory.
            # Localisations outside the image cannot qualify.
            score = float(np.mean(distances[valid]))
    
            if score < best_score:
                best_score = score
                best_object_id = object_id
    
        return best_object_id > 0, best_object_id
    
    def recalculate_and_refresh(self):
        self._invalidate_colocalisation()
        self.clear_fits()

        if self.trajectories_df.empty:
            self.diffusion_summary_df = pd.DataFrame()
            self.lbl_stats.setText("No trajectories loaded.")
            self.chk_remove_neg.setText("Remove Negative D (D ≤ 0): 0")
            self.refresh_all_plots()
            return

        selected_sample = self.sample_selector.currentText()

        if selected_sample == "All Samples Combined" or not selected_sample:
            active_df = self.trajectories_df.copy()
        else:
            active_df = self.trajectories_df[self.trajectories_df['sample'] == selected_sample].copy()

        pixel_size = self.spin_pixel_size.value()
        dt_ms = self.spin_exposure.value()
        dt = (dt_ms / 1000.0) * (2.0 if self.chk_alex.isChecked() else 1.0)
        min_len = self.spin_min_len.value()
        max_len = self.spin_max_len.value()

        estimator_mode = self.combo_estimator.currentText()
        R_blur = float(self.combo_blur_r.currentData())
        fixed_sigma2 = None
        if estimator_mode == "CVE (Fixed Loc. Error)":
            sigma_um = self.spin_loc_prec.value() / 1000.0
            fixed_sigma2 = sigma_um ** 2

        field_geom_map = self._get_field_geometry(active_df['field'].unique())
        self._save_radial_filter_circle(field_geom_map)

        has_precision_cols = {'precision_x', 'precision_y'}.issubset(active_df.columns)

        if hasattr(self, 'edit_mask_pattern'):
            current_pat = self.edit_mask_pattern.text().strip()
            if current_pat != self.applied_mask_pattern:
                self.search_and_load_masks(refresh=False)

        mask_channel = self.combo_mask_channel.currentText()
        field_mask_cache = {}

        for fld in active_df['field'].unique():
        
            m_info = self.get_mask_for_field(fld)
        
            if not m_info or not m_info.get('object_masks'):
                continue
        
            obj_list = m_info['object_masks']
        
            tmat, _ = self.find_transformation_matrix(fld)
        
            object_distances = []
        
            for obj_mask in obj_list:
        
                distance_map = ndimage.distance_transform_edt(
                    ~obj_mask
                )
        
                object_distances.append(distance_map)
        
            field_mask_cache[fld] = {
                'union_mask': np.any(obj_list, axis=0),
                'object_masks': obj_list,
                'object_distances': object_distances,
                'tmat': tmat,
            }

        results = []
        for track_id, track in active_df.groupby('global_track_id'):
            if len(track) < min_len or (max_len > 0 and len(track) > max_len):
                continue

            track_sorted = track.sort_values('frame')
            frames = track_sorted['frame'].values
            x_um = track_sorted['x'].values * pixel_size
            y_um = track_sorted['y'].values * pixel_size

            # Average track spot precision sqrt(precision_x^2 + precision_y^2) in nm
            if has_precision_cols:
                px_vals = pd.to_numeric(track_sorted['precision_x'], errors='coerce').values
                py_vals = pd.to_numeric(track_sorted['precision_y'], errors='coerce').values
                spot_precs = np.sqrt(px_vals**2 + py_vals**2)
                mean_spot_precision = float(np.nanmean(spot_precs)) if np.any(np.isfinite(spot_precs)) else np.nan
            else:
                mean_spot_precision = np.nan

            if estimator_mode == "Precomputed (*_diff_coeff_data.tsv)":
                D = self.precomputed_diff_coeff_map.get(track_id, np.nan)
                if np.isnan(D):
                    continue
                sigma2 = np.nan
                se_D = np.nan
                n_steps = len(frames) - 1

            elif estimator_mode.startswith("1-Step MSD"):
                dx = np.diff(x_um)
                dy = np.diff(y_um)
                msd_1step = np.mean(dx**2 + dy**2)

                if estimator_mode == "1-Step MSD (Fixed loc_precision Offset)":
                    loc_prec_um = self.spin_loc_prec.value() / 1000.0
                    offset = 2.0 * (loc_prec_um ** 2)
                elif estimator_mode == "1-Step MSD (Track Spot Precision Offset)":
                    spot_prec_um = (mean_spot_precision / 1000.0) if np.isfinite(mean_spot_precision) else 0.0
                    offset = 2.0 * (spot_prec_um ** 2)
                else:
                    offset = 0.0

                D = (msd_1step - offset) / (4.0 * dt) if dt > 0 else np.nan
                sigma2 = offset / 2.0 if offset > 0 else np.nan
                se_D = np.nan
                n_steps = len(dx)

            else:
                if estimator_mode == "CVE (Fixed Loc. Error)":
                    pass1_sig2 = fixed_sigma2
                elif estimator_mode == "CVE (Trajectory Spot Precision)" and has_precision_cols:
                    med_x = float(np.nanmedian(px_vals)) if np.any(np.isfinite(px_vals)) else np.nan
                    med_y = float(np.nanmedian(py_vals)) if np.any(np.isfinite(py_vals)) else np.nan
                    med_nm = 0.5 * (med_x + med_y) if (np.isfinite(med_x) and np.isfinite(med_y)) else np.nan
                    pass1_sig2 = (med_nm / 1000.0) ** 2 if np.isfinite(med_nm) else None
                else:
                    pass1_sig2 = None

                cve_res = compute_track_cve(x_um, y_um, frames, dt, R=R_blur, fixed_sigma2=pass1_sig2)
                if cve_res is None:
                    continue
                D = cve_res['D']
                sigma2 = cve_res['sigma2']
                se_D = cve_res['se_D']
                n_steps = cve_res['n_steps']

            channel = track['channel'].iloc[0]
            sample = track['sample'].iloc[0]
            field = track['field'].iloc[0]
            start_frame = int(frames[0])
            end_frame = int(frames[-1])

            intensity_col = 'integrated_intensity' if 'integrated_intensity' in track.columns else (
                'intensity' if 'intensity' in track.columns else (
                    'spot_intensity' if 'spot_intensity' in track.columns else None
                )
            )
            mean_intensity = track[intensity_col].mean() if intensity_col and intensity_col in track.columns else np.nan

            snr_col = 'snr' if 'snr' in track.columns else (
                'SNR' if 'SNR' in track.columns else (
                    'signal_to_noise' if 'signal_to_noise' in track.columns else None
                )
            )
            mean_snr = track[snr_col].mean() if snr_col and snr_col in track.columns else np.nan

            diff_loc_prec = self.diff_loc_precision_map.get(track_id, np.nan)

            geom = field_geom_map.get(field, {'center_x': 0.0, 'center_y': 0.0, 'ref_radius_px': 1.0})
            cx, cy = geom['center_x'], geom['center_y']
            ref_r = geom['ref_radius_px']
            radial_dists_px = np.sqrt((track_sorted['x'].values - cx)**2 + (track_sorted['y'].values - cy)**2)
            radial_dists_pct = (radial_dists_px / ref_r) * 100.0 if ref_r > 0 else np.full_like(radial_dists_px, np.nan)
            mean_radial_dist_pct = float(np.nanmean(radial_dists_pct)) if len(radial_dists_pct) > 0 else np.nan

            # =========================================================
            # CELL MASK ASSIGNMENT WITH 3-PIXEL TOLERANCE
            # =========================================================
            
            in_mask = True
            mask_object_id = 0
            
            if field in field_mask_cache:
            
                m_entry = field_mask_cache[field]
            
                tmat = m_entry['tmat']
            
                tx = track_sorted['x'].values.astype(float)
                ty = track_sorted['y'].values.astype(float)
            
                # ---------------------------------------------------------
                # Preserve existing channel-coordinate transformation
                # ---------------------------------------------------------
            
                if channel != mask_channel and tmat is not None:
            
                    if (
                        mask_channel == "Left Channel (L)"
                        and channel == "Right Channel (R)"
                    ):
            
                        tx, ty = self.transform_track_coordinates(
                            tx, ty, tmat
                        )
            
                    elif (
                        mask_channel == "Right Channel (R)"
                        and channel == "Left Channel (L)"
                    ):
            
                        tmat_3x3 = (
                            np.vstack([tmat, [0, 0, 1]])
                            if tmat.shape == (2, 3)
                            else tmat
                        )
            
                        if tmat_3x3.shape == (3, 3):
            
                            pts = np.vstack([
                                tx,
                                ty,
                                np.ones_like(tx)
                            ])
            
                            res = tmat_3x3 @ pts
            
                            tx = res[0] / res[2]
                            ty = res[1] / res[2]
            
                # ---------------------------------------------------------
                # Assign track to nearest eligible cell
                # ---------------------------------------------------------
            
                in_mask, mask_object_id = (
                    self.assign_track_to_mask_object(
                        tx,
                        ty,
                        m_entry,
                        tolerance_px=3.0
                    )
                )

            results.append({
                'global_track_id': track_id,
                'sample': sample,
                'field': field,
                'channel': channel,
                'start_frame': start_frame,
                'end_frame': end_frame,
                'x_um': x_um,
                'y_um': y_um,
                'frames': frames,
                'D': D,
                'sigma2': sigma2,
                'se_D': se_D,
                'n_steps': n_steps,
                'track_length': len(track),
                'mean_intensity': mean_intensity,
                'mean_snr': mean_snr,
                'diff_loc_precision': diff_loc_prec,
                'mean_spot_precision': mean_spot_precision,
                'mean_radial_dist_pct': mean_radial_dist_pct,
                'in_mask': in_mask,
                'mask_object_id': mask_object_id
            })

        # =========================================================
        # IDENTIFY CELLS CROSSING THE RADIAL FILTER BOUNDARY
        # =========================================================
        
        excluded_cells = set()
        
        radial_pct = self.spin_max_radial_dist.value()
        
        if (
            self.chk_remove_radial_cells.isChecked()
            and self.chk_apply_mask.isChecked()
            and radial_pct > 0
        ):
        
            for fld, m_entry in field_mask_cache.items():
        
                geom = field_geom_map.get(fld)
        
                if geom is None:
                    continue
        
                cx = float(geom['center_x'])
                cy = float(geom['center_y'])
        
                radius = (
                    radial_pct / 100.0
                ) * float(geom['ref_radius_px'])
        
                if radius <= 0:
                    continue
        
                for object_id, obj_mask in enumerate(
                    m_entry['object_masks'], start=1
                ):
        
                    rows, cols = np.nonzero(obj_mask)
        
                    if len(rows) == 0:
                        continue
        
                    # Convert mask coordinates to the field reference
                    # coordinate system when the mask is in R space.
                    xx = cols.astype(float)
                    yy = rows.astype(float)
        
                    if (
                        mask_channel == "Right Channel (R)"
                        and m_entry['tmat'] is not None
                    ):
                        xx, yy = self.transform_track_coordinates(
                            xx,
                            yy,
                            m_entry['tmat']
                        )
        
                    distances = np.sqrt(
                        (xx - cx)**2 + (yy - cy)**2
                    )
        
                    # Cell crosses the radial circle boundary if some
                    # mask pixels are inside and others are outside.
                    crosses_boundary = (
                        np.min(distances) <= radius
                        and np.max(distances) >= radius
                    )
        
                    if crosses_boundary:
                        excluded_cells.add((fld, object_id))
        
        # Record whether each trajectory belongs to an excluded cell.
        for result in results:
        
            cell_key = (
                result['field'],
                result['mask_object_id']
            )
        
            result['radial_cell_excluded'] = (
                result['mask_object_id'] > 0
                and cell_key in excluded_cells
            )

        # Pass 2 for 2-Pass Pooled CVE using step-weighted sigma^2 from fitting.py
        if estimator_mode == "CVE (2-Pass Pooled Loc. Error)" and results:
            pooled_sig2 = compute_pooled_sigma2(
                [r['sigma2'] for r in results],
                [r['n_steps'] for r in results],
            )
            if pooled_sig2 is not None:
                for r in results:
                    res2 = compute_track_cve(
                        r['x_um'], r['y_um'], r['frames'], dt,
                        R=R_blur, fixed_sigma2=pooled_sig2
                    )
                    if res2 is not None:
                        r['D'] = res2['D']
                        r['sigma2'] = pooled_sig2
                        r['se_D'] = res2['se_D']

        for r in results:
            r.pop('x_um', None)
            r.pop('y_um', None)
            r.pop('frames', None)
            r['log_D'] = np.log10(r['D']) if (r['D'] > 0 and not np.isnan(r['D'])) else np.nan

        self.diffusion_summary_df = pd.DataFrame(results)

        num_negative = int((self.diffusion_summary_df['D'] <= 0).sum()) if not self.diffusion_summary_df.empty else 0
        self.chk_remove_neg.setText(f"Remove Negative D (D ≤ 0): {num_negative}")
        self.refresh_all_plots()

    def _invalidate_colocalisation(self, *args):
        self._coloc_ready = False
        self.linked_trajectories_df = pd.DataFrame()
        self.unlinked_trajectories_df = pd.DataFrame()
        self.colocalisation_pairs_df = pd.DataFrame()
        if hasattr(self, 'lbl_coloc_status'):
            self.lbl_coloc_status.setText("Settings or filters changed. Run Colocalise Tracks again.")
        if hasattr(self, 'combo_coloc_population'):
            self.combo_coloc_population.blockSignals(True)
            self.combo_coloc_population.setCurrentIndex(0)
            self.combo_coloc_population.blockSignals(False)

    def _on_coloc_selection_changed(self, index=0):
        if not self._coloc_ready and index != 0:
            self.combo_coloc_population.blockSignals(True)
            self.combo_coloc_population.setCurrentIndex(0)
            self.combo_coloc_population.blockSignals(False)
            self.lbl_coloc_status.setText("Run Colocalise Tracks before selecting subsets.")
        self.clear_fits()
        self.refresh_all_plots()

    def colocalise_tracks(self):
        """Classify eligible L/R tracks using PySTACHIO linker distance and Gaussian overlap rules.

        Coordinates are compared in L space; a pair qualifies when enough distinct
        matching frames satisfy both thresholds. Pair membership is many-to-many.
        """
        from collections import defaultdict
        if self.trajectories_df.empty or self.diffusion_summary_df.empty:
            QMessageBox.warning(self, "No Data", "Load trajectories before colocalisation.")
            return
        eligible = self.get_filtered_summary_df(apply_channel_filter=False, apply_coloc_filter=False)
        if eligible.empty:
            QMessageBox.warning(self, "No Data", "No tracks survive the current filters.")
            return
        source = self.trajectories_df[
            self.trajectories_df['global_track_id'].isin(eligible['global_track_id'])
        ].copy()
        if not {'sample', 'field', 'channel', 'frame', 'x', 'y', 'global_track_id'}.issubset(source.columns):
            QMessageBox.warning(self, "Missing Data", "Required trajectory coordinate columns are missing.")
            return
        linked = set()
        pairs = []
        distance_limit = self.spin_coloc_distance.value()
        overlap_limit = self.spin_coloc_overlap.value()
        minimum_frames = self.spin_coloc_frames.value()
        offset = self.spin_coloc_offset.value()
        # The postprocessing linker uses spot Gaussian widths. Here the measured
        # per-spot precision (nm) supplies Gaussian sigma; fallback is the GUI sigma.
        sigma_default = max(self._get_effective_loc_precision_um() / self.spin_pixel_size.value(), 1e-6)
        for (sample, field), group in source.groupby(['sample', 'field'], sort=False):
            left = group[group['channel'] == 'Left Channel (L)'].copy()
            right = group[group['channel'] == 'Right Channel (R)'].copy()
            if left.empty or right.empty:
                continue
            tmat, path = self.find_transformation_matrix(field)
            if tmat is None:
                QMessageBox.warning(self, "Registration Missing",
                                    f"No transformation_matrix.npy for field {field}. "
                                    "Colocalisation has not been applied. Register channels first.")
                return
            right['x'], right['y'] = self.transform_track_coordinates(
                right['x'].to_numpy(), right['y'].to_numpy(), tmat)
            left['match_frame'] = pd.to_numeric(left['frame'], errors='coerce')
            right['match_frame'] = pd.to_numeric(right['frame'], errors='coerce') - offset
            def sigma(df):
                if {'precision_x', 'precision_y'}.issubset(df.columns):
                    sx = pd.to_numeric(df['precision_x'], errors='coerce').to_numpy(dtype=float)
                    sy = pd.to_numeric(df['precision_y'], errors='coerce').to_numpy(dtype=float)
                    val = (sx + sy) / (2000.0 * self.spin_pixel_size.value())
                    return np.where(np.isfinite(val) & (val > 0), val, sigma_default)
                return np.full(len(df), sigma_default)
            counts = defaultdict(set)
            for frame, lframe in left.groupby('match_frame'):
                rframe = right[right['match_frame'] == frame]
                if rframe.empty:
                    continue
                lxy = lframe[['x', 'y']].to_numpy(dtype=float)
                rxy = rframe[['x', 'y']].to_numpy(dtype=float)
                ls = sigma(lframe)
                rs = sigma(rframe)
                for i, (lx, ly) in enumerate(lxy):
                    if not np.isfinite([lx, ly]).all():
                        continue
                    d2 = (rxy[:, 0] - lx) ** 2 + (rxy[:, 1] - ly) ** 2
                    overlap = np.exp(-d2 / (2.0 * (ls[i] ** 2 + rs ** 2)))
                    matches = np.flatnonzero((d2 <= distance_limit ** 2) &
                                             (overlap >= overlap_limit) & np.isfinite(d2))
                    for j in matches:
                        lid = lframe.iloc[i]['global_track_id']
                        rid = rframe.iloc[j]['global_track_id']
                        counts[(lid, rid)].add(frame)
            for (lid, rid), frames in counts.items():
                if len(frames) >= minimum_frames:
                    linked.update((lid, rid))
                    pairs.append({'sample': sample, 'field': field,
                                  'left_track_id': lid, 'right_track_id': rid,
                                  'n_frames': len(frames)})
        self.colocalisation_pairs_df = pd.DataFrame(pairs, columns=[
            'sample', 'field', 'left_track_id', 'right_track_id', 'n_frames'])
        self.linked_trajectories_df = source[source['global_track_id'].isin(linked)].copy()
        self.unlinked_trajectories_df = source[~source['global_track_id'].isin(linked)].copy()
        self._coloc_ready = True
        self.lbl_coloc_status.setText(
            f"{len(pairs)} L/R pairs; {self.linked_trajectories_df['global_track_id'].nunique() if not self.linked_trajectories_df.empty else 0} "
            f"linked tracks; {self.unlinked_trajectories_df['global_track_id'].nunique() if not self.unlinked_trajectories_df.empty else 0} unlinked tracks.")
        self.clear_fits()
        self.refresh_all_plots()

    def get_filtered_summary_df(self, apply_field_filter=True, apply_channel_filter=True, apply_coloc_filter=True):
        """Filters trajectory summary DataFrame based on Channel, Min SNR, Start/End Frame, Loc Precision, Spot Precision, Radial Distance, Negative D, Intensity (per channel), and optionally Field filters."""
        if self.diffusion_summary_df.empty:
            return pd.DataFrame()

        df = self.diffusion_summary_df.copy()

        if apply_channel_filter and self.channel_selector.isVisible():
            selected_chan = self.channel_selector.currentText()
            if selected_chan == "Left Channel (L)":
                df = df[df['channel'] == "Left Channel (L)"]
            elif selected_chan == "Right Channel (R)":
                df = df[df['channel'] == "Right Channel (R)"]

        # SNR Filter (Min / Max, 0.0 = Off)
        if 'mean_snr' in df.columns:
            min_snr = self.spin_min_snr.value()
            max_snr = self.spin_max_snr.value()
            if min_snr > 0:
                df = df[df['mean_snr'].notna() & (df['mean_snr'] >= min_snr)]
            if max_snr > 0:
                df = df[df['mean_snr'].notna() & (df['mean_snr'] <= max_snr)]

        # Whole-trajectory Start/End Frame Filter
        if 'start_frame' in df.columns and 'end_frame' in df.columns:
            min_start = self.spin_start_frame.value()
            max_end = self.spin_end_frame.value()
            df = df[(df['start_frame'] >= min_start) & (df['end_frame'] <= max_end)]

        # Diffusion Coefficient Localisation Precision Filter (Min / Max, 0.0 = Off)
        if 'diff_loc_precision' in df.columns:
            min_diff_lp = self.spin_min_diff_loc_prec.value()
            max_diff_lp = self.spin_max_diff_loc_prec.value()
            if min_diff_lp > 0:
                df = df[df['diff_loc_precision'].notna() & (df['diff_loc_precision'] >= min_diff_lp)]
            if max_diff_lp > 0:
                df = df[df['diff_loc_precision'].notna() & (df['diff_loc_precision'] <= max_diff_lp)]

        # Spot Precision Filter sqrt(x_prec^2 + y_prec^2) (Min / Max, 0.0 = Off)
        if 'mean_spot_precision' in df.columns:
            min_spot_prec = self.spin_min_spot_prec.value()
            max_spot_prec = self.spin_max_spot_prec.value()
            if min_spot_prec > 0:
                df = df[df['mean_spot_precision'].notna() & (df['mean_spot_precision'] >= min_spot_prec)]
            if max_spot_prec > 0:
                df = df[df['mean_spot_precision'].notna() & (df['mean_spot_precision'] <= max_spot_prec)]

        # Radial Distance from Field Center Filter in % (0.0 = Off)
        if 'mean_radial_dist_pct' in df.columns:
            max_radial_pct = self.spin_max_radial_dist.value()
            if max_radial_pct > 0:
                df = df[df['mean_radial_dist_pct'].notna() & (df['mean_radial_dist_pct'] <= max_radial_pct)]

        # ---------------------------------------------------------
        # TIFF MASK FILTER
        # ---------------------------------------------------------
        
        if self.chk_apply_mask.isChecked() and 'in_mask' in df.columns:
        
            has_any_mask = (
                bool(self.field_masks)
                or self.global_mask is not None
            )
        
            if has_any_mask:
        
                # Keep tracks assigned to a cell within 3 pixels.
                df = df[df['in_mask']]
        
                # Optional whole-cell radial exclusion.
                if (
                    self.chk_remove_radial_cells.isChecked()
                    and self.spin_max_radial_dist.value() > 0
                    and 'radial_cell_excluded' in df.columns
                ):
        
                    df = df[
                        ~df['radial_cell_excluded']
                    ]

        if self.chk_remove_neg.isChecked():
            df = df[df['D'] > 0]

        # ---------------------------------------------------------
        # Channel-specific iSingle intensity filtering
        # ---------------------------------------------------------
        # L and R filters are independent.
        #
        # If a channel's checkbox is unchecked, trajectories from that
        # channel pass through unchanged.
        #
        # Single-channel datasets use the L checkbox/value.
        
        apply_isingle_L = self.chk_filter_intensity_L.isChecked()
        apply_isingle_R = self.chk_filter_intensity_R.isChecked() 
        
        
        if apply_isingle_L or apply_isingle_R:
        
            # Start by allowing everything through.
            keep_mask = pd.Series(
                True,
                index=df.index,
                dtype=bool
            )
        
            # -----------------------------------------------------
            # LEFT / SINGLE CHANNEL FILTER
            # -----------------------------------------------------
            if apply_isingle_L:
                isingle_L = self.spin_isingle_L.value()
        
                low_bound_L = 0.5 * isingle_L
                high_bound_L = 1.5 * isingle_L
        
                # Anything that is not explicitly Right Channel is
                # treated as L / single-channel data.
                is_L_or_single = (
                    df['channel'] != "Right Channel (R)"
                )
        
                passes_L = (
                    df['mean_intensity'].notna()
                    & (df['mean_intensity'] >= low_bound_L)
                    & (df['mean_intensity'] <= high_bound_L)
                )
        
                # Only replace the keep state for L/single tracks.
                keep_mask.loc[is_L_or_single] = passes_L.loc[
                    is_L_or_single
                ]
        
            # -----------------------------------------------------
            # RIGHT CHANNEL FILTER
            # -----------------------------------------------------
            if apply_isingle_R:
                isingle_R = self.spin_isingle_R.value()
        
                low_bound_R = 0.5 * isingle_R
                high_bound_R = 1.5 * isingle_R
        
                is_R = (
                    df['channel'] == "Right Channel (R)"
                )
        
                passes_R = (
                    df['mean_intensity'].notna()
                    & (df['mean_intensity'] >= low_bound_R)
                    & (df['mean_intensity'] <= high_bound_R)
                )
        
                # Only replace the keep state for R tracks.
                keep_mask.loc[is_R] = passes_R.loc[is_R]
        
            df = df[keep_mask]

        if apply_field_filter:
            df = self.filter_df_by_field(df)

        if apply_coloc_filter and self._coloc_ready:
            population = self.combo_coloc_population.currentIndex()
            if population == 1:
                ids = self.linked_trajectories_df.get('global_track_id', pd.Series(dtype=str))
                df = df[df['global_track_id'].isin(ids)]
            elif population == 2:
                ids = self.unlinked_trajectories_df.get('global_track_id', pd.Series(dtype=str))
                df = df[df['global_track_id'].isin(ids)]
        return df
    # ================= PLOTTING LOGIC =================

    def _render_tab_widget(self, tab_widget, summary_df=None):
        """Renders only the specified tab widget and clears its dirty flag."""
        if tab_widget is self.spatial_tab:
            self.plot_spatial_map(self.get_filtered_summary_df(apply_field_filter=False))
        else:
            if summary_df is None:
                summary_df = self.get_filtered_summary_df()

            if tab_widget is self.tab_diff:
                self.plot_selected_diffusion_distribution(summary_df)
            elif tab_widget is self.tab_jump:
                self.plot_jump_distance_histogram(summary_df)
            elif tab_widget is self.single_field_tab:
                self.update_single_field_plot()
            elif tab_widget is self.cell_analyser_tab:
                self.cell_analyser_tab.plot(summary_df)
            elif tab_widget is self.foci_tracker_tab:
                self.foci_tracker_tab.plot(summary_df)
            elif tab_widget is self.tab_stoich:
                self.plot_intensity_distribution(summary_df)
            elif tab_widget is self.tab_msd:
                self.plot_msd_vs_timelag(summary_df)

        self._tab_dirty[tab_widget] = False

    def refresh_all_plots(self):
        summary_df = self.get_filtered_summary_df()

        if not self.diffusion_summary_df.empty:
            total_raw = self.trajectories_df['global_track_id'].nunique() if not self.trajectories_df.empty else 0
            valid_tracks = len(self.diffusion_summary_df)
            displayed_tracks = len(summary_df)
            neg_count = (self.diffusion_summary_df['D'] <= 0).sum()

            selected_field_txt = self.field_selector.currentText() or "-- All Fields --"
            if selected_field_txt == "-- Selected Fields --":
                field_label = f"Selected ({len(self.get_selected_fields())}/{len(self.field_checkboxes)})"
            else:
                field_label = selected_field_txt

            chan_label = self.channel_selector.currentText() if self.channel_selector.isVisible() else "Single Channel"

            isingle_status = []

            if self.chk_filter_intensity_L.isChecked():
                if self.channel_selector.isVisible():
                    isingle_status.append(
                        f"L: {self.spin_isingle_L.value():.1f}"
                    )
                else:
                    isingle_status.append(
                        f"{self.spin_isingle_L.value():.1f}"
                    )
            
            if (
                self.chk_filter_intensity_R.isChecked()):
                isingle_status.append(
                    f"R: {self.spin_isingle_R.value():.1f}"
                )
            
            if isingle_status:
                intensity_filter_label = (
                    "Active [" + ", ".join(isingle_status) + "]"
                )
            else:
                intensity_filter_label = "Off"
                
            def _fmt_range(min_v, max_v, fmt, unit=""):
                has_min, has_max = min_v > 0, max_v > 0
                suffix = f" {unit}" if unit else ""
                if has_min and has_max:
                    return f"{min_v:{fmt}}–{max_v:{fmt}}{suffix}"
                if has_min:
                    return f"≥ {min_v:{fmt}}{suffix}"
                if has_max:
                    return f"≤ {max_v:{fmt}}{suffix}"
                return "Off"

            max_len_val = self.spin_max_len.value()
            len_filter_label = (
                f"{self.spin_min_len.value()}–{max_len_val}"
                if max_len_val > 0
                else f"≥ {self.spin_min_len.value()}"
            )
            snr_filter_label = _fmt_range(self.spin_min_snr.value(), self.spin_max_snr.value(), ".1f")
            track_bounds_label = f"{self.spin_start_frame.value()}–{self.spin_end_frame.value()}"
            diff_lp_label = _fmt_range(self.spin_min_diff_loc_prec.value(), self.spin_max_diff_loc_prec.value(), ".4f", "μm²/s")
            spot_prec_label = _fmt_range(self.spin_min_spot_prec.value(), self.spin_max_spot_prec.value(), ".2f", "nm")
            radial_label = _fmt_range(0, self.spin_max_radial_dist.value(), ".1f", "%")

            has_any_mask = bool(self.field_masks) or (self.global_mask is not None)
            if self.chk_apply_mask.isChecked() and has_any_mask:
                mask_label = f"Active ({self.combo_mask_channel.currentText()})"
            else:
                mask_label = "Off"

            extra_stats = ""
            if not summary_df.empty and 'n_steps' in summary_df.columns:
                w = summary_df['n_steps'].values
                d_vals = summary_df['D'].values
                valid_w = np.isfinite(w) & np.isfinite(d_vals) & (w > 0)
                if np.any(valid_w):
                    weighted_d = np.sum(w[valid_w] * d_vals[valid_w]) / np.sum(w[valid_w])
                    extra_stats += f"<b>Step-Weighted Mean D:</b> {weighted_d:.4f} μm²/s<br>"

                if 'sigma2' in summary_df.columns and np.any(np.isfinite(summary_df['sigma2'].values)):
                    pooled_s2 = compute_pooled_sigma2(summary_df['sigma2'].values, w)
                    if pooled_s2 is not None:
                        est_sigma_nm = np.sqrt(pooled_s2) * 1000.0
                        extra_stats += f"<b>Est. Loc. Precision (σ):</b> {est_sigma_nm:.1f} nm<br>"

            self.lbl_stats.setText(
                f"<b>Scope:</b> {self.sample_selector.currentText()}<br>"
                f"<b>Channel Filter:</b> {chan_label}<br>"
                f"<b>Field:</b> {field_label}<br>"
                f"<b>D Estimator:</b> {self.combo_estimator.currentText()}<br>"
                f"<b>Total Raw Tracks:</b> {total_raw}<br>"
                f"<b>Track Length Filter:</b> {len_filter_label}<br>"
                f"<b>Track Start/End Bounds:</b> {track_bounds_label}<br>"
                f"<b>Valid Length Tracks:</b> {valid_tracks}<br>"
                f"<b>SNR Filter:</b> {snr_filter_label}<br>"
                f"<b>D Loc Precision Filter:</b> {diff_lp_label}<br>"
                f"<b>Spot Precision Filter:</b> {spot_prec_label}<br>"
                f"<b>Radial Center Filter:</b> {radial_label}<br>"
                f"<b>Mask Filter:</b> {mask_label}<br>"
                f"<b>Negative/Zero D Tracks:</b> {neg_count}<br>"
                f"<b>Intensity Filter:</b> {intensity_filter_label}<br>"
                f"<b>Displayed Tracks:</b> {displayed_tracks}<br>"
                f"{extra_stats}"
            )

        # Mark all tabs dirty, then immediately render only the currently visible tab
        for i in range(self.tabs.count()):
            self._tab_dirty[self.tabs.widget(i)] = True

        active_tab = self.tabs.currentWidget()
        if active_tab is not None:
            self._render_tab_widget(active_tab, summary_df=summary_df)
            
    def on_diffusion_plot_changed(self, index=None):
        """
        Redraw the Diffusion tab when the plot selector changes.
    
        Uses the current filtered trajectory summary so that
        all plots respond to active track filtering.
        """
    
        summary_df = self.get_filtered_summary_df()
    
        self.plot_selected_diffusion_distribution(summary_df)


    def plot_selected_diffusion_distribution(self, summary_df):
        """
        Render the selected full-size diffusion plot.
        """
    
        plot_mode = self.combo_diff_plot.currentData()
    
        if plot_mode == "violin":
    
            self.plot_diffusion_summary_distributions(
                summary_df,
                plot_type="violin"
            )
    
        elif plot_mode == "boxplot":
    
            self.plot_diffusion_summary_distributions(
                summary_df,
                plot_type="boxplot"
            )
    
        else:
    
            self.plot_diffusion_histogram(summary_df)

    @staticmethod
    def _kde_with_bin_width(data, bin_width):
        data = np.asarray(data, dtype=float)
        if len(data) < 2:
            return None
        std = np.std(data, ddof=1)
        if not np.isfinite(std) or std <= 0:
            return None
        try:
            return gaussian_kde(data, bw_method='scott')
        except (ValueError, np.linalg.LinAlgError):
            return None

    def plot_diffusion_histogram(self, summary_df):
        ax = self.diff_canvas.axes
        ax.clear()

        if summary_df.empty:
            ax.grid(False)
            self.diff_canvas.draw()
            return

        selected_chan = self.channel_selector.currentText() if self.channel_selector.isVisible() else "Single Channel"
        use_log = self.chk_log_scale.isChecked()

        val_col = 'log_D' if use_log else 'D'
        x_label = r"$\log_{10}(D \ [\mu\mathrm{m}^2/\mathrm{s}])$" if use_log else r"$D \ [\mu\mathrm{m}^2/\mathrm{s}]$"

        valid_vals = summary_df[val_col].dropna()
        if valid_vals.empty:
            ax.grid(False)
            self.diff_canvas.draw()
            return

        if use_log:
            bins = self.spin_bins.value()
        else:
            bin_width = self.spin_bin_size.value()
            if bin_width > 0:
                d_min = valid_vals.min()
                d_max = valid_vals.max()
                bins = np.arange(d_min, d_max + bin_width, bin_width)
                if len(bins) < 2:
                    bins = self.spin_bins.value()
            else:
                bins = self.spin_bins.value()

        if isinstance(bins, np.ndarray):
            kde_bin_width = float(np.mean(np.diff(bins)))
        else:
            kde_bin_width = float(np.ptp(valid_vals) / bins) if np.ptp(valid_vals) > 0 else 0.0
        is_overlay = self.channel_selector.isVisible() and selected_chan == "Both Channels (Overlay)" and summary_df['channel'].nunique() > 1

        if is_overlay:
            df_L = summary_df[summary_df['channel'] == "Left Channel (L)"]
            df_R = summary_df[summary_df['channel'] == "Right Channel (R)"]

            if not df_L.empty:
                ax.hist(
                    df_L[val_col].dropna().values, bins=bins, color='#008080', alpha=0.45,
                    label=f"Left Channel (L) (n={len(df_L)})", edgecolor='black', linewidth=0.5
                )
                if self.chk_kde.isChecked() and len(df_L) > 1:
                    data_L = df_L[val_col].dropna().values
                    x_grid_L = np.linspace(data_L.min(), data_L.max(), 300)

                    b_w_L = kde_bin_width

                    kde_L = self._kde_with_bin_width(data_L, b_w_L)

                    if kde_L is not None:
                        ax.plot(x_grid_L, kde_L(x_grid_L) * len(data_L) * b_w_L, color='#004D4D', linewidth=2, label="Left KDE")

            if not df_R.empty:
                ax.hist(
                    df_R[val_col].dropna().values, bins=bins, color='#D81B60', alpha=0.45,
                    label=f"Right Channel (R) (n={len(df_R)})", edgecolor='black', linewidth=0.5
                )
                if self.chk_kde.isChecked() and len(df_R) > 1:
                    data_R = df_R[val_col].dropna().values
                    x_grid_R = np.linspace(data_R.min(), data_R.max(), 300)

                    b_w_R = kde_bin_width

                    kde_R = self._kde_with_bin_width(data_R, b_w_R)

                    if kde_R is not None:
                        ax.plot(x_grid_R, kde_R(x_grid_R) * len(data_R) * b_w_R, color='#880e4f', linewidth=2, label="Right KDE")
        else:
            ax.hist(
                summary_df[val_col].dropna().values, bins=bins, color='#008080', alpha=0.45,
                label=f"Data [{selected_chan}] (n={len(summary_df)})", edgecolor='black', linewidth=0.5
            )

            if self.chk_kde.isChecked() and len(summary_df) > 1:
                data = summary_df[val_col].dropna().values
                x_grid = np.linspace(data.min(), data.max(), 300)

                b_width = kde_bin_width

                kde = self._kde_with_bin_width(data, b_width)

                if kde is not None:
                    ax.plot(x_grid, kde(x_grid) * len(data) * b_width, color='#004D4D', linewidth=2, label="KDE Distribution")

        if self.diff_fit_results and not use_log:
            d_clean = summary_df['D'].dropna().values
            d_clean = d_clean[d_clean > 0]

            if len(d_clean) > 0:
                x_grid = np.linspace(d_clean.min(), d_clean.max(), 350)
                bin_scale = np.diff(bins)[0] * len(d_clean) if isinstance(bins, np.ndarray) and len(bins) > 1 else len(d_clean)
                best_k = self.best_diff_model['components'] if self.best_diff_model else None

                show_non_best = self.chk_show_non_best.isChecked()
                show_subcomps = self.chk_show_subcomponents.isChecked()

                styles = ['--', '-.', ':', '-']
                colors = ['#1f77b4', '#d62728', '#9467bd', '#2ca02c']
                comp_colors = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2']

                for idx, fit in enumerate(self.diff_fit_results):
                    k = fit['components']
                    bic = fit['bic']
                    is_best = (k == best_k)

                    if not is_best and not show_non_best:
                        continue

                    color = '#D81B60' if is_best else colors[idx % len(colors)]
                    lw = 2.5 if is_best else 1.2
                    ls = '-' if is_best else styles[idx % len(styles)]
                    label = f"{k}-Comp Fit (BIC: {bic:.1f})" + (" ★ BEST" if is_best else "")

                    y_fit = fit['pdf_func'](x_grid) * bin_scale
                    ax.plot(x_grid, y_fit, color=color, linestyle=ls, linewidth=lw, label=label)

                    if is_best and show_subcomps and k > 1:
                        params = fit.get('params', [])
                        sub_pdfs = fit.get('component_pdfs', fit.get('comp_pdfs', []))

                        for c_idx, p in enumerate(params):
                            w = p.get('weight', 1.0)
                            mean_d = p.get('mean_D', p.get('D', 0.0))
                            d_err = p.get('D_boot_err', np.nan)
                            if not np.isfinite(d_err):
                                d_err = p.get('D_fit_err', 0.0)
                            c_color = comp_colors[c_idx % len(comp_colors)]
                            d_tag = f"{mean_d:.3f} (fixed)" if p.get('is_static', False) else f"{mean_d:.3f}±{d_err:.3f}"
                            c_label = f"  └ State {c_idx+1}: D={d_tag}, {w*100:.1f}%"
                            
                            y_sub = None
                            if c_idx < len(sub_pdfs) and callable(sub_pdfs[c_idx]):
                                try:
                                    y_sub = sub_pdfs[c_idx](x_grid) * bin_scale
                                except Exception:
                                    y_sub = None

                            if y_sub is None and 'pdf_func' in p and callable(p['pdf_func']):
                                try:
                                    y_sub = p['pdf_func'](x_grid) * bin_scale
                                except Exception:
                                    y_sub = None

                            if y_sub is None:
                                n = p.get('shape', p.get('n', 4))
                                if mean_d > 0 and n > 0:
                                    scale = mean_d / n
                                    y_sub = w * gamma.pdf(x_grid, a=n, scale=scale) * bin_scale

                            if y_sub is not None:
                                ax.plot(x_grid, y_sub, color=c_color, linestyle=':', linewidth=1.8, label=c_label)

        field_suffix = self.get_field_title_suffix()

        ax.set_title(
            f"Diffusion Coefficient Distribution — "
            f"{self.sample_selector.currentText()} "
            f"[{selected_chan}]{field_suffix}",
            fontsize=11
        )
        
        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel("Trajectory Count", fontsize=11)
    
        x_min = self.spin_diff_xmin.value()
        x_max = self.spin_diff_xmax.value()
        
        if use_log:
            # GUI values are specified in physical D units (μm²/s),
            # but the plotted X values are log10(D).
        
            if x_min > 0 and x_max > 0 and x_max > x_min:
                ax.set_xlim(
                    left=np.log10(x_min),
                    right=np.log10(x_max)
                )
            elif x_min > 0:
                ax.set_xlim(
                    left=np.log10(x_min)
                )
            elif x_max > 0:
                ax.set_xlim(
                    right=np.log10(x_max)
                )
        
        else:
            # Normal linear D axis.
            if x_min > 0 and x_max > 0 and x_max > x_min:
                ax.set_xlim(
                    left=x_min,
                    right=x_max
                )
            elif x_min > 0:
                ax.set_xlim(
                    left=x_min
                )
            elif x_max > 0:
                ax.set_xlim(
                    right=x_max
                )
        
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(False)
        self.diff_canvas.draw()

    def plot_diffusion_summary_distributions(
        self,
        summary_df,
        plot_type="violin"):
        """
        Full-size diffusion coefficient jitter violin or boxplot.
    
        Uses the same filtered trajectory summary as the histogram.
    
        Supports:
            - L-only data
            - R-only data
            - L/R overlay
            - Track filtering
            - iSingle filtering
            - Field filtering
    
        Each point represents one surviving trajectory.
        """
    
        ax = self.diff_canvas.axes
        ax.clear()
    
        # ---------------------------------------------------------
        # Handle empty data
        # ---------------------------------------------------------
        if summary_df.empty or 'D' not in summary_df.columns:
    
            ax.text(
                0.5, 0.5,
                "No trajectories after filtering",
                ha='center',
                va='center',
                transform=ax.transAxes,
                fontsize=11
            )
    
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
    
            self.diff_canvas.draw_idle()
            return
    
        # ---------------------------------------------------------
        # Prepare diffusion coefficient data
        # ---------------------------------------------------------
        plot_df = summary_df.copy()
    
        plot_df['D'] = pd.to_numeric(
            plot_df['D'],
            errors='coerce'
        )
    
        plot_df = plot_df[
            np.isfinite(plot_df['D'])
        ].copy()
    
        # ---------------------------------------------------------
        # Channel colours
        # ---------------------------------------------------------
        channel_colours = {
            "Left Channel (L)": "#008080",
            "Right Channel (R)": "#D81B60",
            "Single Channel": "#4A90E2"
        }
    
        channel_order = [
            "Left Channel (L)",
            "Right Channel (R)"
        ]
    
        data_groups = []
        labels = []
        colours = []
    
        # ---------------------------------------------------------
        # Separate L and R distributions
        # ---------------------------------------------------------
        for channel in channel_order:
    
            chan_df = plot_df[
                plot_df['channel'] == channel
            ]
    
            values = chan_df['D'].to_numpy(dtype=float)
    
            if len(values) == 0:
                continue
    
            data_groups.append(values)
    
            if channel == "Left Channel (L)":
                labels.append("L")
            else:
                labels.append("R")
    
            colours.append(channel_colours[channel])
    
        # Generic single-channel fallback
        other_df = plot_df[
            ~plot_df['channel'].isin(channel_order)
        ]
    
        if not other_df.empty:
    
            values = other_df['D'].to_numpy(dtype=float)
    
            if len(values) > 0:
    
                data_groups.append(values)
                labels.append("Single")
                colours.append(
                    channel_colours["Single Channel"]
                )
    
        if not data_groups:
    
            ax.text(
                0.5, 0.5,
                "No valid diffusion coefficients",
                ha='center',
                va='center',
                transform=ax.transAxes
            )
    
            ax.grid(False)
            self.diff_canvas.draw_idle()
            return
    
        positions = np.arange(
            1,
            len(data_groups) + 1
        )
    
        # Reproducible jitter
        rng = np.random.default_rng(42)
    
        # =========================================================
        # VIOLIN PLOT
        # =========================================================
        if plot_type == "violin":
    
            for position, values, colour in zip(
                positions,
                data_groups,
                colours
            ):
    
                # Only calculate KDE-based violin when valid
                if len(values) >= 2 and np.ptp(values) > 0:
    
                    violin = ax.violinplot(
                        [values],
                        positions=[position],
                        widths=0.65,
                        showmeans=False,
                        showmedians=False,
                        showextrema=False
                    )
    
                    for body in violin['bodies']:
                        body.set_facecolor(colour)
                        body.set_edgecolor('black')
                        body.set_alpha(0.35)
                        body.set_linewidth(0.8)
    
                # Individual trajectory jitter
                jitter = rng.uniform(
                    -0.13,
                    0.13,
                    size=len(values)
                )
    
                ax.scatter(
                    np.full(len(values), position) + jitter,
                    values,
                    s=14,
                    alpha=0.4,
                    color=colour,
                    edgecolors='none',
                    zorder=3
                )
    
                # Median marker
                median = np.median(values)
    
                ax.scatter(
                    position,
                    median,
                    marker='_',
                    s=300,
                    linewidths=3,
                    color='black',
                    zorder=5
                )
    
            ax.set_title(
                "Diffusion Coefficient Jitter Violin Plot",
                fontsize=12
            )
    
        # =========================================================
        # BOXPLOT
        # =========================================================
        elif plot_type == "boxplot":
    
            box = ax.boxplot(
                data_groups,
                positions=positions,
                widths=0.45,
                patch_artist=True,
                showfliers=False,
                showmeans=False,
                medianprops={
                    'color': 'black',
                    'linewidth': 2
                },
                whiskerprops={
                    'color': 'black',
                    'linewidth': 1
                },
                capprops={
                    'color': 'black',
                    'linewidth': 1
                }
            )
    
            for patch, colour in zip(
                box['boxes'],
                colours
            ):
    
                patch.set_facecolor(colour)
                patch.set_alpha(0.35)
                patch.set_edgecolor('black')
    
            for position, values, colour in zip(
                positions,
                data_groups,
                colours
            ):
    
                jitter = rng.uniform(
                    -0.16,
                    0.16,
                    size=len(values)
                )
    
                ax.scatter(
                    np.full(len(values), position) + jitter,
                    values,
                    s=14,
                    alpha=0.4,
                    color=colour,
                    edgecolors='none',
                    zorder=3
                )
    
            ax.set_title(
                "Diffusion Coefficient Jitter Boxplot",
                fontsize=12
            )
    
        # ---------------------------------------------------------
        # Shared axis formatting
        # ---------------------------------------------------------
        ax.set_ylabel(
            "Diffusion Coefficient (μm²/s)",
            fontsize=11
        )
    
        ax.set_xticks(positions)
    
        ax.set_xticklabels([
            f"{label}\n(n={len(values)})"
            for label, values in zip(labels, data_groups)
        ], fontsize=10)
    
        ax.set_xlim(
            0.3,
            len(data_groups) + 0.7
        )
    
        # Automatic Y limits
        all_values = np.concatenate(data_groups)
    
        data_min = float(np.min(all_values))
        data_max = float(np.max(all_values))
    
        data_range = data_max - data_min
    
        padding = (
            0.08 * data_range
            if data_range > 0
            else max(abs(data_max) * 0.08, 0.01)
        )
    
        ax.set_ylim(
            data_min - padding,
            data_max + padding
        )
    
        ax.grid(False)
    
        self.diff_canvas.fig.tight_layout(
            pad=2.0
        )
    
        self.diff_canvas.draw_idle()

    def plot_jump_distance_histogram(self, summary_df):
        ax = self.jump_canvas.axes
        ax.clear()

        if self.trajectories_df.empty or summary_df.empty:
            ax.grid(False)
            self.jump_canvas.draw()
            return

        lag_N = self.spin_jump_lag.value()
        dt_ms = self.spin_exposure.value()
        is_alex = self.chk_alex.isChecked()
        dt_sec = (dt_ms / 1000.0) * (2.0 if is_alex else 1.0)
        time_lag_ms = lag_N * dt_sec * 1000.0
        selected_chan = self.channel_selector.currentText() if self.channel_selector.isVisible() else "Single Channel"

        def _compute_jump_bin_edges(jump_arr):
            r_min = float(np.min(jump_arr))
            r_max = float(np.max(jump_arr))
            if r_max <= r_min:
                r_max = r_min + max(self.spin_jump_bin_size.value(), 1e-4)

            if self._jump_binning_mode == "bin_size":
                bin_width = self.spin_jump_bin_size.value()
                start_edge = 0.0 if r_min >= 0.0 else r_min
                edges = np.arange(start_edge, r_max + bin_width, bin_width)
                if len(edges) < 2:
                    edges = np.linspace(start_edge, r_max, max(2, self.spin_bins_jump.value()) + 1)
                self.spin_bins_jump.blockSignals(True)
                self.spin_bins_jump.setValue(int(np.clip(len(edges) - 1, 2, 500)))
                self.spin_bins_jump.blockSignals(False)
            else:
                bins_count = self.spin_bins_jump.value()
                edges = np.linspace(r_min, r_max, bins_count + 1)
                calc_bw = float(np.mean(np.diff(edges))) if len(edges) > 1 else self.spin_jump_bin_size.value()
                self.spin_jump_bin_size.blockSignals(True)
                self.spin_jump_bin_size.setValue(float(np.clip(calc_bw, 0.0001, 10.0)))
                self.spin_jump_bin_size.blockSignals(False)

            return edges

        is_overlay = self.channel_selector.isVisible() and selected_chan == "Both Channels (Overlay)" and summary_df['channel'].nunique() > 1

        if is_overlay:
            summary_df_L = summary_df[summary_df['channel'] == "Left Channel (L)"]
            summary_df_R = summary_df[summary_df['channel'] == "Right Channel (R)"]

            jumps_L = self.extract_jump_distances(summary_df_L)
            jumps_R = self.extract_jump_distances(summary_df_R)

            if len(jumps_L) == 0 and len(jumps_R) == 0:
                ax.grid(False)
                self.jump_canvas.draw()
                return

            all_jumps = np.concatenate([jumps_L, jumps_R]) if len(jumps_L) > 0 and len(jumps_R) > 0 else (jumps_L if len(jumps_L) > 0 else jumps_R)
            bin_edges = _compute_jump_bin_edges(all_jumps)

            if len(jumps_L) > 0:
                ax.hist(
                    jumps_L, bins=bin_edges, color='#008080', alpha=0.45,
                    label=f"Left Channel (L) (N={len(jumps_L)} steps)", edgecolor='black', linewidth=0.5
                )
                if self.chk_kde_jump.isChecked() and len(jumps_L) > 1:
                    x_grid_L = np.linspace(jumps_L.min(), jumps_L.max(), 300)
                    b_w_L = np.mean(np.diff(bin_edges))
                    kde_L = self._kde_with_bin_width(jumps_L, b_w_L)
                    if kde_L is not None:
                        ax.plot(x_grid_L, kde_L(x_grid_L) * len(jumps_L) * b_w_L, color='#004D4D', linewidth=2, label="Left KDE")

            if len(jumps_R) > 0:
                ax.hist(
                    jumps_R, bins=bin_edges, color='#D81B60', alpha=0.45,
                    label=f"Right Channel (R) (N={len(jumps_R)} steps)", edgecolor='black', linewidth=0.5
                )
                if self.chk_kde_jump.isChecked() and len(jumps_R) > 1:
                    x_grid_R = np.linspace(jumps_R.min(), jumps_R.max(), 300)
                    b_w_R = np.mean(np.diff(bin_edges))
                    kde_R = self._kde_with_bin_width(jumps_R, b_w_R)
                    if kde_R is not None:
                        ax.plot(x_grid_R, kde_R(x_grid_R) * len(jumps_R) * b_w_R, color='#880e4f', linewidth=2, label="Right KDE")

            jumps = all_jumps
        else:
            jumps = self.extract_jump_distances(summary_df)
            if len(jumps) == 0:
                ax.grid(False)
                self.jump_canvas.draw()
                return

            bin_edges = _compute_jump_bin_edges(jumps)
            ax.hist(
                jumps, bins=bin_edges, color='#008080', alpha=0.45,
                label=f"Jump Data [{selected_chan}] (N={len(jumps)} steps)", edgecolor='black', linewidth=0.5
            )

            if self.chk_kde_jump.isChecked() and len(jumps) > 1:
                x_grid = np.linspace(jumps.min(), jumps.max(), 300)
                b_width = np.mean(np.diff(bin_edges)) if len(bin_edges) > 1 else 1.0
                kde = self._kde_with_bin_width(jumps, b_width)
                if kde is not None:
                    ax.plot(x_grid, kde(x_grid) * len(jumps) * b_width, color='#004D4D', linewidth=2, label="Jump KDE")

        if self.jump_fit_results and len(jumps) > 0:
            x_grid = np.linspace(jumps.min(), jumps.max(), 350)
            bin_scale = np.diff(bin_edges)[0] * len(jumps) if len(bin_edges) > 1 else len(jumps)
            best_k = self.best_jump_model['components'] if self.best_jump_model else None

            show_non_best = self.chk_show_non_best_jump.isChecked()
            show_subcomps = self.chk_show_subcomponents_jump.isChecked()

            styles = ['--', '-.', ':', '-']
            colors = ['#1f77b4', '#d62728', '#9467bd', '#2ca02c']
            comp_colors = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2']

            dt_lag = dt_sec * lag_N
            sigma_loc = self._get_effective_loc_precision_um()

            for idx, fit in enumerate(self.jump_fit_results):
                k = fit['components']
                bic = fit['bic']
                is_best = (k == best_k)

                if not is_best and not show_non_best:
                    continue

                color = '#D81B60' if is_best else colors[idx % len(colors)]
                lw = 2.5 if is_best else 1.2
                ls = '-' if is_best else styles[idx % len(styles)]
                label = f"Best Fit ({k}-Comp, BIC: {bic:.1f}) ★ BEST" if is_best else f"{k}-Comp Fit (BIC: {bic:.1f})"

                y_fit = fit['pdf_func'](x_grid) * bin_scale
                ax.plot(x_grid, y_fit, color=color, linestyle=ls, linewidth=lw, label=label)

                if is_best and show_subcomps and k > 1:
                    params = fit.get('params', [])
                    sub_pdfs = fit.get('component_pdfs', fit.get('comp_pdfs', []))

                    for c_idx, p in enumerate(params):
                        w = p.get('weight', 1.0)
                        d_val = p.get('D', p.get('mean_D', 0.0))
                        d_err = p.get('D_boot_err', np.nan)
                        if not np.isfinite(d_err):
                            d_err = p.get('D_fit_err', 0.0)
                        c_color = comp_colors[c_idx % len(comp_colors)]
                        d_tag = f"{d_val:.3f} (fixed)" if p.get('is_static', False) else f"{d_val:.3f}±{d_err:.3f}"
                        c_label = f"  └ State {c_idx+1}: D={d_tag}, {w*100:.1f}%"

                        y_sub = None
                        if c_idx < len(sub_pdfs) and callable(sub_pdfs[c_idx]):
                            try:
                                y_sub = sub_pdfs[c_idx](x_grid) * bin_scale
                            except Exception:
                                y_sub = None

                        if y_sub is None and 'pdf_func' in p and callable(p['pdf_func']):
                            try:
                                y_sub = p['pdf_func'](x_grid) * bin_scale
                            except Exception:
                                y_sub = None

                        if y_sub is None:
                            sigma_sq = 2.0 * d_val * dt_lag + 2.0 * (sigma_loc ** 2)
                            if sigma_sq > 0:
                                sigma_ray = np.sqrt(sigma_sq / 2.0)
                                y_sub = w * rayleigh.pdf(x_grid, scale=sigma_ray) * bin_scale

                        if y_sub is not None:
                            ax.plot(x_grid, y_sub, color=c_color, linestyle=':', linewidth=1.8, label=c_label)

        field_suffix = self.get_field_title_suffix()

        ax.set_title(f"Jump Distance Distribution ($\Delta t = {time_lag_ms:.1f}\mathrm{{ms}}$, {lag_N} frames) — {self.sample_selector.currentText()} [{selected_chan}]{field_suffix}", fontsize=11)
        ax.set_xlabel(r"Jump Distance $r$ $[\mu\mathrm{m}]$", fontsize=11)
        ax.set_ylabel("Jump Frequency / Count", fontsize=11)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(False)

        self.jump_canvas.draw()

    def get_search_dirs_for_field(self, field_name):
        """Returns all potential image/result directories for a given field name, checking:
        1. Preprocess outputs: <Sample>/<Field>/results/ (e.g. R_avg.tif)
        2. Tracking outputs:   <Sample>/<Field>_results/
        3. Field root:         <Sample>/<Field>/
        """
        if not field_name or field_name not in self.field_dirs_map:
            return []

        info = self.field_dirs_map[field_name]
        if isinstance(info, dict):
            sample_dir = info.get("sample_dir", self.root_dir)
            traj_dir = info.get("traj_dir", "")
        else:
            traj_dir = info
            sample_dir = os.path.dirname(traj_dir)

        search_dirs = []
        if sample_dir and field_name:
            search_dirs.append(os.path.join(sample_dir, field_name, "results"))   # Preprocess: <Sample>/<Field>/results
            search_dirs.append(os.path.join(sample_dir, f"{field_name}_results")) # Tracking:   <Sample>/<Field>_results
            search_dirs.append(os.path.join(sample_dir, field_name))               # Field root:  <Sample>/<Field>

        if traj_dir and traj_dir not in search_dirs:
            search_dirs.append(traj_dir)
            search_dirs.append(os.path.join(traj_dir, "results"))

        return [d for d in list(dict.fromkeys(search_dirs)) if os.path.exists(d)]

    def plot_spatial_map(self, summary_df):
        """Delegates spatial map rendering to SpatialMapTab."""
        self.spatial_tab.plot(summary_df)

    def update_single_field_plot(self):
        """Delegates Single Field Inspector rendering to SingleFieldInspectorTab."""
        if hasattr(self, 'single_field_tab'):
            self.single_field_tab.plot()

    # ================= INTENSITY PLOTTING & INDIVIDUAL LOG AXES =================

    def plot_intensity_distribution(self, summary_df):
        fig = self.stoich_canvas.fig
        fig.clf()

        mode = self.combo_intensity_dist.currentData() or "spot_hist"

        # Fast exit if plotting is disabled via dropdown selector
        if mode == "none":
            ax = fig.add_subplot(1, 1, 1)

            ax.text(
                0.5,
                0.5,
                "Intensity Distribution plotting is paused ('None' selected).\n"
                "Choose a plot from the Plot Selector dropdown above to render.",
                ha='center',
                va='center',
                transform=ax.transAxes,
                fontsize=10,
                color='#555'
            )

            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

            self.stoich_canvas.draw()
            return

        use_log_x = self.chk_log_x_intensity.isChecked()
        use_log_y = self.chk_log_y_intensity.isChecked()

        has_isingle_data = bool(self.field_isingle_data)
        fit_kde = self.chk_intensity_kde.isChecked()

        apply_cutoff = (
            self.chk_apply_frame_cutoff.isChecked()
            and self.spin_frame_cutoff.value() > 0
        )

        # Dedicated histogram bin count for this tab.
        # This is deliberately NOT self.spin_bins, which belongs to
        # the Diffusion Coefficient Histogram.
        bins_count = self.spin_intensity_bins.value()

        def _kde_bin_width(x_vals, bin_edges):
            if (
                isinstance(bin_edges, np.ndarray)
                and len(bin_edges) > 1
            ):
                if use_log_x and bin_edges[0] > 0:
                    ratio = bin_edges[1] / bin_edges[0]

                    return x_vals * (
                        np.sqrt(ratio)
                        - 1.0 / np.sqrt(ratio)
                    )

                return np.mean(np.diff(bin_edges))

            return 1.0

        # -------------------------------------------------------------
        # Build plot layout
        # -------------------------------------------------------------
        #
        # Individual selections produce one full-size plot.
        #
        # "all" produces:
        #
        #   Spot intensity       Trajectory intensity    Scatter
        #   iSingle boxplot      Spot precision          Track length
        #
        # The iSingle boxplot is omitted if no iSingle .dat files exist.
        # -------------------------------------------------------------

        single_plot_modes = (
            "spot_hist",
            "traj_hist",
            "scatter",
            "boxplot",
            "spot_precision_hist",
            "track_length_hist",
        )

        if mode in single_plot_modes:

            axes_list = [
                fig.add_subplot(1, 1, 1)
            ]

            plot_modes = [
                mode
            ]

        else:

            plot_modes = [
                "spot_hist",
                "traj_hist",
                "scatter",
            ]

            if has_isingle_data:
                plot_modes.append(
                    "boxplot"
                )

            plot_modes.extend([
                "spot_precision_hist",
                "track_length_hist",
            ])

            n_plots = len(plot_modes)

            # Up to six plots -> sensible 2 x 3 layout
            ncols = 3
            nrows = int(
                np.ceil(n_plots / ncols)
            )

            axes_list = [
                fig.add_subplot(
                    nrows,
                    ncols,
                    index + 1
                )
                for index in range(n_plots)
            ]

        for ax in axes_list:
            ax.grid(False)

        # -------------------------------------------------------------
        # No trajectory data
        # -------------------------------------------------------------

        if self.trajectories_df.empty:

            for ax in axes_list:
                ax.text(
                    0.5,
                    0.5,
                    "No data loaded",
                    ha='center',
                    va='center',
                    transform=ax.transAxes
                )

                ax.grid(False)

            fig.tight_layout()
            self.stoich_canvas.draw()
            return

        # -------------------------------------------------------------
        # Active channel
        # -------------------------------------------------------------

        selected_chan = (
            self.channel_selector.currentText()
            if self.channel_selector.isVisible()
            else "Single Channel"
        )

        selected_chan_lbl = selected_chan

        # -------------------------------------------------------------
        # Lazily obtain spot-level data.
        #
        # Spot-level data are only required for:
        #   - spot histogram
        #   - intensity/frame scatter
        #   - trajectory intensity histogram when frame cutoff is applied
        #
        # The new precision and track-length histograms use summary_df
        # directly. This is important because summary_df already contains
        # the trajectories surviving the Track Filtering controls.
        # -------------------------------------------------------------

        needs_spots = (
            any(
                m in ("spot_hist", "scatter")
                for m in plot_modes
            )
            or (
                "traj_hist" in plot_modes
                and apply_cutoff
            )
        )

        spots_df_filter = pd.DataFrame()
        intensity_col = None

        if needs_spots:

            selected_sample = (
                self.sample_selector.currentText()
            )

            if (
                selected_sample == "All Samples Combined"
                or not selected_sample
            ):

                spots_df = self.trajectories_df

            else:

                spots_df = self.trajectories_df[
                    self.trajectories_df['sample']
                    == selected_sample
                ]

            if self._coloc_ready and self.combo_coloc_population.currentIndex() != 0:
                allowed_ids = set(summary_df['global_track_id']) if not summary_df.empty else set()
                spots_df = spots_df[spots_df['global_track_id'].isin(allowed_ids)]
            # Apply whole-trajectory frame bounds
            min_start = self.spin_start_frame.value()
            max_end = self.spin_end_frame.value()

            if (
                min_start > 0
                or max_end < self.get_max_dataset_frame()
            ):

                track_bounds = (
                    spots_df
                    .groupby('global_track_id')['frame']
                    .agg(['min', 'max'])
                )

                valid_ids = track_bounds[
                    (track_bounds['min'] >= min_start)
                    &
                    (track_bounds['max'] <= max_end)
                ].index

                spots_df = spots_df[
                    spots_df['global_track_id'].isin(
                        valid_ids
                    )
                ]

            # Apply field selection
            spots_df = self.filter_df_by_field(
                spots_df
            )

            # Locate the appropriate intensity column
            intensity_col = (
                'integrated_intensity'
                if 'integrated_intensity' in spots_df.columns
                else (
                    'intensity'
                    if 'intensity' in spots_df.columns
                    else (
                        'spot_intensity'
                        if 'spot_intensity' in spots_df.columns
                        else None
                    )
                )
            )

            # Optional Intensity-tab frame cutoff
            if apply_cutoff:

                cutoff = (
                    self.spin_frame_cutoff.value()
                )

                spots_df = spots_df[
                    spots_df['frame'] >= cutoff
                ]

            # Apply channel selection
            if selected_chan == "Left Channel (L)":

                spots_df_filter = spots_df[
                    spots_df['channel']
                    == "Left Channel (L)"
                ]

            elif selected_chan == "Right Channel (R)":

                spots_df_filter = spots_df[
                    spots_df['channel']
                    == "Right Channel (R)"
                ]

            else:

                spots_df_filter = spots_df

        # -------------------------------------------------------------
        # Plot each requested panel
        # -------------------------------------------------------------

        for current_mode, ax in zip(
            plot_modes,
            axes_list
        ):

            ax.grid(False)

            if (
                use_log_x
                and current_mode != "boxplot"
            ):
                ax.set_xscale('log')

            if use_log_y:
                ax.set_yscale('log')

            if current_mode == "spot_hist":
                if not intensity_col or spots_df_filter.empty:
                    ax.text(0.5, 0.5, "No spot intensity data", ha='center', va='center', transform=ax.transAxes)
                    continue

                df_L = spots_df_filter[spots_df_filter['channel'] == "Left Channel (L)"]
                df_R = spots_df_filter[spots_df_filter['channel'] == "Right Channel (R)"]
                df_single = spots_df_filter[~spots_df_filter['channel'].isin(["Left Channel (L)", "Right Channel (R)"])]

                if not df_L.empty:
                    vals_L = df_L[intensity_col].dropna().values
                    vals_L = vals_L[vals_L > 0]
                    if len(vals_L) > 0:
                        lbl_L = "Left Channel (L)" if self.channel_selector.isVisible() else "Spot Intensities"
                        b = np.logspace(np.log10(vals_L.min()), np.log10(vals_L.max()), bins_count) if use_log_x else bins_count
                        counts_L, bins_L, _ = ax.hist(vals_L, bins=b, color='#008080', alpha=0.45, label=lbl_L, edgecolor='black', linewidth=0.5)

                        if fit_kde and len(vals_L) > 1:
                            x_grid = np.geomspace(vals_L.min(), vals_L.max(), 300) if use_log_x else np.linspace(vals_L.min(), vals_L.max(), 300)
                            kde = gaussian_kde(vals_L, bw_method=0.1)
                            pdf = kde(x_grid)
                            y_kde = pdf * len(vals_L) * _kde_bin_width(x_grid, bins_L)
                            peak_L = float(x_grid[np.argmax(pdf)])
                            ax.plot(x_grid, y_kde, color='#004D4D', linewidth=2, label=f"Left KDE Peak: {peak_L:.1f}")

                if not df_R.empty:
                    vals_R = df_R[intensity_col].dropna().values
                    vals_R = vals_R[vals_R > 0]
                    if len(vals_R) > 0:
                        b = np.logspace(np.log10(vals_R.min()), np.log10(vals_R.max()), bins_count) if use_log_x else bins_count
                        counts_R, bins_R, _ = ax.hist(vals_R, bins=b, color='#D81B60', alpha=0.45, label="Right Channel (R)", edgecolor='black', linewidth=0.5)

                        if fit_kde and len(vals_R) > 1:
                            x_grid = np.geomspace(vals_R.min(), vals_R.max(), 300) if use_log_x else np.linspace(vals_R.min(), vals_R.max(), 300)
                            kde = gaussian_kde(vals_R, bw_method=0.1)
                            pdf = kde(x_grid)
                            y_kde = pdf * len(vals_R) * _kde_bin_width(x_grid, bins_R)
                            peak_R = float(x_grid[np.argmax(pdf)])
                            ax.plot(x_grid, y_kde, color='#880e4f', linewidth=2, label=f"Right KDE Peak: {peak_R:.1f}")

                if not df_single.empty and df_L.empty and df_R.empty:
                    vals_s = df_single[intensity_col].dropna().values
                    vals_s = vals_s[vals_s > 0]
                    if len(vals_s) > 0:
                        b = np.logspace(np.log10(vals_s.min()), np.log10(vals_s.max()), bins_count) if use_log_x else bins_count
                        counts_s, bins_s, _ = ax.hist(vals_s, bins=b, color='#008080', alpha=0.45, label="Spot Intensities", edgecolor='black', linewidth=0.5)

                        if fit_kde and len(vals_s) > 1:
                            x_grid = np.geomspace(vals_s.min(), vals_s.max(), 300) if use_log_x else np.linspace(vals_s.min(), vals_s.max(), 300)
                            kde = gaussian_kde(vals_s, bw_method=0.1)
                            pdf = kde(x_grid)
                            y_kde = pdf * len(vals_s) * _kde_bin_width(x_grid, bins_s)
                            peak_s = float(x_grid[np.argmax(pdf)])
                            ax.plot(x_grid, y_kde, color='#004D4D', linewidth=2, label=f"KDE Peak: {peak_s:.1f}")

                if selected_chan != "Right Channel (R)":
                    isingle_L = self.spin_isingle_L.value()
                    ax.axvline(isingle_L, color='#008080', linestyle='--', linewidth=1.5, label=f"iSingle L ({isingle_L:.1f})")

                if self.channel_selector.isVisible() and self.spin_isingle_R.isVisible() and selected_chan in ["Right Channel (R)", "Both Channels (Overlay)"]:
                    isingle_R = self.spin_isingle_R.value()
                    ax.axvline(isingle_R, color='#D81B60', linestyle='--', linewidth=1.5, label=f"iSingle R ({isingle_R:.1f})")

                frame_txt = f" (Frame ≥ {self.spin_frame_cutoff.value()})" if apply_cutoff else ""
                ax.set_title(f"Spot Intensity Histogram [{selected_chan_lbl}]{frame_txt}", fontsize=10)
                ax.set_xlabel("Spot Intensity (a.u.)", fontsize=10)
                ax.set_ylabel("Spot Count", fontsize=10)
                ax.legend(loc='upper right', fontsize=8)

            elif current_mode == "traj_hist":
                if apply_cutoff:
                    if not intensity_col or spots_df_filter.empty:
                        traj_plot_df = pd.DataFrame()
                    elif 'channel' in spots_df_filter.columns:
                        traj_plot_df = (
                            spots_df_filter.groupby(['global_track_id', 'channel'], as_index=False)[intensity_col]
                            .mean()
                            .rename(columns={intensity_col: 'mean_intensity'})
                        )
                    else:
                        traj_plot_df = (
                            spots_df_filter.groupby('global_track_id', as_index=False)[intensity_col]
                            .mean()
                            .rename(columns={intensity_col: 'mean_intensity'})
                        )
                        traj_plot_df['channel'] = "Single Channel"
                else:
                    traj_plot_df = summary_df

                if traj_plot_df.empty:
                    ax.text(0.5, 0.5, "No trajectory summary data", ha='center', va='center', transform=ax.transAxes)
                    continue

                df_L = traj_plot_df[traj_plot_df['channel'] == "Left Channel (L)"]
                df_R = traj_plot_df[traj_plot_df['channel'] == "Right Channel (R)"]
                df_single = traj_plot_df[~traj_plot_df['channel'].isin(["Left Channel (L)", "Right Channel (R)"])]

                if not df_L.empty:
                    vals_L = df_L['mean_intensity'].dropna().values
                    vals_L = vals_L[vals_L > 0]
                    if len(vals_L) > 0:
                        lbl_L = "Left Channel (L)" if self.channel_selector.isVisible() else "Trajectory Mean Intensity"
                        b = np.logspace(np.log10(vals_L.min()), np.log10(vals_L.max()), bins_count) if use_log_x else bins_count
                        _, bins_tL, _ = ax.hist(vals_L, bins=b, color='#008080', alpha=0.45, label=lbl_L, edgecolor='black', linewidth=0.5)

                        if fit_kde and len(vals_L) > 1:
                            x_grid = np.geomspace(vals_L.min(), vals_L.max(), 300) if use_log_x else np.linspace(vals_L.min(), vals_L.max(), 300)
                            kde = gaussian_kde(vals_L, bw_method=0.1)
                            pdf = kde(x_grid)
                            peak_L = float(x_grid[np.argmax(pdf)])
                            ax.plot(x_grid, pdf * len(vals_L) * _kde_bin_width(x_grid, bins_tL), color='#004D4D', linewidth=2, label=f"Left KDE Peak: {peak_L:.1f}")

                if not df_R.empty:
                    vals_R = df_R['mean_intensity'].dropna().values
                    vals_R = vals_R[vals_R > 0]
                    if len(vals_R) > 0:
                        b = np.logspace(np.log10(vals_R.min()), np.log10(vals_R.max()), bins_count) if use_log_x else bins_count
                        _, bins_tR, _ = ax.hist(vals_R, bins=b, color='#D81B60', alpha=0.45, label="Right Channel (R)", edgecolor='black', linewidth=0.5)

                        if fit_kde and len(vals_R) > 1:
                            x_grid = np.geomspace(vals_R.min(), vals_R.max(), 300) if use_log_x else np.linspace(vals_R.min(), vals_R.max(), 300)
                            kde = gaussian_kde(vals_R, bw_method=0.1)
                            pdf = kde(x_grid)
                            peak_R = float(x_grid[np.argmax(pdf)])
                            ax.plot(x_grid, pdf * len(vals_R) * _kde_bin_width(x_grid, bins_tR), color='#880e4f', linewidth=2, label=f"Right KDE Peak: {peak_R:.1f}")

                if not df_single.empty and df_L.empty and df_R.empty:
                    vals_s = df_single['mean_intensity'].dropna().values
                    vals_s = vals_s[vals_s > 0]
                    if len(vals_s) > 0:
                        b = np.logspace(np.log10(vals_s.min()), np.log10(vals_s.max()), bins_count) if use_log_x else bins_count
                        _, bins_tS, _ = ax.hist(vals_s, bins=b, color='#008080', alpha=0.45, label="Trajectory Mean Intensity", edgecolor='black', linewidth=0.5)

                        if fit_kde and len(vals_s) > 1:
                            x_grid = np.geomspace(vals_s.min(), vals_s.max(), 300) if use_log_x else np.linspace(vals_s.min(), vals_s.max(), 300)
                            kde = gaussian_kde(vals_s, bw_method=0.1)
                            pdf = kde(x_grid)
                            peak_s = float(x_grid[np.argmax(pdf)])
                            ax.plot(x_grid, pdf * len(vals_s) * _kde_bin_width(x_grid, bins_tS), color='#004D4D', linewidth=2, label=f"KDE Peak: {peak_s:.1f}")

                if selected_chan != "Right Channel (R)":
                    isingle_L = self.spin_isingle_L.value()
                    ax.axvline(isingle_L, color='#008080', linestyle='--', linewidth=1.5, label=f"iSingle L ({isingle_L:.1f})")

                if self.channel_selector.isVisible() and self.spin_isingle_R.isVisible() and selected_chan in ["Right Channel (R)", "Both Channels (Overlay)"]:
                    isingle_R = self.spin_isingle_R.value()
                    ax.axvline(isingle_R, color='#D81B60', linestyle='--', linewidth=1.5, label=f"iSingle R ({isingle_R:.1f})")

                frame_txt = f" (Frame ≥ {self.spin_frame_cutoff.value()})" if apply_cutoff else ""
                ax.set_title(f"Trajectory Mean Intensity Distribution [{selected_chan_lbl}]{frame_txt}", fontsize=10)
                ax.set_xlabel("Mean Integrated Intensity (a.u.)", fontsize=10)
                ax.set_ylabel("Trajectory Count", fontsize=10)
                ax.legend(loc='upper right', fontsize=8)

            elif current_mode == "scatter":
                if not intensity_col or spots_df_filter.empty:
                    ax.text(0.5, 0.5, "No spot intensity data", ha='center', va='center', transform=ax.transAxes)
                    continue

                valid_spots = spots_df_filter[(spots_df_filter[intensity_col] > 0) & np.isfinite(spots_df_filter['frame'])]

                if not valid_spots.empty:
                    df_sp_L = valid_spots[valid_spots['channel'] == "Left Channel (L)"]
                    df_sp_R = valid_spots[valid_spots['channel'] == "Right Channel (R)"]
                    df_sp_gen = valid_spots[~valid_spots['channel'].isin(["Left Channel (L)", "Right Channel (R)"])]

                    if not df_sp_L.empty:
                        lbl = "Left Channel (L)" if self.channel_selector.isVisible() else "Spots"
                        ax.scatter(df_sp_L['frame'], df_sp_L[intensity_col], color='#008080', alpha=0.35, s=8, label=lbl, edgecolors='none')

                    if not df_sp_R.empty:
                        ax.scatter(df_sp_R['frame'], df_sp_R[intensity_col], color='#D81B60', alpha=0.35, s=8, label="Right Channel (R)", edgecolors='none')

                    if not df_sp_gen.empty and df_sp_L.empty and df_sp_R.empty:
                        ax.scatter(df_sp_gen['frame'], df_sp_gen[intensity_col], color='#008080', alpha=0.35, s=8, label="Spots", edgecolors='none')

                    if selected_chan != "Right Channel (R)":
                        isingle_L = self.spin_isingle_L.value()
                        if isingle_L > 0:
                            ax.axhline(isingle_L, color='#008080', linestyle='--', linewidth=1.5, label=f"iSingle L ({isingle_L:.1f})")

                    if self.channel_selector.isVisible() and self.spin_isingle_R.isVisible() and selected_chan in ["Right Channel (R)", "Both Channels (Overlay)"]:
                        isingle_R = self.spin_isingle_R.value()
                        if isingle_R > 0:
                            ax.axhline(isingle_R, color='#D81B60', linestyle='--', linewidth=1.5, label=f"iSingle R ({isingle_R:.1f})")

                    if self.spin_frame_cutoff.value() > 0:
                        cutoff_val = self.spin_frame_cutoff.value()
                        ax.axvline(cutoff_val, color='gray', linestyle=':', linewidth=1.2, label=f"Cutoff Frame ({cutoff_val})")

                    ax.set_title("Spot Intensity vs. Frame Number", fontsize=10)
                    ax.set_xlabel("Frame Number", fontsize=10)
                    ax.set_ylabel("Spot Intensity [a.u.]", fontsize=10)
                    ax.legend(loc='upper right', fontsize=8)

            elif current_mode == "boxplot":

                if not has_isingle_data:
                    ax.text(
                        0.5,
                        0.5,
                        "No scanned field iSingle .dat files found",
                        ha='center',
                        va='center',
                        transform=ax.transAxes
                    )
                    continue

                df_is = pd.DataFrame(
                    self.field_isingle_data
                )

                if self.channel_selector.isVisible():

                    if selected_chan == "Left Channel (L)":
                        df_is = df_is[
                            df_is['channel']
                            == "Left Channel (L)"
                        ]

                    elif selected_chan == "Right Channel (R)":
                        df_is = df_is[
                            df_is['channel']
                            == "Right Channel (R)"
                        ]

                if not df_is.empty:

                    channels = (
                        df_is['channel']
                        .unique()
                    )

                    data_by_chan = [
                        df_is[
                            df_is['channel'] == ch
                        ]['i_single'].values
                        for ch in channels
                    ]

                    bp = ax.boxplot(
                        data_by_chan,
                        tick_labels=channels,
                        patch_artist=True,
                        widths=0.35
                    )

                    palette = [
                        '#008080',
                        '#D81B60',
                        '#4A90E2'
                    ]

                    for patch, color in zip(
                        bp['boxes'],
                        palette[:len(channels)]
                    ):
                        patch.set_facecolor(color)
                        patch.set_alpha(0.5)

                    for idx_c, (ch, vals) in enumerate(
                        zip(channels, data_by_chan),
                        1
                    ):

                        jitter = np.random.normal(
                            0,
                            0.04,
                            size=len(vals)
                        )

                        ax.scatter(
                            np.full_like(
                                vals,
                                idx_c
                            ) + jitter,
                            vals,
                            color='black',
                            alpha=0.7,
                            zorder=3,
                            s=22
                        )

                    overall_mean = (
                        df_is['i_single'].mean()
                    )

                    ax.axhline(
                        overall_mean,
                        color='darkgreen',
                        linestyle='--',
                        linewidth=1.5,
                        label=(
                            f"Mean iSingle: "
                            f"{overall_mean:.1f} a.u."
                        )
                    )

                    ax.set_title(
                        f"Field iSingle Peaks "
                        f"(n={len(df_is)} fields/files)",
                        fontsize=10
                    )

                    ax.set_ylabel(
                        "Single Fluorophore Intensity (a.u.)",
                        fontsize=10
                    )

                    ax.legend(
                        loc='upper right',
                        fontsize=8
                    )

            # =========================================================
            # SPOT PRECISION HISTOGRAM
            # =========================================================
            #
            # mean_spot_precision is calculated for every trajectory as:
            #
            # sqrt(precision_x^2 + precision_y^2)
            #
            # and then averaged across the spots belonging to the track.
            #
            # summary_df has already passed the active Track Filtering
            # parameters before reaching this function.
            # =========================================================

            elif current_mode == "spot_precision_hist":

                if (
                    summary_df.empty
                    or 'mean_spot_precision'
                    not in summary_df.columns
                ):

                    ax.text(
                        0.5,
                        0.5,
                        "No spot precision data",
                        ha='center',
                        va='center',
                        transform=ax.transAxes
                    )

                    continue

                precision_vals = pd.to_numeric(
                    summary_df[
                        'mean_spot_precision'
                    ],
                    errors='coerce'
                ).values

                precision_vals = precision_vals[
                    np.isfinite(precision_vals)
                ]

                # Precision cannot physically be negative.
                precision_vals = precision_vals[
                    precision_vals >= 0
                ]

                if len(precision_vals) == 0:

                    ax.text(
                        0.5,
                        0.5,
                        "No valid spot precision data",
                        ha='center',
                        va='center',
                        transform=ax.transAxes
                    )

                    continue

                # For log-X plotting there must not be zeros.
                if use_log_x:
                    precision_vals = precision_vals[
                        precision_vals > 0
                    ]

                if len(precision_vals) == 0:

                    ax.text(
                        0.5,
                        0.5,
                        "No positive spot precision data "
                        "available for log scale",
                        ha='center',
                        va='center',
                        transform=ax.transAxes
                    )

                    continue

                # Construct bins.
                if use_log_x:

                    if (
                        precision_vals.min()
                        == precision_vals.max()
                    ):

                        precision_bins = bins_count

                    else:

                        precision_bins = np.logspace(
                            np.log10(
                                precision_vals.min()
                            ),
                            np.log10(
                                precision_vals.max()
                            ),
                            bins_count + 1
                        )

                else:

                    precision_bins = bins_count

                ax.hist(
                    precision_vals,
                    bins=precision_bins,
                    color='#4A90E2',
                    alpha=0.55,
                    edgecolor='black',
                    linewidth=0.5,
                    label=(
                        f"Filtered Tracks "
                        f"(n={len(precision_vals)})"
                    )
                )

                # Show active spot precision cutoffs
                min_prec = (
                    self.spin_min_spot_prec.value()
                )

                max_prec = (
                    self.spin_max_spot_prec.value()
                )

                if min_prec > 0:

                    ax.axvline(
                        min_prec,
                        color='#D55E00',
                        linestyle='--',
                        linewidth=1.5,
                        label=(
                            f"Min cutoff: "
                            f"{min_prec:.1f} nm"
                        )
                    )

                if max_prec > 0:

                    ax.axvline(
                        max_prec,
                        color='#CC0000',
                        linestyle='--',
                        linewidth=1.5,
                        label=(
                            f"Max cutoff: "
                            f"{max_prec:.1f} nm"
                        )
                    )

                ax.set_title(
                    "Mean Spot Precision of Filtered Trajectories "
                    f"(n={len(precision_vals)})",
                    fontsize=10
                )

                ax.set_xlabel(
                    r"Mean Spot Precision "
                    r"$\sqrt{\sigma_x^2+\sigma_y^2}$ (nm)",
                    fontsize=10
                )

                ax.set_ylabel(
                    "Trajectory Count",
                    fontsize=10
                )

                ax.legend(
                    loc='upper right',
                    fontsize=8
                )

            # =========================================================
            # TRACK LENGTH HISTOGRAM
            # =========================================================
            #
            # This uses the per-trajectory track_length stored when
            # diffusion_summary_df is generated.
            #
            # Therefore each histogram entry represents one track.
            # =========================================================

            elif current_mode == "track_length_hist":

                if (
                    summary_df.empty
                    or 'track_length'
                    not in summary_df.columns
                ):

                    ax.text(
                        0.5,
                        0.5,
                        "No track length data",
                        ha='center',
                        va='center',
                        transform=ax.transAxes
                    )

                    continue

                track_lengths = pd.to_numeric(
                    summary_df['track_length'],
                    errors='coerce'
                ).values

                track_lengths = track_lengths[
                    np.isfinite(track_lengths)
                ]

                track_lengths = track_lengths[
                    track_lengths > 0
                ]

                if len(track_lengths) == 0:

                    ax.text(
                        0.5,
                        0.5,
                        "No valid track length data",
                        ha='center',
                        va='center',
                        transform=ax.transAxes
                    )

                    continue

                # Track lengths are discrete integer quantities.
                #
                # For small ranges integer-centred bins look much better.
                # For very wide distributions the user-selected bin count
                # is used so hundreds/thousands of bars are not created.

                track_min = int(
                    np.floor(track_lengths.min())
                )

                track_max = int(
                    np.ceil(track_lengths.max())
                )

                integer_range = (
                    track_max
                    - track_min
                    + 1
                )

                if (
                    not use_log_x
                    and integer_range <= bins_count
                ):

                    length_bins = np.arange(
                        track_min - 0.5,
                        track_max + 1.5,
                        1.0
                    )

                elif use_log_x:

                    if track_min == track_max:
                        length_bins = bins_count

                    else:
                        length_bins = np.logspace(
                            np.log10(
                                max(track_lengths.min(), 1)
                            ),
                            np.log10(
                                track_lengths.max()
                            ),
                            bins_count + 1
                        )

                else:

                    length_bins = bins_count

                ax.hist(
                    track_lengths,
                    bins=length_bins,
                    color='#E69F00',
                    alpha=0.55,
                    edgecolor='black',
                    linewidth=0.5,
                    label=(
                        f"Filtered Tracks "
                        f"(n={len(track_lengths)})"
                    )
                )

                # Show active track-length cutoffs.
                min_len = (
                    self.spin_min_len.value()
                )

                max_len = (
                    self.spin_max_len.value()
                )

                if min_len > 0:

                    ax.axvline(
                        min_len,
                        color='#0072B2',
                        linestyle='--',
                        linewidth=1.5,
                        label=(
                            f"Min cutoff: "
                            f"{min_len} frames"
                        )
                    )

                if max_len > 0:

                    ax.axvline(
                        max_len,
                        color='#CC0000',
                        linestyle='--',
                        linewidth=1.5,
                        label=(
                            f"Max cutoff: "
                            f"{max_len} frames"
                        )
                    )

                ax.set_title(
                    "Track Length of Filtered Trajectories "
                    f"(n={len(track_lengths)})",
                    fontsize=10
                )

                ax.set_xlabel(
                    "Track Length (frames)",
                    fontsize=10
                )

                ax.set_ylabel(
                    "Trajectory Count",
                    fontsize=10
                )

                ax.legend(
                    loc='upper right',
                    fontsize=8
                )

            ax.grid(False)

        fig.tight_layout()

        self.stoich_canvas.draw()

    # ================= MSD VS TIME LAG PLOTTING (NEW TAB) =================

    def run_msd_fitting(self):
        """Explicitly enables and applies the ensemble MSD model fit and updates the MSD plot."""
        if self.trajectories_df.empty:
            QMessageBox.warning(self, "No Data", "No trajectory data loaded to fit MSD.")
            return

        if not self.chk_msd_fit_linear.isChecked():
            self.chk_msd_fit_linear.blockSignals(True)
            self.chk_msd_fit_linear.setChecked(True)
            self.chk_msd_fit_linear.blockSignals(False)

        self.plot_msd_vs_timelag()

    def plot_msd_vs_timelag(self, summary_df=None):
        """Calculates and plots Mean Squared Displacement (MSD) vs Time Lag (tau) for active selection.
        Differentiates L and R channel colors, filters channels using the MSD channel selector,
        and delegates model fitting to fitting.fit_msd_curve().
        """
        ax = self.msd_canvas.axes
        ax.clear()

        if self.channel_selector.isVisible():
            summary_df = self.get_filtered_summary_df(apply_channel_filter=False)
        elif summary_df is None:
            summary_df = self.get_filtered_summary_df()

        if self.trajectories_df.empty or summary_df.empty:
            self.lbl_msd_fit_results.setText("No trajectories available for MSD calculation.")
            ax.grid(False)
            self.msd_canvas.draw()
            return

        allowed_ids = set(summary_df['global_track_id'].unique())
        df = self.trajectories_df[self.trajectories_df['global_track_id'].isin(allowed_ids)]

        # Filter tracks by MSD tab's dedicated channel selector
        msd_chan_sel = self.combo_msd_channel.currentText() if hasattr(self, 'combo_msd_channel') else "Both Channels (Overlay)"
        if msd_chan_sel == "Left Channel (L)":
            df = df[df['channel'] == "Left Channel (L)"]
        elif msd_chan_sel == "Right Channel (R)":
            df = df[df['channel'] == "Right Channel (R)"]

        if df.empty:
            self.lbl_msd_fit_results.setText(f"No trajectories found for {msd_chan_sel}.")
            ax.grid(False)
            self.msd_canvas.draw()
            return

        pixel_size = self.spin_pixel_size.value()
        dt_ms = self.spin_exposure.value()
        is_alex = self.chk_alex.isChecked()
        dt_sec = (dt_ms / 1000.0) * (2.0 if is_alex else 1.0)

        max_lag = self.spin_msd_max_lag.value()
        fit_n_points = self.spin_msd_fit_points.value() if hasattr(self, 'spin_msd_fit_points') else 4
        selected_model = self.combo_msd_model.currentText() if hasattr(self, 'combo_msd_model') else "Linear Fit (4D·τ + 4σ²)"
        show_indiv = self.chk_msd_show_individual.isChecked()
        fit_enabled = self.chk_msd_fit_linear.isChecked()

        lags = np.arange(1, max_lag + 1)
        tau_times = lags * dt_sec

        channels_in_data = df['channel'].unique().tolist()

        # Color definitions: L = Teal (#008080), R = Crimson (#D81B60)
        chan_colors = {
            "Left Channel (L)": {'indiv': '#008080', 'avg': '#008080', 'fit': '#004D4D'},
            "Right Channel (R)": {'indiv': '#D81B60', 'avg': '#D81B60', 'fit': '#880e4f'},
            "Single Channel": {'indiv': '#008080', 'avg': '#008080', 'fit': '#004D4D'}
        }

        fit_summary_lines = []
        loc_prec = self._get_effective_loc_precision_um()

        for chan in channels_in_data:
            c_info = chan_colors.get(chan, chan_colors["Single Channel"])
            df_chan = df[df['channel'] == chan]

            msd_per_lag = {lag: [] for lag in lags}
            valid_tracks_count = 0

            for track_id, track in df_chan.groupby('global_track_id'):
                if len(track) < 3:
                    continue

                track_sorted = track.sort_values('frame')
                x = track_sorted['x'].values * pixel_size
                y = track_sorted['y'].values * pixel_size
                frames = track_sorted['frame'].values

                n_points = len(frames)
                track_msds = []

                for lag in lags:
                    if lag >= n_points:
                        track_msds.append(np.nan)
                        continue

                    dx = x[lag:] - x[:-lag]
                    dy = y[lag:] - y[:-lag]
                    dframes = frames[lag:] - frames[:-lag]

                    valid_step_mask = (dframes == lag)
                    if not np.any(valid_step_mask):
                        track_msds.append(np.nan)
                        continue

                    sq_disp = (dx[valid_step_mask]**2 + dy[valid_step_mask]**2)
                    mean_sq = np.mean(sq_disp)
                    track_msds.append(mean_sq)
                    msd_per_lag[lag].append(mean_sq)

                valid_tracks_count += 1

                if show_indiv and not np.all(np.isnan(track_msds)):
                    ax.plot(tau_times, track_msds, color=c_info['indiv'], alpha=0.12, linewidth=0.7)

            avg_msd = np.array([np.mean(msd_per_lag[lag]) if len(msd_per_lag[lag]) > 0 else np.nan for lag in lags])
            valid_mask = np.isfinite(avg_msd)

            if np.any(valid_mask):
                tau_valid = tau_times[valid_mask]
                msd_valid = avg_msd[valid_mask]
                ax.plot(
                    tau_valid, msd_valid, 'o-',
                    color=c_info['avg'], linewidth=2.2, markersize=5,
                    label=f"Ensemble Avg [{chan}] (n={valid_tracks_count})"
                )

                if fit_enabled:
                    try:
                        fit_res = fitting.fit_msd_curve(
                            tau_valid, msd_valid,
                            model_type=selected_model,
                            num_points=fit_n_points,
                            loc_err=loc_prec
                        )
                    except Exception as e:
                        fit_res = None
                        fit_summary_lines.append(f"• <b>{chan}:</b> Fit error ({e})")
                        continue

                    if fit_res is not None:
                        d_fit = fit_res['D']
                        fit_curve = np.asarray(fit_res['fit_curve'])
                        x_fit = tau_valid if len(fit_curve) == len(tau_valid) else tau_times[:len(fit_curve)]
                        fit_lbl = (
                            f"Confined Fit [{chan}]: $D={d_fit:.3f}\\ \\mu\\mathrm{{m}}^2/\\mathrm{{s}}$, $r={fit_res['r_nm']:.0f}\\ \\mathrm{{nm}}$"
                            if fit_res['model_type'] == 'Confined 2D'
                            else f"Linear Fit [{chan}]: $D={d_fit:.3f}\\ \\mu\\mathrm{{m}}^2/\\mathrm{{s}}$"
                        )
                        ax.plot(x_fit, fit_curve, '--', color=c_info['fit'], linewidth=2.0, label=fit_lbl)
                        fit_summary_lines.append(
                            f"• <b>{chan} ({fit_res['model_type']}, {fit_res['num_points']} pts, σ={loc_prec*1000:.1f} nm):</b> {fit_res['summary']}"
                        )
                    else:
                        fit_summary_lines.append(
                            f"• <b>{chan}:</b> Fit failed or insufficient valid lag points ({len(tau_valid)} available)."
                        )

        if fit_summary_lines:
            self.lbl_msd_fit_results.setText("<b>MSD Model Fit Summary:</b><br>" + "<br>".join(fit_summary_lines))
        elif not fit_enabled:
            self.lbl_msd_fit_results.setText("MSD fitting is disabled. Click 'Fit Ensemble MSD Model' to run.")
        else:
            self.lbl_msd_fit_results.setText("No valid ensemble MSD points found for fitting.")

        field_suffix = self.get_field_title_suffix()

        ax.set_title(
            f"Mean Squared Displacement (MSD) vs Time Lag — {self.sample_selector.currentText()} [{msd_chan_sel}]{field_suffix}",
            fontsize=11
        )
        ax.set_xlabel(r"Time Lag $\tau$ [s]", fontsize=11)
        ax.set_ylabel(r"MSD $\langle r^2(\tau) \rangle$ $[\mu\mathrm{m}^2]$", fontsize=11)
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(False)

        self.msd_canvas.draw()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    viewer = ResultsViewerTab(root_dir=".")
    viewer.setWindowTitle("PySTACHIO Studio - Results Viewer")
    viewer.resize(1300, 850)
    viewer.show()
    sys.exit(app.exec())
