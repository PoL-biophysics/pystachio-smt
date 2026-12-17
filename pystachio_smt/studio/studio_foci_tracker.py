import os
import sys
import glob
from types import SimpleNamespace
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.optimize import curve_fit
from scipy.spatial import distance_matrix

try:
    import cv2
except Exception:
    cv2 = None

try:
    import tifffile
except Exception:
    tifffile = None

from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT as NavigationToolbar,
)
from matplotlib.figure import Figure

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QFormLayout,
    QPushButton, QLabel, QComboBox, QSpinBox, QDoubleSpinBox,
    QCheckBox, QFileDialog, QMessageBox, QProgressDialog, QApplication,
    QScrollArea, QStackedWidget
)
from PyQt6.QtCore import Qt

# Ensure PySTACHIO root directory is importable for untouched postprocessing.py and fitting.py
_PYSTACHIO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PYSTACHIO_ROOT not in sys.path:
    sys.path.insert(0, _PYSTACHIO_ROOT)

try:
    import postprocessing as pystachio_postprocessing
except Exception:
    pystachio_postprocessing = None

try:
    from fitting import fit_1d_gaussian_line_profile
except Exception:
    fit_1d_gaussian_line_profile = None


# =========================================================================
# CUSTOM INPUT CONTROLS PREVENTING ACCIDENTAL SCROLLING
# =========================================================================

class _NoScrollSpinBox(QSpinBox):
    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _NoScrollDoubleSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _NoScrollComboBox(QComboBox):
    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _FociMplCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None, width=9, height=7, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)


def _draw_colored_boxplot(ax, groups, labels, colors):
    """Draws a patch-colored boxplot compatible with both Matplotlib >=3.9 and <3.9."""
    try:
        bp = ax.boxplot(groups, tick_labels=labels, patch_artist=True, widths=0.42)
    except TypeError:
        bp = ax.boxplot(groups, labels=labels, patch_artist=True, widths=0.42)
    for patch, col in zip(bp['boxes'], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    for median in bp.get('medians', []):
        median.set_color('#111111')
        median.set_linewidth(1.5)
    return bp


# =========================================================================
# IMAGE THRESHOLDING, WATERSHED & SPOT DETECTION ALGORITHMS (NUMPY / SCIPY)
# =========================================================================

def compute_otsu_threshold(image: np.ndarray, nbins: int = 256) -> float:
    """Computes global Otsu threshold using NumPy."""
    finite_vals = image[np.isfinite(image)]
    if finite_vals.size == 0:
        return 0.0
    if float(np.max(finite_vals)) <= float(np.min(finite_vals)):
        return float(np.min(finite_vals))

    counts, bin_edges = np.histogram(finite_vals, bins=nbins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    counts = counts.astype(np.float64)

    weight1 = np.cumsum(counts)
    weight2 = np.cumsum(counts[::-1])[::-1]

    mean1 = np.cumsum(counts * bin_centers) / np.maximum(weight1, 1e-12)
    mean2 = (np.cumsum((counts * bin_centers)[::-1]) / np.maximum(weight2[::-1], 1e-12))[::-1]

    variance12 = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    idx = int(np.argmax(variance12))
    return float(bin_centers[idx])


def compute_multiotsu_thresholds(image: np.ndarray, classes: int = 3, nbins: int = 128) -> np.ndarray:
    """Computes multi-level Otsu thresholds via dynamic programming."""
    finite_vals = image[np.isfinite(image)]
    if finite_vals.size == 0:
        return np.array([0.0])
    vmin, vmax = float(np.min(finite_vals)), float(np.max(finite_vals))
    if vmax <= vmin:
        return np.array([vmin])

    classes = int(np.clip(classes, 2, 5))
    if classes == 2:
        return np.array([compute_otsu_threshold(finite_vals, nbins=256)])

    counts, bin_edges = np.histogram(finite_vals, bins=nbins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    prob = counts.astype(np.float64) / np.maximum(np.sum(counts), 1.0)

    omega = np.zeros((nbins, nbins), dtype=np.float64)
    mu = np.zeros((nbins, nbins), dtype=np.float64)
    sigma_b = np.zeros((nbins, nbins), dtype=np.float64)

    for i in range(nbins):
        p_sum = 0.0
        m_sum = 0.0
        for j in range(i, nbins):
            p_sum += prob[j]
            m_sum += prob[j] * bin_centers[j]
            omega[i, j] = p_sum
            if p_sum > 1e-12:
                mu[i, j] = m_sum / p_sum
                sigma_b[i, j] = p_sum * (mu[i, j] ** 2)

    dp = np.full((classes, nbins), -np.inf, dtype=np.float64)
    parent = np.zeros((classes, nbins), dtype=int)
    dp[0, :] = sigma_b[0, :]

    for c in range(1, classes):
        for j in range(c, nbins):
            best_val = -np.inf
            best_k = c - 1
            for k in range(c - 1, j):
                val = dp[c - 1, k] + sigma_b[k + 1, j]
                if val > best_val:
                    best_val = val
                    best_k = k
            dp[c, j] = best_val
            parent[c, j] = best_k

    thresholds = []
    idx = nbins - 1
    for c in range(classes - 1, 0, -1):
        idx = parent[c, idx]
        thresholds.append(bin_centers[idx])
    return np.array(sorted(thresholds), dtype=np.float64)


def segment_binary_mask(
    binary_mask: np.ndarray,
    use_watershed: bool = True,
    min_peak_dist: int = 4,
    min_area_px: int = 4,
    max_area_px: int = 500,
) -> list:
    """Converts a 2D boolean mask into a list of individual 2D boolean object masks,
    optionally splitting touching condensates via distance-transform watershedding."""
    if binary_mask is None or not np.any(binary_mask):
        return []

    if not use_watershed:
        labeled, n_obj = ndimage.label(binary_mask)
    else:
        dist = ndimage.distance_transform_edt(binary_mask)
        dist_smooth = ndimage.gaussian_filter(dist, sigma=0.8)
        size = max(3, 2 * int(min_peak_dist) + 1)
        local_max = (
            (dist_smooth == ndimage.maximum_filter(dist_smooth, size=size))
            & binary_mask
            & (dist > 0.5)
        )
        markers, n_markers = ndimage.label(local_max)

        if n_markers <= 1:
            labeled, n_obj = ndimage.label(binary_mask)
        else:
            labeled = markers.copy()
            unassigned = binary_mask & (labeled == 0)
            h, w = binary_mask.shape
            while np.any(unassigned):
                prev_unassigned = int(np.sum(unassigned))
                order = np.argsort(-dist_smooth[unassigned])
                uy, ux = np.where(unassigned)
                uy, ux = uy[order], ux[order]
                changed = False
                for r, c in zip(uy, ux):
                    r0, r1 = max(0, r - 1), min(h, r + 2)
                    c0, c1 = max(0, c - 1), min(w, c + 2)
                    neigh = labeled[r0:r1, c0:c1]
                    nz = neigh[neigh > 0]
                    if nz.size > 0:
                        vals, cnts = np.unique(nz, return_counts=True)
                        labeled[r, c] = vals[int(np.argmax(cnts))]
                        changed = True
                unassigned = binary_mask & (labeled == 0)
                if not changed or int(np.sum(unassigned)) == prev_unassigned:
                    rem_lbl, _ = ndimage.label(unassigned)
                    offset = int(labeled.max())
                    labeled[unassigned] = rem_lbl[unassigned] + offset
                    break
            n_obj = int(labeled.max())

    object_masks = []
    for lbl_id in range(1, n_obj + 1):
        obj = (labeled == lbl_id)
        area = int(np.sum(obj))
        if area >= min_area_px and (max_area_px <= 0 or area <= max_area_px):
            object_masks.append(obj)

    return object_masks


def fit_2d_gaussian_spot(image: np.ndarray, x0: float, y0: float, box_radius: int = 5):
    """Fits a 2D radially symmetric Gaussian + offset around (x0, y0) to obtain
    subpixel centroid (xc, yc), Gaussian sigma width (px), and peak amplitude."""
    h, w = image.shape
    cx_int = int(np.rint(x0))
    cy_int = int(np.rint(y0))
    r = max(3, int(box_radius))

    x_min = max(0, cx_int - r)
    x_max = min(w, cx_int + r + 1)
    y_min = max(0, cy_int - r)
    y_max = min(h, cy_int + r + 1)

    patch = image[y_min:y_max, x_min:x_max].astype(np.float64)
    if patch.size < 9:
        return float(x0), float(y0), 2.5, 0.0

    yy, xx = np.mgrid[y_min:y_max, x_min:x_max]
    bg_est = float(np.percentile(patch, 20))
    amp_est = max(float(np.max(patch) - bg_est), 1.0)

    def _gauss2d(coords, amp, xc, yc, sigma, bg):
        gx, gy = coords
        return (amp * np.exp(-((gx - xc) ** 2 + (gy - yc) ** 2) / (2.0 * sigma ** 2)) + bg).ravel()

    p0 = [amp_est, float(x0), float(y0), 2.0, bg_est]
    bounds = (
        [0.0, x_min, y_min, 0.6, -np.inf],
        [np.inf, x_max - 1, y_max - 1, max(float(r) * 1.5, 6.0), np.inf],
    )

    try:
        popt, _ = curve_fit(_gauss2d, (xx, yy), patch.ravel(), p0=p0, bounds=bounds, maxfev=600)
        amp_fit, xc_fit, yc_fit, sigma_fit, _ = popt
        return float(xc_fit), float(yc_fit), float(sigma_fit), float(amp_fit)
    except Exception:
        xc, yc = float(x0), float(y0)
        sig_mask = 2.0
        for _ in range(5):
            w_mask = np.exp(-((xx - xc) ** 2 + (yy - yc) ** 2) / (2.0 * sig_mask ** 2))
            weights = np.maximum(patch - bg_est, 0.0) * w_mask
            w_sum = float(np.sum(weights))
            if w_sum <= 0:
                break
            xc = float(np.sum(xx * weights) / w_sum)
            yc = float(np.sum(yy * weights) / w_sum)
        return xc, yc, 2.5, amp_est


def detect_foci_pystachio_style(
    image: np.ndarray,
    snr_threshold: float = 0.4,
    diam_sigma_mult: float = 1.5,
    min_diam_px: float = 3.0,
    max_diam_px: float = 12.0,
    subarray_halfsize: int = 5,
    algorithm: str = "tophat",
    anisotropic_masks: bool = False,
):
    """Detects candidate foci on a 2D image using PySTACHIO spot detection (if available)
    or SNR-thresholded top-hat maxima, iterative Gaussian masking, and 2D Gaussian width fitting."""
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    candidates = []

    used_native = False
    try:
        import spots as pystachio_spots
        import parameters as pystachio_parameters
        if hasattr(pystachio_spots, 'find_spots'):
            params = pystachio_parameters.Parameters()
            params.snr_filter_cutoff = snr_threshold
            params.subarray_halfwidth = subarray_halfsize
            # PySTACHIO versions differ; the standard detection algorithm attribute is spot_detection_method.
            params.spot_detection_method = algorithm
            detected = pystachio_spots.find_spots(img, params)
            if detected is not None and hasattr(detected, 'positions') and len(detected.positions) > 0:
                for idx_p, pos in enumerate(detected.positions):
                    px, py = float(pos[0]), float(pos[1])
                    sig = float(detected.spot_width[idx_p]) if hasattr(detected, 'spot_width') else 2.5
                    candidates.append((px, py, sig))
                used_native = True
    except Exception:
        used_native = False

    if not used_native:
        smooth_sig = ndimage.gaussian_filter(img, sigma=1.0)
        bg_est = ndimage.gaussian_filter(img, sigma=6.0)
        diff_img = smooth_sig - bg_est
        if algorithm == "log":
            diff_img = -ndimage.gaussian_laplace(img, sigma=1.5) * (1.5 ** 2)

        med = float(np.median(diff_img))
        mad = float(np.median(np.abs(diff_img - med)))
        noise_std = max(1.4826 * mad, float(np.std(diff_img)) * 0.25, 1e-6)
        thresh = med + snr_threshold * noise_std

        local_max = (diff_img == ndimage.maximum_filter(diff_img, size=5)) & (diff_img > thresh)
        ys, xs = np.where(local_max)

        order = np.argsort(-diff_img[ys, xs])
        for idx_c in order:
            x_init, y_init = float(xs[idx_c]), float(ys[idx_c])
            if any((x_init - cx) ** 2 + (y_init - cy) ** 2 < 9.0 for cx, cy, _ in candidates):
                continue
            xc, yc, sig_fit, _ = fit_2d_gaussian_spot(img, x_init, y_init, box_radius=subarray_halfsize)
            candidates.append((xc, yc, sig_fit))

    yy_full, xx_full = np.mgrid[0:h, 0:w]
    object_masks = []
    foci_records = []

    for f_idx, (xc, yc, sig_fit) in enumerate(candidates, 1):
        diam_px = float(np.clip(diam_sigma_mult * sig_fit, min_diam_px, max_diam_px))
        rad_px = 0.5 * diam_px
        circle_mask = ((xx_full - xc) ** 2 + (yy_full - yc) ** 2) <= (rad_px ** 2)
        if not np.any(circle_mask):
            circle_mask[int(np.clip(np.rint(yc), 0, h - 1)), int(np.clip(np.rint(xc), 0, w - 1))] = True

        extra = {}
        if anisotropic_masks:
            fit = fit_2d_anisotropic_gaussian(img, xc, yc, box_radius=subarray_halfsize)
            circle_mask = gaussian_ellipse_mask(img.shape, fit, diam_sigma_mult, min_diam_px, max_diam_px)
            dx = float(np.clip(diam_sigma_mult * fit['sigma_x'], min_diam_px, max_diam_px))
            dy = float(np.clip(diam_sigma_mult * fit['sigma_y'], min_diam_px, max_diam_px))
            extra = dict(sigma_x_px=fit['sigma_x'], sigma_y_px=fit['sigma_y'],
                         mask_diameter_x_px=dx, mask_diameter_y_px=dy,
                         aspect_ratio=max(dx, dy) / min(dx, dy), gaussian_R2=fit['r2'])
            xc, yc = fit['x'], fit['y']
            diam_px = 2 * np.sqrt(circle_mask.sum() / np.pi)
        object_masks.append(circle_mask)
        foci_records.append({
            'focus_id': f_idx,
            'centroid_x_px': xc,
            'centroid_y_px': yc,
            'sigma_px': sig_fit,
            'equiv_diameter_px': diam_px,
            'area_px': int(np.sum(circle_mask)),
            **extra,
        })

    return object_masks, foci_records


# =========================================================================
# ADDITIONAL FOCI DETECTORS AND ANISOTROPIC GAUSSIAN MASKS
# =========================================================================
def fit_2d_anisotropic_gaussian(image, x0, y0, box_radius=8):
    """Fit axis-aligned Gaussian with independent x/y widths; return fit diagnostics."""
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    r = max(4, int(box_radius))
    x0, y0 = float(np.clip(x0, 0, w - 1)), float(np.clip(y0, 0, h - 1))
    xlo, xhi = max(0, int(round(x0)) - r), min(w, int(round(x0)) + r + 1)
    ylo, yhi = max(0, int(round(y0)) - r), min(h, int(round(y0)) + r + 1)
    patch = img[ylo:yhi, xlo:xhi]
    yy, xx = np.mgrid[ylo:yhi, xlo:xhi]
    bg = float(np.percentile(patch, 20))
    amp = max(float(patch.max() - bg), 1e-6)
    def model(coords, a, xc, yc, sx, sy, offset):
        x, y = coords
        return (offset + a * np.exp(-0.5 * (((x - xc) / sx) ** 2 + ((y - yc) / sy) ** 2))).ravel()
    try:
        popt, _ = curve_fit(
            model, (xx, yy), patch.ravel(),
            p0=[amp, x0, y0, 2.0, 2.0, bg],
            bounds=([0, xlo, ylo, 0.6, 0.6, -np.inf],
                    [np.inf, xhi - 1, yhi - 1, max(6.0, r * 1.5), max(6.0, r * 1.5), np.inf]),
            maxfev=1200,
        )
        residual = patch.ravel() - model((xx, yy), *popt)
        ss_total = float(np.sum((patch - patch.mean()) ** 2))
        r2 = 1.0 - float(np.sum(residual ** 2)) / ss_total if ss_total > 0 else np.nan
        return dict(x=float(popt[1]), y=float(popt[2]), sigma_x=float(popt[3]),
                    sigma_y=float(popt[4]), amplitude=float(popt[0]), r2=r2)
    except (RuntimeError, ValueError, TypeError):
        return dict(x=x0, y=y0, sigma_x=2.0, sigma_y=2.0, amplitude=amp, r2=np.nan)


def gaussian_ellipse_mask(shape, fit, diameter_multiplier=1.5, min_diameter=3.0, max_diameter=12.0):
    """Ellipse with independent diameters multiplier*sigma_x/y, bounded separately."""
    dx = float(np.clip(diameter_multiplier * fit['sigma_x'], min_diameter, max_diameter))
    dy = float(np.clip(diameter_multiplier * fit['sigma_y'], min_diameter, max_diameter))
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    mask = (((xx - fit['x']) / (dx / 2)) ** 2 + ((yy - fit['y']) / (dy / 2)) ** 2) <= 1
    if not mask.any():
        mask[int(np.clip(round(fit['y']), 0, shape[0] - 1)),
             int(np.clip(round(fit['x']), 0, shape[1] - 1))] = True
    return mask


def detect_additional_foci(image, method, threshold=0.0, threshold_percent=False,
                           smooth_sigma=1.0, gradient_threshold=1.0, min_distance=4,
                           min_area=5, max_area=300, min_sigma=1.0, max_sigma=5.0,
                           n_scales=8, response_threshold=2.0, diameter_multiplier=1.5,
                           min_diameter=3.0, max_diameter=12.0, fit_radius=8):
    """Generate candidate centres using selected method, then Gaussian ellipse masks."""
    from skimage.segmentation import watershed
    img = np.asarray(image, dtype=np.float64)
    img = np.nan_to_num(img, nan=float(np.nanmedian(img)) if np.isfinite(img).any() else 0.0)
    work = ndimage.gaussian_filter(img, smooth_sigma) if smooth_sigma > 0 else img.copy()
    candidates = []
    if method == 'Binary Thresholding':
        cut = float(work.max()) * threshold / 100.0 if threshold_percent else threshold
        foreground = work > cut
        regions = segment_binary_mask(foreground, use_watershed=True,
                                      min_peak_dist=min_distance, min_area_px=min_area,
                                      max_area_px=max_area)
        for region in regions:
            cy, cx = ndimage.center_of_mass(np.maximum(work - cut, 0) + 1e-9, labels=region, index=True)
            candidates.append((float(cx), float(cy)))
    elif method in ('Sobel + Watershed', 'Gradient Magnitude + Region Filling'):
        gx = ndimage.sobel(work, axis=1)
        gy = ndimage.sobel(work, axis=0)
        grad = np.hypot(gx, gy)
        med = float(np.median(grad))
        mad = max(1.4826 * float(np.median(np.abs(grad - med))), 1e-9)
        if method == 'Sobel + Watershed':
            foreground = work > np.median(work) + 0.5 * np.std(work)
            peak = (work == ndimage.maximum_filter(work, size=2 * min_distance + 1)) & foreground
            markers, _ = ndimage.label(peak)
            labels = watershed(grad, markers=markers, mask=foreground)
            regions = [labels == i for i in range(1, int(labels.max()) + 1)]
        else:
            edges = grad > med + gradient_threshold * mad
            edges = ndimage.binary_closing(edges, iterations=2)
            foreground = ndimage.binary_fill_holes(edges)
            foreground |= ndimage.binary_dilation(edges, iterations=1) & (work > np.median(work) + 0.5 * np.std(work))
            if not np.any(foreground) or not np.any(ndimage.binary_fill_holes(foreground)):
                foreground = work > np.median(work) + 0.5 * np.std(work)
            foreground |= work > np.median(work) + 0.5 * np.std(work)
            regions = segment_binary_mask(foreground, use_watershed=True,
                                          min_peak_dist=min_distance, min_area_px=min_area,
                                          max_area_px=max_area)
        for region in regions:
            area = int(region.sum())
            if min_area <= area <= max_area and area > 0:
                cy, cx = ndimage.center_of_mass(np.maximum(work - np.median(work), 0) + 1e-9,
                                                 labels=region, index=True)
                candidates.append((float(cx), float(cy)))
        if method == 'Gradient Magnitude + Region Filling' and not candidates:
            peak = (work == ndimage.maximum_filter(work, size=2 * min_distance + 1))
            peak &= work > np.median(work) + 0.5 * np.std(work)
            ys, xs = np.where(peak)
            candidates = [(float(x), float(y)) for y, x in zip(ys, xs)]
    else:
        sigmas = np.linspace(min_sigma, max_sigma, max(2, int(n_scales)))
        responses = []
        for sigma in sigmas:
            if method == 'Laplacian of Gaussian (LoG)':
                response = -(sigma ** 2) * ndimage.gaussian_laplace(work, sigma)
            else:
                response = ndimage.gaussian_filter(work, sigma) - ndimage.gaussian_filter(work, sigma * 1.6)
            responses.append(response)
        response = np.max(responses, axis=0)
        med = float(np.median(response))
        mad = max(1.4826 * float(np.median(np.abs(response - med))), 1e-9)
        maxima = (response == ndimage.maximum_filter(response, size=2 * min_distance + 1))
        maxima &= response > med + response_threshold * mad
        ys, xs = np.where(maxima)
        candidates = [(float(x), float(y)) for y, x in zip(ys, xs)]
    masks, records = [], []
    for x, y in candidates:
        fit = fit_2d_anisotropic_gaussian(img, x, y, box_radius=fit_radius)
        mask = gaussian_ellipse_mask(img.shape, fit, diameter_multiplier, min_diameter, max_diameter)
        area = int(mask.sum())
        if area < min_area or area > max_area:
            continue
        dx = float(np.clip(diameter_multiplier * fit['sigma_x'], min_diameter, max_diameter))
        dy = float(np.clip(diameter_multiplier * fit['sigma_y'], min_diameter, max_diameter))
        masks.append(mask)
        records.append(dict(focus_id=len(records) + 1, centroid_x_px=fit['x'],
                            centroid_y_px=fit['y'], sigma_px=np.sqrt(fit['sigma_x'] * fit['sigma_y']),
                            sigma_x_px=fit['sigma_x'], sigma_y_px=fit['sigma_y'],
                            mask_diameter_x_px=dx, mask_diameter_y_px=dy,
                            aspect_ratio=max(dx, dy) / min(dx, dy),
                            equiv_diameter_px=2 * np.sqrt(area / np.pi), area_px=area,
                            gaussian_amp=fit['amplitude'], gaussian_R2=fit['r2']))
    return masks, records

def detect_foci_from_line_profiles(
    search_dirs: list,
    channel_code: str,
    image_shape: tuple,
    diam_sigma_mult: float = 1.5,
    min_diam_px: float = 3.0,
    max_diam_px: float = 12.0,
    min_r2: float = 0.2,
    symmetry_mode: str = "Both Poles (Halved & Stacked)",
    source_image: np.ndarray = None,
    fit_radius: int = 8,
):
    """Reads cell_*/line_profile_{L|R}.csv files, fits the 1D Gaussian model via
    fitting.fit_1d_gaussian_line_profile, then refines candidate positions using
    2D anisotropic Gaussian fitting and builds elliptical foci masks."""
    if fit_1d_gaussian_line_profile is None:
        return [], []
    h, w = image_shape
    yy_full, xx_full = np.mgrid[0:h, 0:w]
    halve_and_flip = symmetry_mode.startswith("Both Poles")
    csv_files = []
    for s_dir in search_dirs:
        csv_files.extend(
            sorted(glob.glob(os.path.join(s_dir, "cell_*", f"line_profile_{channel_code}.csv")))
        )
    object_masks = []
    foci_records = []
    f_idx = 0
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        line_cols = [
            f"Channel_{channel_code}_Line_-2",
            f"Channel_{channel_code}_Line_-1",
            f"Channel_{channel_code}_Line_0",
            f"Channel_{channel_code}_Line_+1",
            f"Channel_{channel_code}_Line_+2",
        ]
        if not all(col in df.columns for col in line_cols):
            continue
        intensities = df[line_cols].to_numpy(dtype=np.float64).T  # Shape: (5, L)
        full_len = intensities.shape[1]
        fit_res = fit_1d_gaussian_line_profile(intensities, halve_and_flip=halve_and_flip)
        if fit_res is None or fit_res["r2_fit"] < min_r2:
            continue
        # Recover 2D centerline coordinates (from CSV columns or fallback cell mask skeleton)
        if "Centerline_X" in df.columns and "Centerline_Y" in df.columns:
            cx_arr = df["Centerline_X"].to_numpy(dtype=np.float64)
            cy_arr = df["Centerline_Y"].to_numpy(dtype=np.float64)
        else:
            cell_dir = os.path.dirname(csv_path)
            mask_path = os.path.join(cell_dir, f"single_cell_mask_{channel_code}.tif")
            if not os.path.exists(mask_path):
                mask_path = os.path.join(cell_dir, "single_cell_mask.tif")
            if not os.path.exists(mask_path):
                continue
            from skimage.morphology import skeletonize
            from skimage.draw import line as sk_line
            cmask = np.array(Image.open(mask_path)) > 0
            skel = skeletonize(cmask)
            pts = np.argwhere(skel)
            if len(pts) < 2:
                continue
            slope, intercept = np.polyfit(pts[:, 1], pts[:, 0], 1)
            rr, cc = sk_line(int(round(intercept)), 0, int(round(slope * (w - 1) + intercept)), w - 1)
            valid = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            rr, cc = rr[valid], cc[valid]
            m_idx = np.where(cmask[rr, cc])[0]
            if len(m_idx) == 0:
                continue
            s_i = max(0, m_idx[0] - 5)
            e_i = min(len(rr), m_idx[-1] + 6)
            cx_arr = cc[s_i:e_i].astype(np.float64)
            cy_arr = rr[s_i:e_i].astype(np.float64)
            if len(cx_arr) != full_len:
                cx_arr = np.interp(np.linspace(0, 1, full_len), np.linspace(0, 1, len(cx_arr)), cx_arr)
                cy_arr = np.interp(np.linspace(0, 1, full_len), np.linspace(0, 1, len(cy_arr)), cy_arr)
        cell_name = os.path.basename(os.path.dirname(csv_path))
        x_idx_grid = np.arange(full_len, dtype=np.float64)
        sigma_f = fit_res["sigma"]
        for line_pos in fit_res["peak_indices_full"]:
            xc = float(np.interp(line_pos, x_idx_grid, cx_arr))
            yc = float(np.interp(line_pos, x_idx_grid, cy_arr))

            fit_success = False
            fit = None

            if source_image is not None and np.isfinite(xc) and np.isfinite(yc):
                try:
                    fit = fit_2d_anisotropic_gaussian(
                        source_image, xc, yc, box_radius=fit_radius
                    )
                    fit_success = (
                        np.isfinite(fit["r2"])
                        and np.isfinite(fit["x"])
                        and np.isfinite(fit["y"])
                        and np.isfinite(fit["sigma_x"])
                        and np.isfinite(fit["sigma_y"])
                        and fit["sigma_x"] > 0
                        and fit["sigma_y"] > 0
                        and 0 <= fit["x"] < w
                        and 0 <= fit["y"] < h
                    )
                except Exception:
                    fit_success = False

            if fit_success:
                xc = fit["x"]
                yc = fit["y"]
                sigma_x = fit["sigma_x"]
                sigma_y = fit["sigma_y"]
                sigma_px = float(np.sqrt(sigma_x * sigma_y))

                focus_mask = gaussian_ellipse_mask(
                    image_shape,
                    fit,
                    diam_sigma_mult,
                    min_diam_px,
                    max_diam_px,
                )

                dx = float(np.clip(diam_sigma_mult * sigma_x, min_diam_px, max_diam_px))
                dy = float(np.clip(diam_sigma_mult * sigma_y, min_diam_px, max_diam_px))

                area = int(np.sum(focus_mask))
                diam_px = float(2.0 * np.sqrt(area / np.pi))

                extra = {
                    "sigma_x_px": sigma_x,
                    "sigma_y_px": sigma_y,
                    "mask_diameter_x_px": dx,
                    "mask_diameter_y_px": dy,
                    "aspect_ratio": max(dx, dy) / min(dx, dy),
                    "gaussian_amp": fit["amplitude"],
                    "gaussian_R2": fit["r2"],
                }

            else:
                sigma_px = sigma_f
                diam_px = float(np.clip(diam_sigma_mult * sigma_f, min_diam_px, max_diam_px))
                rad_px = 0.5 * diam_px

                focus_mask = ((xx_full - xc) ** 2 + (yy_full - yc) ** 2) <= (rad_px ** 2)

                if not np.any(focus_mask):
                    focus_mask[int(np.clip(np.rint(yc), 0, h - 1)),
                               int(np.clip(np.rint(xc), 0, w - 1))] = True

                area = int(np.sum(focus_mask))

                extra = {
                    "gaussian_amp": np.nan,
                    "gaussian_R2": np.nan,
                }

            f_idx += 1
            object_masks.append(focus_mask)
            foci_records.append({
                "focus_id": f_idx,
                "source_track_ids": cell_name,
                "centroid_x_px": xc,
                "centroid_y_px": yc,
                "sigma_px": sigma_px,
                "equiv_diameter_px": diam_px,
                "area_px": area,
                "gaussian_baseline_C": fit_res["baseline_C"],
                "line_gaussian_amp": fit_res["amp"],
                "line_gaussian_R2": fit_res["r2_fit"],
                "line_gaussian_sigma": sigma_f,
                "gaussian_fit_success": bool(fit_success),
                **extra,
            })
    return object_masks, foci_records


# =========================================================================
# FOCI TRACKER TAB WIDGET
# =========================================================================

class FociTrackerTab(QWidget):
    """Condensate / Foci Tracker & Mask Registration tab for ResultsViewerTab."""

    METHODS = [
        "First N Frames of Tracking",
        "1D Gaussian Line-Profile Fit (Centerline CSV)",
        "PySTACHIO Spot Detection",
        "Otsu Thresholding",
        "Multi-Otsu Thresholding",
        "Binary Thresholding",
        "Sobel + Watershed",
        "Gradient Magnitude + Region Filling",
        "Laplacian of Gaussian (LoG)",
        "Difference of Gaussians (DoG)",
    ]

    IMAGE_SOURCES = [
        "First N Frames Average",
        "Frame 0 (First Frame)",
        "Full Video Average (*_avg.tif)",
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

        self.current_field = ""
        self.last_source_image = None
        self.last_source_desc = ""
        self.last_detected_masks = []          # In detection channel pixel coordinates
        self.last_registered_masks = []        # In primary registered channel pixel coordinates
        self.last_other_channel_masks = []     # In opposite channel pixel coordinates (when 2 channels exist)
        self.batch_primary_masks = {}          # field_name -> list of boolean masks in primary register_chan
        self.batch_other_masks = {}            # field_name -> list of boolean masks in other_chan
        self.last_foci_df = pd.DataFrame()
        self.batch_foci_df = pd.DataFrame()
        self.batch_intensity_values = []
        self.batch_field_counts = {}

        # Cache of non-foci cell masks from ResultsViewerTab's Track Filtering panel
        self._cell_masks_cache = {}
        self._global_cell_mask_cache = None
        self.last_cell_mask_status = ""

        self._init_canvas_ui()
        self._init_sidebar_options()
        self._on_method_changed()

    def _init_canvas_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self.combo_plot_view = _NoScrollComboBox()
        self.combo_plot_view.addItems(["Condensate Finder", "Statistics Plots"])
        layout.addWidget(self.combo_plot_view)
        self.plot_view_stack = QStackedWidget(self)
        layout.addWidget(self.plot_view_stack, 1)

        finder_page = QWidget(self)
        finder_layout = QVBoxLayout(finder_page)
        finder_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = _FociMplCanvas(self, width=9, height=7, dpi=100)
        self.toolbar = NavigationToolbar(self.canvas, self)
        finder_layout.addWidget(self.toolbar)

        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setWidget(self.canvas)
        finder_layout.addWidget(self.scroll_area, 1)
        self.plot_view_stack.addWidget(finder_page)

        statistics_page = QWidget(self)
        statistics_layout = QVBoxLayout(statistics_page)
        statistics_layout.setContentsMargins(0, 0, 0, 0)
        statistics_scroll = QScrollArea(self)
        statistics_scroll.setWidgetResizable(True)
        statistics_content = QWidget()
        statistics_content_layout = QVBoxLayout(statistics_content)
        statistics_content_layout.setContentsMargins(0, 0, 0, 0)
        self.shape_canvas = _FociMplCanvas(self, width=9, height=4, dpi=100)
        self.shape_canvas.setMinimumHeight(520)
        statistics_content_layout.addWidget(self.shape_canvas)
        self.intensity_canvas = _FociMplCanvas(self, width=9, height=3, dpi=100)
        self.intensity_canvas.setMinimumHeight(280)
        statistics_content_layout.addWidget(self.intensity_canvas)
        self.mobility_canvas = _FociMplCanvas(self, width=9, height=4, dpi=100)
        self.mobility_canvas.setMinimumHeight(360)
        statistics_content_layout.addWidget(self.mobility_canvas)
        statistics_scroll.setWidget(statistics_content)
        statistics_layout.addWidget(statistics_scroll)
        self.plot_view_stack.addWidget(statistics_page)
        self.combo_plot_view.currentIndexChanged.connect(self.plot_view_stack.setCurrentIndex)

    def _init_sidebar_options(self):
        self.options_group = QGroupBox("Foci / Condensate Tracker Options")
        form = QFormLayout()
        form.setVerticalSpacing(6)

        self.combo_field = _NoScrollComboBox()
        self.combo_field.currentIndexChanged.connect(self._on_local_field_changed)

        self.combo_detect_channel = _NoScrollComboBox()
        self.combo_detect_channel.addItems(["Left Channel (L)", "Right Channel (R)"])

        self.combo_register_channel = _NoScrollComboBox()
        self.combo_register_channel.addItems([
            "Same as Detection Channel",
            "Left Channel (L)",
            "Right Channel (R)",
        ])

        self.combo_method = _NoScrollComboBox()
        self.combo_method.addItems(self.METHODS)
        self.combo_method.currentIndexChanged.connect(self._on_method_changed)

        self.lbl_image_source = QLabel("Image Source:")
        self.combo_image_source = _NoScrollComboBox()
        self.combo_image_source.addItems(self.IMAGE_SOURCES)

        self.lbl_early_frames = QLabel("Early Frame Window:")
        self.spin_early_frames = _NoScrollSpinBox()
        self.spin_early_frames.setRange(1, 500)
        self.spin_early_frames.setValue(5)
        self.spin_early_frames.setSuffix(" frames")
        self.spin_early_frames.setToolTip(
            "Number of initial fluorescence frames used for early tracking or frame averaging (default: 5 per Jin et al., Sci. Adv. 2021)."
        )

        self.lbl_start_frame_offset = QLabel("Start Frame Offset:")
        self.spin_start_frame_offset = _NoScrollSpinBox()
        self.spin_start_frame_offset.setRange(0, 1000)
        self.spin_start_frame_offset.setValue(0)
        self.spin_start_frame_offset.setToolTip(
            "Starting frame index (0 = first frame; increase if initial frames are brightfield)."
        )

        self.lbl_min_early_track = QLabel("Min Early Track Frames:")
        self.spin_min_early_track = _NoScrollSpinBox()
        self.spin_min_early_track.setRange(1, 50)
        self.spin_min_early_track.setValue(2)
        self.spin_min_early_track.setToolTip("Minimum detections within the first N frames to define a condensate track.")

        # Postprocess early-track colocalization & merging controls
        self.chk_coloc_merge = QCheckBox("Merge Colocalized Early Tracks (postprocess)")
        self.chk_coloc_merge.setChecked(True)
        self.chk_coloc_merge.setToolTip(
            "Calls postprocessing.linker() to check if tracks in the first N frames colocalize with each other "
            "(Euclidean distance & Gaussian PSF overlap >= 0.75) and merges colocalized tracks into a single foci mask."
        )
        self.chk_coloc_merge.toggled.connect(self._on_coloc_merge_toggled)

        self.lbl_coloc_dist = QLabel("Colocalize Max Dist (px):")
        self.spin_coloc_dist = _NoScrollDoubleSpinBox()
        self.spin_coloc_dist.setDecimals(2)
        self.spin_coloc_dist.setRange(0.5, 30.0)
        self.spin_coloc_dist.setValue(4.00)
        self.spin_coloc_dist.setSingleStep(0.50)

        self.lbl_coloc_min_frames = QLabel("Min Colocalized Frames:")
        self.spin_coloc_min_frames = _NoScrollSpinBox()
        self.spin_coloc_min_frames.setRange(1, 50)
        self.spin_coloc_min_frames.setValue(1)

        # 1D Gaussian line-profile fitting controls
        self.lbl_line_fit_r2 = QLabel("Min Line-Fit R²:")
        self.spin_line_fit_r2 = _NoScrollDoubleSpinBox()
        self.spin_line_fit_r2.setDecimals(2)
        self.spin_line_fit_r2.setRange(-1.0, 1.0)
        self.spin_line_fit_r2.setValue(0.20)
        self.spin_line_fit_r2.setSingleStep(0.05)
        self.spin_line_fit_r2.setToolTip(
            "Minimum R² goodness-of-fit required to accept a cell's 1D Gaussian line-profile fit."
        )

        self.lbl_line_symmetry = QLabel("Line Profile Symmetry:")
        self.combo_line_symmetry = _NoScrollComboBox()
        self.combo_line_symmetry.addItems([
            "Both Poles (Halved & Stacked)",
            "Single Focus (Full Centerline)",
        ])
        self.combo_line_symmetry.setToolTip(
            "Halves and flips each centerline scan to fit symmetric polar foci, or fits across the full unsplit scan."
        )

        self.lbl_snr_thresh = QLabel("Spot SNR Threshold:")
        self.spin_snr_thresh = _NoScrollDoubleSpinBox()
        self.spin_snr_thresh.setDecimals(2)
        self.spin_snr_thresh.setRange(0.1, 50.0)
        self.spin_snr_thresh.setValue(0.40)
        self.spin_snr_thresh.setSingleStep(0.10)

        self.lbl_diam_mult = QLabel("Mask Diameter (×σ):")
        self.spin_diam_mult = _NoScrollDoubleSpinBox()
        self.spin_diam_mult.setDecimals(2)
        self.spin_diam_mult.setRange(0.5, 5.0)
        self.spin_diam_mult.setValue(1.50)
        self.spin_diam_mult.setSingleStep(0.10)
        self.spin_diam_mult.setToolTip("Circular mask diameter as multiple of fitted Gaussian σ (1.5×σ in Jin et al., Sci. Adv. 2021).")

        self.lbl_diam_bounds = QLabel("Min / Max Diam (px):")
        diam_row = QWidget()
        diam_layout = QHBoxLayout(diam_row)
        diam_layout.setContentsMargins(0, 0, 0, 0)
        diam_layout.setSpacing(4)
        self.spin_min_diam = _NoScrollDoubleSpinBox()
        self.spin_min_diam.setDecimals(1)
        self.spin_min_diam.setRange(1.0, 50.0)
        self.spin_min_diam.setValue(3.0)
        self.spin_max_diam = _NoScrollDoubleSpinBox()
        self.spin_max_diam.setDecimals(1)
        self.spin_max_diam.setRange(2.0, 100.0)
        self.spin_max_diam.setValue(12.0)
        diam_layout.addWidget(self.spin_min_diam)
        diam_layout.addWidget(QLabel("–"))
        diam_layout.addWidget(self.spin_max_diam)
        self.diam_bounds_widget = diam_row

        self.lbl_smooth_sigma = QLabel("Pre-Smooth σ (px):")
        self.spin_smooth_sigma = _NoScrollDoubleSpinBox()
        self.spin_smooth_sigma.setDecimals(2)
        self.spin_smooth_sigma.setRange(0.0, 10.0)
        self.spin_smooth_sigma.setValue(1.00)
        self.spin_smooth_sigma.setSingleStep(0.25)

        self.lbl_multiotsu_classes = QLabel("Multi-Otsu Classes:")
        self.spin_multiotsu_classes = _NoScrollSpinBox()
        self.spin_multiotsu_classes.setRange(2, 5)
        self.spin_multiotsu_classes.setValue(3)
        self.spin_multiotsu_classes.setToolTip("Number of intensity tiers (e.g. 3 = background, diffuse cytoplasm, bright foci).")

        self.chk_watershed = QCheckBox("Split Touching Foci with Watershedding")
        self.chk_watershed.setChecked(True)
        self.chk_watershed.toggled.connect(self._on_watershed_toggled)

        self.lbl_ws_dist = QLabel("Watershed Min Dist (px):")
        self.spin_ws_dist = _NoScrollSpinBox()
        self.spin_ws_dist.setRange(1, 30)
        self.spin_ws_dist.setValue(4)

        self.lbl_area_bounds = QLabel("Min / Max Area (px²):")
        area_row = QWidget()
        area_layout = QHBoxLayout(area_row)
        area_layout.setContentsMargins(0, 0, 0, 0)
        area_layout.setSpacing(4)
        self.spin_min_area = _NoScrollSpinBox()
        self.spin_min_area.setRange(1, 10000)
        self.spin_min_area.setValue(5)
        self.spin_max_area = _NoScrollSpinBox()
        self.spin_max_area.setRange(5, 50000)
        self.spin_max_area.setValue(300)
        area_layout.addWidget(self.spin_min_area)
        area_layout.addWidget(QLabel("–"))
        area_layout.addWidget(self.spin_max_area)
        self.area_bounds_widget = area_row

        # Additional image-based detection and anisotropic Gaussian controls
        self.lbl_pystachio_algorithm = QLabel("PySTACHIO Algorithm:")
        self.combo_pystachio_algorithm = _NoScrollComboBox()
        self.combo_pystachio_algorithm.addItems(["tophat", "log"])
        self.chk_ellipse_pystachio = QCheckBox("Anisotropic Gaussian Masks (PySTACHIO)")
        self.chk_ellipse_pystachio.setChecked(False)
        self.lbl_binary_threshold = QLabel("Binary Intensity Threshold:")
        self.spin_binary_threshold = _NoScrollDoubleSpinBox()
        self.spin_binary_threshold.setRange(-1e9, 1e9)
        self.spin_binary_threshold.setDecimals(2)
        self.spin_binary_threshold.setValue(100.0)
        self.chk_threshold_percent = QCheckBox("Threshold as % of Image Maximum")
        self.lbl_gradient_threshold = QLabel("Gradient Threshold (MAD):")
        self.spin_gradient_threshold = _NoScrollDoubleSpinBox()
        self.spin_gradient_threshold.setRange(0.0, 100.0)
        self.spin_gradient_threshold.setValue(1.0)
        self.lbl_min_blob_sigma = QLabel("Min Blob Sigma (px):")
        self.spin_min_blob_sigma = _NoScrollDoubleSpinBox()
        self.spin_min_blob_sigma.setRange(0.5, 30.0)
        self.spin_min_blob_sigma.setValue(1.0)
        self.lbl_max_blob_sigma = QLabel("Max Blob Sigma (px):")
        self.spin_max_blob_sigma = _NoScrollDoubleSpinBox()
        self.spin_max_blob_sigma.setRange(0.5, 50.0)
        self.spin_max_blob_sigma.setValue(5.0)
        self.lbl_blob_scales = QLabel("Blob Scales:")
        self.spin_blob_scales = _NoScrollSpinBox()
        self.spin_blob_scales.setRange(2, 50)
        self.spin_blob_scales.setValue(8)
        self.lbl_blob_response = QLabel("Blob Response Threshold (MAD):")
        self.spin_blob_response = _NoScrollDoubleSpinBox()
        self.spin_blob_response.setRange(0.0, 100.0)
        self.spin_blob_response.setValue(2.0)
        self.lbl_gaussian_fit_radius = QLabel("Gaussian Fit Radius (px):")
        self.spin_gaussian_fit_radius = _NoScrollSpinBox()
        self.spin_gaussian_fit_radius.setRange(4, 30)
        self.spin_gaussian_fit_radius.setValue(8)
        self.lbl_shape_bins = QLabel("Foci Histogram Bins:")
        self.spin_shape_bins = _NoScrollSpinBox()
        self.spin_shape_bins.setRange(3, 100)
        self.spin_shape_bins.setValue(15)
        self.spin_shape_bins.valueChanged.connect(self._plot_shape_histograms)

        self.btn_detect_current = QPushButton("Detect Foci (Current Field)")
        self.btn_detect_current.setStyleSheet(
            "font-weight: bold; background-color: #2e6da4; color: white; padding: 6px;"
        )
        self.btn_detect_current.clicked.connect(self.run_detection_current_field)

        self.btn_batch_register = QPushButton("Batch Detect Foci (All Fields)")
        self.btn_batch_register.setStyleSheet(
            "font-weight: bold; background-color: #006666; color: white; padding: 6px;"
        )
        self.btn_batch_register.clicked.connect(self.batch_detect_and_register_all_fields)

        self.btn_save_masks = QPushButton("Save Foci Masks")
        self.btn_save_masks.setStyleSheet(
            "font-weight: bold; background-color: #6a1b9a; color: white; padding: 6px;"
        )
        self.btn_save_masks.setToolTip(
            "Saves binary TIFF, multicolour TIFF, binary mask stack, and purple-outline "
            "frame-average overlay (with cell masks) to the field results folder."
        )
        self.btn_save_masks.clicked.connect(self.save_foci_masks)

        self.btn_export_csv = QPushButton("Export Foci Table (.tsv)")
        self.btn_export_csv.clicked.connect(self.export_foci_table)

        self.lbl_status = QLabel("Select a field and click 'Detect Foci'.")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet(
            "font-size: 10px; background-color: #f8f9fa; padding: 6px; border: 1px solid #ccc; border-radius: 4px;"
        )

        form.addRow("Field:", self.combo_field)
        form.addRow("Detection Channel:", self.combo_detect_channel)
        form.addRow("Transform Masks To:", self.combo_register_channel)
        form.addRow("Detection Method:", self.combo_method)
        form.addRow(self.lbl_image_source, self.combo_image_source)
        form.addRow(self.lbl_early_frames, self.spin_early_frames)
        form.addRow(self.lbl_start_frame_offset, self.spin_start_frame_offset)

        form.addRow(self.lbl_min_early_track, self.spin_min_early_track)
        form.addRow(self.chk_coloc_merge)
        form.addRow(self.lbl_coloc_dist, self.spin_coloc_dist)
        form.addRow(self.lbl_coloc_min_frames, self.spin_coloc_min_frames)

        form.addRow(self.lbl_line_fit_r2, self.spin_line_fit_r2)
        form.addRow(self.lbl_line_symmetry, self.combo_line_symmetry)

        form.addRow(self.lbl_snr_thresh, self.spin_snr_thresh)
        form.addRow(self.lbl_diam_mult, self.spin_diam_mult)
        form.addRow(self.lbl_diam_bounds, self.diam_bounds_widget)

        form.addRow(self.lbl_smooth_sigma, self.spin_smooth_sigma)
        form.addRow(self.lbl_multiotsu_classes, self.spin_multiotsu_classes)
        form.addRow(self.chk_watershed)
        form.addRow(self.lbl_ws_dist, self.spin_ws_dist)
        form.addRow(self.lbl_area_bounds, self.area_bounds_widget)

        form.addRow(self.lbl_pystachio_algorithm, self.combo_pystachio_algorithm)
        form.addRow(self.chk_ellipse_pystachio)
        form.addRow(self.lbl_binary_threshold, self.spin_binary_threshold)
        form.addRow(self.chk_threshold_percent)
        form.addRow(self.lbl_gradient_threshold, self.spin_gradient_threshold)
        form.addRow(self.lbl_min_blob_sigma, self.spin_min_blob_sigma)
        form.addRow(self.lbl_max_blob_sigma, self.spin_max_blob_sigma)
        form.addRow(self.lbl_blob_scales, self.spin_blob_scales)
        form.addRow(self.lbl_blob_response, self.spin_blob_response)
        form.addRow(self.lbl_gaussian_fit_radius, self.spin_gaussian_fit_radius)
        form.addRow(self.lbl_shape_bins, self.spin_shape_bins)
        form.addRow(self.btn_detect_current)
        form.addRow(self.btn_batch_register)
        form.addRow(self.btn_save_masks)
        form.addRow(self.btn_export_csv)
        form.addRow(self.lbl_status)

        self.options_group.setLayout(form)
        self.options_group.setVisible(False)

        for w in self.options_group.findChildren((_NoScrollSpinBox, _NoScrollDoubleSpinBox, _NoScrollComboBox)):
            w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # =====================================================================
    # UI STATE, CHANNEL DETECTION & FIELD SYNCHRONIZATION
    # =====================================================================

    def _on_method_changed(self):
        method = self.combo_method.currentText()
        is_tracking = method.startswith("First N Frames")
        is_line_fit = method.startswith("1D Gaussian Line-Profile")
        is_spot = method.startswith("PySTACHIO")
        is_otsu = method.startswith("Otsu")
        is_multiotsu = method.startswith("Multi-Otsu")
        is_new = method in self.METHODS[5:]
        is_blob = method in ("Laplacian of Gaussian (LoG)", "Difference of Gaussians (DoG)")
        is_binary = method == "Binary Thresholding"
        is_gradient = method in ("Sobel + Watershed", "Gradient Magnitude + Region Filling")
        is_thresh = is_otsu or is_multiotsu
        for label, widget, show in (
            (self.lbl_pystachio_algorithm, self.combo_pystachio_algorithm, is_spot),
            (None, self.chk_ellipse_pystachio, is_spot),
            (self.lbl_binary_threshold, self.spin_binary_threshold, is_binary),
            (None, self.chk_threshold_percent, is_binary),
            (self.lbl_gradient_threshold, self.spin_gradient_threshold, is_gradient),
            (self.lbl_min_blob_sigma, self.spin_min_blob_sigma, is_blob),
            (self.lbl_max_blob_sigma, self.spin_max_blob_sigma, is_blob),
            (self.lbl_blob_scales, self.spin_blob_scales, is_blob),
            (self.lbl_blob_response, self.spin_blob_response, is_blob),
            (self.lbl_gaussian_fit_radius, self.spin_gaussian_fit_radius, is_new or is_spot or is_line_fit),
        ):
            if label is not None:
                label.setVisible(show)
            widget.setVisible(show)
        self.lbl_image_source.setVisible(not is_tracking and not is_line_fit)
        self.combo_image_source.setVisible(not is_tracking and not is_line_fit)
        self.lbl_early_frames.setVisible(not is_line_fit)
        self.spin_early_frames.setVisible(not is_line_fit)
        self.lbl_start_frame_offset.setVisible(not is_line_fit)
        self.spin_start_frame_offset.setVisible(not is_line_fit)
        self.lbl_min_early_track.setVisible(is_tracking)
        self.spin_min_early_track.setVisible(is_tracking)
        self.chk_coloc_merge.setVisible(is_tracking)
        self.lbl_coloc_dist.setVisible(is_tracking)
        self.spin_coloc_dist.setVisible(is_tracking)
        self.lbl_coloc_min_frames.setVisible(is_tracking)
        self.spin_coloc_min_frames.setVisible(is_tracking)
        self._on_coloc_merge_toggled(self.chk_coloc_merge.isChecked())
        self.lbl_line_fit_r2.setVisible(is_line_fit)
        self.spin_line_fit_r2.setVisible(is_line_fit)
        self.lbl_line_symmetry.setVisible(is_line_fit)
        self.combo_line_symmetry.setVisible(is_line_fit)
        self.lbl_snr_thresh.setVisible(is_spot)
        self.spin_snr_thresh.setVisible(is_spot)
        self.lbl_diam_mult.setVisible(is_tracking or is_line_fit or is_spot or is_new)
        self.spin_diam_mult.setVisible(is_tracking or is_line_fit or is_spot or is_new)
        self.lbl_diam_bounds.setVisible(is_tracking or is_line_fit or is_spot or is_new)
        self.diam_bounds_widget.setVisible(is_tracking or is_line_fit or is_spot or is_new)
        self.lbl_smooth_sigma.setVisible(is_thresh or is_new)
        self.spin_smooth_sigma.setVisible(is_thresh or is_new)
        self.lbl_multiotsu_classes.setVisible(is_multiotsu)
        self.spin_multiotsu_classes.setVisible(is_multiotsu)
        self.chk_watershed.setVisible(is_thresh)
        self.lbl_ws_dist.setVisible(is_thresh or is_new)
        self.spin_ws_dist.setVisible(is_thresh or is_new)
        self.spin_ws_dist.setEnabled(self.chk_watershed.isChecked())
        self.lbl_area_bounds.setVisible(is_thresh or is_new)
        self.area_bounds_widget.setVisible(is_thresh or is_new)

    def _on_coloc_merge_toggled(self, checked: bool):
        self.spin_coloc_dist.setEnabled(checked)
        self.spin_coloc_min_frames.setEnabled(checked)

    def _on_watershed_toggled(self, checked: bool):
        self.spin_ws_dist.setEnabled(checked)

    def _has_two_channels(self) -> bool:
        """Returns True if both Left Channel (L) and Right Channel (R) exist in trajectories_df."""
        if self.parent is None or self.parent.trajectories_df.empty:
            return False
        if 'channel' not in self.parent.trajectories_df.columns:
            return False
        chans = set(self.parent.trajectories_df['channel'].dropna().unique())
        return ("Left Channel (L)" in chans) and ("Right Channel (R)" in chans)

    @staticmethod
    def _get_other_channel(primary_chan: str) -> str:
        return "Right Channel (R)" if primary_chan == "Left Channel (L)" else "Left Channel (L)"

    def populate_fields(self):
        """Populates the local field selector from ResultsViewerTab's active sample/fields."""
        if self.parent is None:
            return
        self.combo_field.blockSignals(True)
        prev = self.combo_field.currentText()
        self.combo_field.clear()

        fields = []
        if not self.parent.trajectories_df.empty and 'field' in self.parent.trajectories_df.columns:
            sel_sample = self.parent.sample_selector.currentText()
            if sel_sample and sel_sample != "All Samples Combined":
                sub = self.parent.trajectories_df[self.parent.trajectories_df['sample'] == sel_sample]
            else:
                sub = self.parent.trajectories_df
            fields = sorted(sub['field'].unique().tolist())
        elif self.parent.field_dirs_map:
            fields = sorted(self.parent.field_dirs_map.keys())

        for f in fields:
            self.combo_field.addItem(f)

        parent_field = self.parent.field_selector.currentText() if hasattr(self.parent, 'field_selector') else ""
        if parent_field in fields:
            self.combo_field.setCurrentText(parent_field)
        elif prev in fields:
            self.combo_field.setCurrentText(prev)

        self.combo_field.blockSignals(False)
        self.current_field = self.combo_field.currentText()

    def sync_field_from_parent(self):
        """Synchronizes selected field when ResultsViewerTab's Field dropdown changes."""
        if self.parent is None:
            return
        parent_field = self.parent.field_selector.currentText()
        if parent_field and parent_field not in ("-- All Fields --", "-- Selected Fields --"):
            idx = self.combo_field.findText(parent_field)
            if idx >= 0 and self.combo_field.currentIndex() != idx:
                self.combo_field.blockSignals(True)
                self.combo_field.setCurrentIndex(idx)
                self.combo_field.blockSignals(False)
                self.current_field = parent_field

    def _on_local_field_changed(self):
        self.current_field = self.combo_field.currentText()
        self.last_source_image = None
        self.last_detected_masks = []
        self.last_registered_masks = []
        self.last_other_channel_masks = []
        self.last_foci_df = pd.DataFrame()
        self.plot()

    def _get_effective_register_channel(self) -> str:
        reg_choice = self.combo_register_channel.currentText()
        if reg_choice == "Same as Detection Channel":
            return self.combo_detect_channel.currentText()
        return reg_choice

    # =====================================================================
    # CELL MASK CACHE & TRACK FILTERING HELPERS
    # =====================================================================

    def _sync_and_cache_cell_masks(self):
        """Synchronizes mask pattern from Track Filtering and caches non-foci cell masks
        so cell mask filtering persists even after foci_mask_* is registered."""
        if self.parent is None:
            return
        if hasattr(self.parent, 'edit_mask_pattern'):
            current_pat = self.parent.edit_mask_pattern.text().strip()
            if current_pat != getattr(self.parent, 'applied_mask_pattern', ''):
                pass

        applied_pat = str(getattr(self.parent, 'applied_mask_pattern', '')).strip().lower()
        is_foci_pat = applied_pat.startswith('foci_mask_')

        field_masks = getattr(self.parent, 'field_masks', None) or {}
        g_mask = getattr(self.parent, 'global_mask', None)

        if not is_foci_pat:
            self._cell_masks_cache.clear()
            for fld, m_info in field_masks.items():
                if m_info and m_info.get('object_masks'):
                    fname = str(m_info.get('filename', '')).lower()
                    if not fname.startswith('foci_mask_'):
                        self._cell_masks_cache[fld] = m_info
            if (
                g_mask
                and g_mask.get('object_masks')
                and not str(g_mask.get('filename', '')).lower().startswith('foci_mask_')
            ):
                self._global_cell_mask_cache = g_mask
            else:
                self._global_cell_mask_cache = None
        else:
            for fld, m_info in field_masks.items():
                if m_info and m_info.get('object_masks'):
                    fname = str(m_info.get('filename', '')).lower()
                    if not fname.startswith('foci_mask_'):
                        self._cell_masks_cache[fld] = m_info

    def _get_cell_mask_for_field(self, field_name: str):
        """Returns the active cell mask info dict from ResultsViewerTab's Track Filtering panel
        if 'Apply Mask Filter to Tracks' is checked, ignoring previously registered foci_mask_* files."""
        if self.parent is None or not hasattr(self.parent, 'chk_apply_mask'):
            return None
        if not self.parent.chk_apply_mask.isChecked():
            return None

        self._sync_and_cache_cell_masks()

        m_info = self.parent.get_mask_for_field(field_name)
        if m_info and m_info.get('object_masks'):
            fname = str(m_info.get('filename', '')).lower()
            if not fname.startswith('foci_mask_'):
                self._cell_masks_cache[field_name] = m_info
                return m_info

        if field_name in self._cell_masks_cache:
            return self._cell_masks_cache[field_name]

        if self._global_cell_mask_cache is not None and self._global_cell_mask_cache.get('object_masks'):
            return self._global_cell_mask_cache

        g_mask = getattr(self.parent, 'global_mask', None)
        if g_mask and g_mask.get('object_masks'):
            if not str(g_mask.get('filename', '')).lower().startswith('foci_mask_'):
                return g_mask

        return None

    def _filter_df_by_cell_mask(
        self,
        df_tracks: pd.DataFrame,
        track_channel: str,
        field_name: str,
        cell_mask_info: dict,
    ) -> pd.DataFrame:
        """Filters a trajectory slice to tracks with >=50% of localizations inside the cell mask,
        transforming coordinates into the mask's channel space if needed."""
        if df_tracks.empty or cell_mask_info is None or not cell_mask_info.get('object_masks'):
            return df_tracks

        union_mask = np.any(cell_mask_info['object_masks'], axis=0)
        mh, mw = union_mask.shape

        mask_channel = (
            self.parent.combo_mask_channel.currentText()
            if (self.parent is not None and hasattr(self.parent, 'combo_mask_channel'))
            else track_channel
        )
        xy_mat = self._get_xy_transform_matrix(track_channel, mask_channel, field_name)

        keep_tids = []
        for tid, trk in df_tracks.groupby('global_track_id'):
            tx = trk['x'].values.astype(np.float64)
            ty = trk['y'].values.astype(np.float64)
            if len(tx) == 0:
                continue

            if track_channel != mask_channel and xy_mat is not None:
                pts = np.vstack([tx, ty, np.ones_like(tx)])
                res = xy_mat @ pts
                tx = res[0] / res[2] if np.any(res[2] != 0) else res[0]
                ty = res[1] / res[2] if np.any(res[2] != 0) else res[1]

            cols = np.rint(tx).astype(int)
            rows = np.rint(ty).astype(int)
            valid_px = (rows >= 0) & (rows < mh) & (cols >= 0) & (cols < mw)

            spot_in = np.zeros(len(tx), dtype=bool)
            spot_in[valid_px] = union_mask[rows[valid_px], cols[valid_px]]
            if float(np.mean(spot_in)) >= 0.5:
                keep_tids.append(tid)

        return df_tracks[df_tracks['global_track_id'].isin(keep_tids)]

    def _get_all_filtered_summary_df(self) -> pd.DataFrame:
        """Fetches track summary metrics with ALL Track Filtering filters applied
        (track length, SNR, frame bounds, precision, D bounds, stoichiometry/iSingle,
        and cell mask filter), while ensuring registered foci_mask_* masks do not
        exclude Outside-Foci tracks."""
        if self.parent is None:
            return pd.DataFrame()

        self._sync_and_cache_cell_masks()

        has_chk = hasattr(self.parent, 'chk_apply_mask')
        was_checked = self.parent.chk_apply_mask.isChecked() if has_chk else False
        orig_field_masks = dict(getattr(self.parent, 'field_masks', None) or {})
        orig_global_mask = getattr(self.parent, 'global_mask', None)

        has_foci_masks_active = any(
            str(m.get('filename', '')).lower().startswith('foci_mask_')
            for m in orig_field_masks.values()
            if isinstance(m, dict)
        ) or (
            isinstance(orig_global_mask, dict)
            and str(orig_global_mask.get('filename', '')).lower().startswith('foci_mask_')
        )

        swapped_masks = False
        toggled_chk = False
        try:
            if was_checked and has_foci_masks_active:
                if self._cell_masks_cache or self._global_cell_mask_cache is not None:
                    self.parent.field_masks = dict(self._cell_masks_cache)
                    self.parent.global_mask = self._global_cell_mask_cache
                    swapped_masks = True
                elif has_chk:
                    self.parent.chk_apply_mask.blockSignals(True)
                    self.parent.chk_apply_mask.setChecked(False)
                    toggled_chk = True

            df_sum = self.parent.get_filtered_summary_df(
                apply_field_filter=False,
                apply_channel_filter=False,
            )
        finally:
            if swapped_masks:
                self.parent.field_masks = orig_field_masks
                self.parent.global_mask = orig_global_mask
            if toggled_chk and has_chk:
                self.parent.chk_apply_mask.blockSignals(True)
                self.parent.chk_apply_mask.setChecked(was_checked)
                self.parent.chk_apply_mask.blockSignals(False)

        return df_sum if df_sum is not None else pd.DataFrame()

    # =====================================================================
    # IMAGE STACK / FRAME 0 / FRAME-AVERAGED IMAGE LOADING
    # =====================================================================

    def _load_field_channel_image(
        self,
        field_name: str,
        channel_name: str,
        image_source: str,
        n_frames: int = 5,
        start_frame: int = 0,
    ):
        """Loads either Frame 0, an N-frame averaged image, or a precomputed *_avg.tif
        for the requested field and channel ('Left Channel (L)' or 'Right Channel (R)')."""
        if self.parent is None or not field_name:
            return None, "No field selected"

        search_dirs = self.parent.get_search_dirs_for_field(field_name)
        if not search_dirs:
            return None, f"No directories found for field '{field_name}'"

        is_right = (channel_name == "Right Channel (R)")
        chan_tag = "R" if is_right else "L"

        chan_stacks = []
        general_stacks = []
        chan_avgs = []

        for s_dir in search_dirs:
            for fpath in sorted(glob.glob(os.path.join(s_dir, "*.[tT][iI][fF]*"))):
                fname = os.path.basename(fpath).lower()
                if any(skip in fname for skip in ("mask", "foci_mask", "foci_detection", "foci_overlay", "bf", "brightfield", "seg")):
                    continue

                is_avg = ("_avg" in fname or "avg." in fname or "mean" in fname)
                matches_chan = (
                    f"{chan_tag.lower()}_channel" in fname
                    or f"_{chan_tag.lower()}_" in fname
                    or f"_{chan_tag.lower()}." in fname
                    or fname.startswith(f"{chan_tag.lower()}_")
                )
                matches_other = (
                    ("l_channel" in fname or "_l_" in fname or "_l." in fname or fname.startswith("l_"))
                    if is_right else
                    ("r_channel" in fname or "_r_" in fname or "_r." in fname or fname.startswith("r_"))
                )

                if matches_other and not matches_chan:
                    continue

                if is_avg:
                    if matches_chan:
                        chan_avgs.append(fpath)
                else:
                    if matches_chan:
                        chan_stacks.append(fpath)
                    else:
                        general_stacks.append(fpath)

        def _extract_from_tiff(path: str, mode: str):
            with Image.open(path) as im:
                total_frames = getattr(im, "n_frames", 1)
                if total_frames == 1:
                    arr = np.array(im, dtype=np.float64)
                    if arr.ndim == 3 and arr.shape[0] > 1 and arr.shape[-1] not in (3, 4):
                        total_frames = arr.shape[0]
                        s_idx = min(max(0, start_frame), total_frames - 1)
                        e_idx = s_idx + 1 if mode == "Frame 0 (First Frame)" else min(total_frames, s_idx + max(1, n_frames))
                        return np.mean(arr[s_idx:e_idx], axis=0), (e_idx - s_idx)
                    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
                        arr = np.mean(arr[..., :3], axis=-1)
                    return arr, 1

                s_idx = min(max(0, start_frame), total_frames - 1)
                e_idx = s_idx + 1 if mode == "Frame 0 (First Frame)" else min(total_frames, s_idx + max(1, n_frames))
                frames_list = []
                for f_i in range(s_idx, e_idx):
                    im.seek(f_i)
                    fr = np.array(im, dtype=np.float64)
                    if fr.ndim == 3 and fr.shape[-1] in (3, 4):
                        fr = np.mean(fr[..., :3], axis=-1)
                    frames_list.append(fr)
                return np.mean(frames_list, axis=0), len(frames_list)

        def _crop_if_unsplit(img_2d: np.ndarray, was_general: bool) -> np.ndarray:
            if not was_general or img_2d is None:
                return img_2d
            h, w = img_2d.shape
            has_multi = (
                not self.parent.trajectories_df.empty
                and 'channel' in self.parent.trajectories_df.columns
                and self.parent.trajectories_df['channel'].nunique() > 1
            )
            max_track_x = 0.0
            if not self.parent.trajectories_df.empty and 'field' in self.parent.trajectories_df.columns:
                f_sub = self.parent.trajectories_df[self.parent.trajectories_df['field'] == field_name]
                if not f_sub.empty and 'x' in f_sub.columns:
                    max_track_x = float(f_sub['x'].max())

            if (has_multi and w >= 2 * h * 0.8) or (max_track_x > 0 and w > 1.6 * max_track_x and w % 2 == 0):
                half_w = w // 2
                return img_2d[:, half_w:] if is_right else img_2d[:, :half_w]
            return img_2d

        if image_source == "Full Video Average (*_avg.tif)":
            ordered_candidates = [(p, False) for p in chan_avgs] + [(p, False) for p in chan_stacks] + [(p, True) for p in general_stacks]
        else:
            ordered_candidates = [(p, False) for p in chan_stacks] + [(p, True) for p in general_stacks] + [(p, False) for p in chan_avgs]

        for path, is_gen in ordered_candidates:
            try:
                img_2d, used_frames = _extract_from_tiff(path, image_source)
                img_2d = _crop_if_unsplit(img_2d, is_gen)
                if img_2d is not None and img_2d.size > 0:
                    fname = os.path.basename(path)
                    desc = f"{fname} ({used_frames} frame{'s' if used_frames != 1 else ''})"
                    return img_2d, desc
            except Exception as e:
                print(f"[FociTracker] Error reading {path}: {e}")

        return None, f"No TIFF image found for {field_name} [{channel_name}]"

    # =====================================================================
    # CROSS-CHANNEL COORDINATE & MASK REGISTRATION (L <-> R)
    # =====================================================================

    def _get_xy_transform_matrix(self, src_channel: str, dst_channel: str, field_name: str):
        """Returns 3x3 affine matrix mapping homogeneous (x_src, y_src, 1)^T -> (x_dst, y_dst, 1)^T."""
        if src_channel == dst_channel or self.parent is None:
            return np.eye(3, dtype=np.float64)

        tmat, _ = self.parent.find_transformation_matrix(field_name)
        if tmat is None:
            return None

        if tmat.shape == (2, 3):
            tmat_3x3 = np.vstack([tmat, [0.0, 0.0, 1.0]])
        elif tmat.shape == (3, 3):
            tmat_3x3 = tmat.astype(np.float64)
        else:
            return None

        # StackReg tmat maps (x_L, y_L, 1)^T -> (x_R, y_R, 1)^T
        if src_channel == "Left Channel (L)" and dst_channel == "Right Channel (R)":
            return tmat_3x3
        if src_channel == "Right Channel (R)" and dst_channel == "Left Channel (L)":
            return np.linalg.inv(tmat_3x3)
        return np.eye(3, dtype=np.float64)

    def _transform_object_masks_between_channels(
        self,
        object_masks: list,
        src_channel: str,
        dst_channel: str,
        field_name: str,
        target_shape=None,
    ) -> list:
        """Warps binary object masks between Left Channel (L) and Right Channel (R)
        using transformation_matrix.npy."""
        if src_channel == dst_channel or not object_masks:
            return [m.astype(bool) for m in object_masks]

        # scipy.ndimage.affine_transform maps output (row_out, col_out) -> input (row_in, col_in)
        xy_mat = self._get_xy_transform_matrix(dst_channel, src_channel, field_name)
        if xy_mat is None:
            return [m.astype(bool) for m in object_masks]

        rc_mat = np.array([
            [xy_mat[1, 1], xy_mat[1, 0]],
            [xy_mat[0, 1], xy_mat[0, 0]],
        ], dtype=np.float64)
        rc_offset = np.array([xy_mat[1, 2], xy_mat[0, 2]], dtype=np.float64)

        out_shape = target_shape if target_shape is not None else object_masks[0].shape
        warped_masks = []
        for obj_m in object_masks:
            warped = ndimage.affine_transform(
                obj_m.astype(np.uint8),
                matrix=rc_mat,
                offset=rc_offset,
                output_shape=out_shape,
                order=0,
                mode='constant',
                cval=0,
            ) > 0
            if np.any(warped):
                warped_masks.append(warped)

        return warped_masks

    # =====================================================================
    # OVERLAPPING MASK MERGING (>50% OVERLAP MERGES; <=50% STAYS SEPARATE)
    # =====================================================================

    @staticmethod
    def _merge_overlapping_masks(
        src_img,
        object_masks: list,
        raw_records: list,
        overlap_threshold: float = 0.50,
    ):
        """Merges any two foci masks whose pixel overlap exceeds `overlap_threshold` (50% of the
        smaller mask's area), while keeping pairs with <= 50% overlap as separate foci masks."""
        if not object_masks:
            return [], []

        masks = [m.astype(bool).copy() for m in object_masks]
        records = []
        for rec in raw_records:
            r_copy = dict(rec)
            r_copy['_constituent_count'] = 1
            r_copy['merged'] = False
            records.append(r_copy)

        def _bbox_and_area(mask: np.ndarray):
            ys, xs = np.where(mask)
            if xs.size == 0:
                return 0, -1, 0, -1, 0
            return int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()), int(xs.size)

        while len(masks) >= 2:
            n = len(masks)
            geom = [_bbox_and_area(m) for m in masks]

            best_overlap = 0.0
            best_pair = None

            for i in range(n):
                r0_i, r1_i, c0_i, c1_i, area_i = geom[i]
                if area_i == 0:
                    continue
                for j in range(i + 1, n):
                    r0_j, r1_j, c0_j, c1_j, area_j = geom[j]
                    if area_j == 0:
                        continue
                    if r0_i > r1_j or r0_j > r1_i or c0_i > c1_j or c0_j > c1_i:
                        continue

                    r0 = max(r0_i, r0_j)
                    r1 = min(r1_i, r1_j) + 1
                    c0 = max(c0_i, c0_j)
                    c1 = min(c1_i, c1_j) + 1
                    inter_px = int(np.sum(masks[i][r0:r1, c0:c1] & masks[j][r0:r1, c0:c1]))
                    if inter_px == 0:
                        continue

                    overlap_frac = float(inter_px) / float(min(area_i, area_j))
                    if overlap_frac > best_overlap:
                        best_overlap = overlap_frac
                        best_pair = (i, j)

            if best_pair is None or best_overlap <= overlap_threshold:
                break

            i, j = best_pair
            merged_m = masks[i] | masks[j]
            rec_i, rec_j = records[i], records[j]

            ys, xs = np.where(merged_m)
            area_m = int(xs.size)
            if area_m > 0:
                if src_img is not None:
                    weights = np.maximum(src_img[ys, xs] - np.percentile(src_img, 10), 1e-6)
                    xc = float(np.sum(xs * weights) / np.sum(weights))
                    yc = float(np.sum(ys * weights) / np.sum(weights))
                else:
                    xc = float(np.mean(xs))
                    yc = float(np.mean(ys))
            else:
                xc = 0.5 * (float(rec_i['centroid_x_px']) + float(rec_j['centroid_x_px']))
                yc = 0.5 * (float(rec_i['centroid_y_px']) + float(rec_j['centroid_y_px']))

            equiv_diam_px = float(2.0 * np.sqrt(max(area_m, 1) / np.pi))

            tids_i = [t for t in str(rec_i.get('source_track_ids', '')).split(',') if t]
            tids_j = [t for t in str(rec_j.get('source_track_ids', '')).split(',') if t]
            merged_tids = list(dict.fromkeys(tids_i + tids_j))

            other_i = [t for t in str(rec_i.get('colocalized_other_track_ids', '')).split(',') if t]
            other_j = [t for t in str(rec_j.get('colocalized_other_track_ids', '')).split(',') if t]
            merged_other = sorted(set(other_i + other_j))

            const_count = int(rec_i['_constituent_count']) + int(rec_j['_constituent_count'])
            n_merged_tracks = len(merged_tids) if merged_tids else const_count

            d_vals = [
                float(v) for v in (rec_i.get('D_aggresome_um2_s', np.nan), rec_j.get('D_aggresome_um2_s', np.nan))
                if pd.notna(v)
            ]
            d_agg = float(np.mean(d_vals)) if d_vals else np.nan

            merged_rec = dict(rec_i)
            merged_rec.update({
                'source_track_ids': ",".join(merged_tids),
                'n_merged_tracks': n_merged_tracks,
                'colocalized_other_track_ids': ",".join(merged_other),
                'centroid_x_px': xc,
                'centroid_y_px': yc,
                'sigma_px': equiv_diam_px / 2.355,
                'equiv_diameter_px': equiv_diam_px,
                'area_px': area_m,
                'D_aggresome_um2_s': d_agg,
                '_constituent_count': const_count,
                'merged': True,
                'gaussian_fit_success': False,
                'gaussian_R2': np.nan,
                'sigma_x_px': np.nan,
                'sigma_y_px': np.nan,
                'mask_diameter_x_px': np.nan,
                'mask_diameter_y_px': np.nan,
                'gaussian_amp': np.nan,
            })

            masks[i] = merged_m
            records[i] = merged_rec
            masks.pop(j)
            records.pop(j)

        for idx_f, rec in enumerate(records, 1):
            rec['focus_id'] = idx_f
            rec.pop('_constituent_count', None)

        return masks, records

    # =====================================================================
    # EARLY-TRACK COLOCALIZATION VIA UNTOUCHED POSTPROCESSING.PY
    # =====================================================================

    @staticmethod
    def _invoke_postprocess_linker(coloc_params, spots1: list, spots2: list):
        """Calls untouched `postprocessing.linker(coloc_params, spots1, spots2)`.
        Temporarily handles ragged object arrays inside `postprocessing.np.array` on NumPy >= 1.24
        without editing `postprocessing.py`."""
        if not spots1 or not spots2:
            return []

        if pystachio_postprocessing is not None and hasattr(pystachio_postprocessing, "linker"):
            orig_np_array = pystachio_postprocessing.np.array

            def _safe_np_array(obj, *args, **kwargs):
                try:
                    return orig_np_array(obj, *args, **kwargs)
                except ValueError:
                    if "dtype" not in kwargs:
                        return orig_np_array(obj, *args, dtype=object, **kwargs)
                    raise

            pystachio_postprocessing.np.array = _safe_np_array
            try:
                id1, id2 = pystachio_postprocessing.linker(coloc_params, spots1, spots2)
                return list(zip(id1, id2))
            finally:
                pystachio_postprocessing.np.array = orig_np_array

        # Pure SciPy fallback if postprocessing cannot be imported
        p1 = np.array([s[0] for s in spots1], dtype=np.float64)
        p2 = np.array([s[0] for s in spots2], dtype=np.float64)
        dm = distance_matrix(p1, p2)
        pairs = []
        for i in range(len(spots1)):
            w1 = 0.5 * (spots1[i][1][0][0] + spots1[i][1][0][1])
            for j in range(len(spots2)):
                if dm[i, j] <= coloc_params.colocalize_distance:
                    w2 = 0.5 * (spots2[j][1][0][0] + spots2[j][1][0][1])
                    ov = np.exp(-dm[i, j] ** 2 / (2.0 * (w1 ** 2 + w2 ** 2)))
                    if ov >= 0.75:
                        pairs.append((spots1[i], spots2[j]))
        return pairs

    def _colocalize_and_cluster_early_tracks(
        self,
        field_name: str,
        detect_chan: str,
        f_sub: pd.DataFrame,
        candidate_tids: list,
        start_f: int,
        n_early: int,
        cell_mask_info: dict = None,
    ):
        """Calls `postprocessing.linker()` frame-by-frame over the early frame window
        to determine whether tracks colocalize with each other, returning connected
        clusters of track IDs to merge into single foci masks."""
        if not candidate_tids:
            return [], {}
        if not self.chk_coloc_merge.isChecked() or (len(candidate_tids) < 2 and not self._has_two_channels()):
            return [[tid] for tid in candidate_tids], {}

        coloc_params = SimpleNamespace(
            colocalize_distance=float(self.spin_coloc_dist.value()),
            colocalize_n_frames=int(self.spin_coloc_min_frames.value()),
        )

        def _extract_spot_width(row) -> list:
            for wx_col, wy_col in (('width_x', 'width_y'), ('sigma_x', 'sigma_y')):
                if wx_col in row and wy_col in row and pd.notna(row[wx_col]) and pd.notna(row[wy_col]):
                    wx_v, wy_v = float(row[wx_col]), float(row[wy_col])
                    if wx_v > 0 and wy_v > 0:
                        return [[wx_v, wy_v]]
            for w_col in ('width', 'spot_width'):
                if w_col in row and pd.notna(row[w_col]) and float(row[w_col]) > 0:
                    wv = float(row[w_col])
                    return [[wv, wv]]
            return [[2.5, 2.5]]

        # Format each detection as [[x, y], [[wx, wy]], tid] expected by postprocessing.linker()
        primary_by_frame = {fr: [] for fr in range(start_f, start_f + n_early)}
        cand_set = set(candidate_tids)
        sub_cand = f_sub[f_sub['global_track_id'].isin(cand_set)]
        for _, row in sub_cand.iterrows():
            fr = int(row['frame'])
            if fr in primary_by_frame:
                primary_by_frame[fr].append([
                    [float(row['x']), float(row['y'])],
                    _extract_spot_width(row),
                    row['global_track_id'],
                ])

        # Also collect early tracks in the opposite channel (filtered ONLY by cell mask if active)
        secondary_by_frame = None
        if self._has_two_channels() and self.parent is not None and not self.parent.trajectories_df.empty:
            other_chan = self._get_other_channel(detect_chan)
            xy_other_to_det = self._get_xy_transform_matrix(other_chan, detect_chan, field_name)
            if xy_other_to_det is not None:
                df_all = self.parent.trajectories_df
                o_sub = df_all[
                    (df_all['field'] == field_name)
                    & (df_all['channel'] == other_chan)
                    & (df_all['frame'] >= start_f)
                    & (df_all['frame'] < start_f + n_early)
                ]
                if cell_mask_info is not None and not o_sub.empty:
                    o_sub = self._filter_df_by_cell_mask(o_sub, other_chan, field_name, cell_mask_info)
                if not o_sub.empty:
                    secondary_by_frame = {fr: [] for fr in range(start_f, start_f + n_early)}
                    for _, row in o_sub.iterrows():
                        fr = int(row['frame'])
                        if fr in secondary_by_frame:
                            pt = np.array([float(row['x']), float(row['y']), 1.0], dtype=np.float64)
                            pt_mapped = xy_other_to_det @ pt
                            px_m = float(pt_mapped[0] / pt_mapped[2]) if pt_mapped[2] != 0 else float(pt_mapped[0])
                            py_m = float(pt_mapped[1] / pt_mapped[2]) if pt_mapped[2] != 0 else float(pt_mapped[1])
                            secondary_by_frame[fr].append([
                                [px_m, py_m],
                                _extract_spot_width(row),
                                row['global_track_id'],
                            ])

        parent = {tid: tid for tid in candidate_tids}

        def _find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a, b):
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        min_frames = coloc_params.colocalize_n_frames

        # 1. Intra-channel colocalization across the first N frames via postprocessing.linker()
        pair_counts = {}
        for _, spots_list in primary_by_frame.items():
            if len(spots_list) < 2:
                continue
            matched_pairs = self._invoke_postprocess_linker(coloc_params, spots_list, spots_list)
            seen_pair = set()
            for s_a, s_b in matched_pairs:
                ta, tb = s_a[2], s_b[2]
                if ta == tb:
                    continue
                pair = (ta, tb) if str(ta) < str(tb) else (tb, ta)
                if pair not in seen_pair:
                    seen_pair.add(pair)
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1

        for (ta, tb), cnt in pair_counts.items():
            if cnt >= min_frames:
                _union(ta, tb)

        # 2. Cross-channel colocalization across the first N frames via postprocessing.linker()
        coloc_sec_map = {tid: set() for tid in candidate_tids}
        if secondary_by_frame:
            cross_counts = {}
            for fr, p_spots in primary_by_frame.items():
                s_spots = secondary_by_frame.get(fr, [])
                if not p_spots or not s_spots:
                    continue
                matched_cross = self._invoke_postprocess_linker(coloc_params, p_spots, s_spots)
                seen_cross = set()
                for s_p, s_s in matched_cross:
                    key = (s_p[2], s_s[2])
                    if key not in seen_cross:
                        seen_cross.add(key)
                        cross_counts[key] = cross_counts.get(key, 0) + 1

            sec_to_prim = {}
            for (pt, st), cnt in cross_counts.items():
                if cnt >= min_frames:
                    coloc_sec_map.setdefault(pt, set()).add(st)
                    sec_to_prim.setdefault(st, []).append(pt)

            for p_list in sec_to_prim.values():
                for k in range(1, len(p_list)):
                    _union(p_list[0], p_list[k])

        clusters_by_root = {}
        for tid in candidate_tids:
            root = _find(tid)
            clusters_by_root.setdefault(root, []).append(tid)

        return list(clusters_by_root.values()), coloc_sec_map

    # =====================================================================
    # ALL-FILTERED TRACK PARTITIONING (INSIDE VS OUTSIDE FOCI)
    # =====================================================================

    def _partition_channel_diffusion(
        self,
        full_summary_df: pd.DataFrame,
        channel_name: str,
        field_name: str,
        single_field_masks: list,
        batch_masks_by_field: dict,
    ):
        """Partitions fully filtered tracks in `channel_name` into Inside Foci vs Outside Foci
        using active registered masks, returning (d_in_array, d_out_array)."""
        if full_summary_df is None or full_summary_df.empty or 'D' not in full_summary_df.columns:
            return np.array([]), np.array([])
        if self.parent is None or self.parent.trajectories_df.empty:
            return np.array([]), np.array([])

        sub_s = full_summary_df[full_summary_df['channel'] == channel_name].copy()
        use_batch = (not self.batch_foci_df.empty) and bool(batch_masks_by_field)

        if use_batch:
            masks_lookup = batch_masks_by_field
            sub_s = sub_s[sub_s['field'].isin(masks_lookup.keys())]
        else:
            if not field_name:
                return np.array([]), np.array([])
            sub_s = sub_s[sub_s['field'] == field_name]
            masks_lookup = {field_name: single_field_masks} if single_field_masks else {}

        if sub_s.empty:
            return np.array([]), np.array([])

        union_by_field = {}
        for fld, m_list in masks_lookup.items():
            if m_list:
                union_by_field[fld] = np.any(m_list, axis=0)

        if not union_by_field:
            return np.array([]), np.array([])

        valid_keys = set(zip(sub_s['field'], sub_s['global_track_id']))
        trks = self.parent.trajectories_df[
            (self.parent.trajectories_df['channel'] == channel_name)
            & (self.parent.trajectories_df['field'].isin(masks_lookup))
        ]

        inside_tids = set()
        for (fld, tid), trk in trks.groupby(['field', 'global_track_id']):
            if (fld, tid) not in valid_keys:
                continue
            union_m = union_by_field.get(fld)
            if union_m is None:
                continue
            mh, mw = union_m.shape
            cols = np.rint(trk['x'].values).astype(int)
            rows = np.rint(trk['y'].values).astype(int)
            in_bounds = (rows >= 0) & (rows < mh) & (cols >= 0) & (cols < mw)
            if np.any(in_bounds):
                frac_in = float(np.sum(union_m[rows[in_bounds], cols[in_bounds]])) / float(len(rows))
                if frac_in >= 0.5:
                    inside_tids.add((fld, tid))

        is_in_mask = pd.Series([key in inside_tids for key in zip(sub_s['field'], sub_s['global_track_id'])], index=sub_s.index)
        d_in = sub_s[is_in_mask]['D'].dropna().values
        d_out = sub_s[~is_in_mask]['D'].dropna().values
        return d_in, d_out

    # =====================================================================
    # CORE DETECTION ROUTINE FOR A SINGLE FIELD
    # =====================================================================

    def detect_foci_for_field(self, field_name: str):
        """Runs the configured condensate/foci detection pipeline on `field_name`
        and returns (src_img, src_desc, detected_masks, registered_masks, other_chan_masks, foci_df)."""
        detect_chan = self.combo_detect_channel.currentText()
        register_chan = self._get_effective_register_channel()
        has_two_chans = self._has_two_channels()
        other_chan = self._get_other_channel(register_chan)

        method = self.combo_method.currentText()
        image_source = self.combo_image_source.currentText()
        n_early = self.spin_early_frames.value()
        start_f = self.spin_start_frame_offset.value()

        img_mode = (
            "First N Frames Average"
            if (method.startswith("First N Frames") or method.startswith("1D Gaussian Line-Profile"))
            else image_source
        )
        src_img, src_desc = self._load_field_channel_image(
            field_name, detect_chan, img_mode, n_frames=n_early, start_frame=start_f
        )

        if src_img is not None:
            h, w = src_img.shape
        else:
            h, w = 256, 256
            if self.parent is not None and not self.parent.trajectories_df.empty:
                f_df = self.parent.trajectories_df[self.parent.trajectories_df['field'] == field_name]
                if not f_df.empty:
                    w = max(64, int(np.ceil(f_df['x'].max() + 10)))
                    h = max(64, int(np.ceil(f_df['y'].max() + 10)))

        pixel_size_um = self.parent.spin_pixel_size.value() if self.parent else 0.051
        dt_ms = self.parent.spin_exposure.value() if self.parent else 5.0
        is_alex = self.parent.chk_alex.isChecked() if self.parent else False
        dt_sec = (dt_ms / 1000.0) * (2.0 if is_alex else 1.0)

        isingle_val = (
            self.parent.spin_isingle_R.value()
            if (self.parent and detect_chan == "Right Channel (R)")
            else (self.parent.spin_isingle_L.value() if self.parent else 10000.0)
        )

        self.last_cell_mask_status = ""
        object_masks = []
        raw_records = []

        # -----------------------------------------------------------------
        # PIPELINE 1: FIRST N FRAMES OF TRACKING (JIN ET AL., SCI. ADV. 2021)
        #             ONLY CELL MASK FILTERING APPLIED TO EARLY TRACKS
        # -----------------------------------------------------------------
        if method.startswith("First N Frames"):
            if self.parent is None or self.parent.trajectories_df.empty:
                return src_img, src_desc, [], [], [], pd.DataFrame()

            df = self.parent.trajectories_df
            f_sub = df[
                (df['field'] == field_name)
                & (df['channel'] == detect_chan)
                & (df['frame'] >= start_f)
                & (df['frame'] < start_f + n_early)
            ]

            cell_mask_info = self._get_cell_mask_for_field(field_name)
            if cell_mask_info is not None:
                n_before = f_sub['global_track_id'].nunique()
                f_sub = self._filter_df_by_cell_mask(f_sub, detect_chan, field_name, cell_mask_info)
                n_after = f_sub['global_track_id'].nunique()
                mask_fname = cell_mask_info.get('filename', 'cell mask')
                self.last_cell_mask_status = f"Active ({mask_fname}: {n_after}/{n_before} early tracks)"
            else:
                self.last_cell_mask_status = "Off"

            min_early_pts = self.spin_min_early_track.value()
            diam_mult = self.spin_diam_mult.value()
            min_d = self.spin_min_diam.value()
            max_d = self.spin_max_diam.value()

            candidate_tids = [
                tid for tid, trk in f_sub.groupby('global_track_id')
                if len(trk) >= min_early_pts
            ]

            # Call postprocessing.linker() to detect colocalizing tracks in the first N frames
            # and group them into merged clusters
            merged_clusters, coloc_sec_map = self._colocalize_and_cluster_early_tracks(
                field_name=field_name,
                detect_chan=detect_chan,
                f_sub=f_sub,
                candidate_tids=candidate_tids,
                start_f=start_f,
                n_early=n_early,
                cell_mask_info=cell_mask_info,
            )

            yy_full, xx_full = np.mgrid[0:h, 0:w]
            f_idx = 0

            for cluster_tids in merged_clusters:
                cluster_df = f_sub[f_sub['global_track_id'].isin(cluster_tids)]
                if cluster_df.empty:
                    continue

                x_mean = float(cluster_df['x'].mean())
                y_mean = float(cluster_df['y'].mean())

                # Apparent condensate diffusion coefficient D_a averaged over constituent early tracks
                d_aggs = []
                if dt_sec > 0:
                    for _, trk in cluster_df.groupby('global_track_id'):
                        if len(trk) >= 2:
                            trk_s = trk.sort_values('frame')
                            dx = np.diff(trk_s['x'].values * pixel_size_um)
                            dy = np.diff(trk_s['y'].values * pixel_size_um)
                            dframes = np.diff(trk_s['frame'].values)
                            valid_steps = dframes == 1
                            if np.any(valid_steps):
                                d_aggs.append(float(np.mean(dx[valid_steps] ** 2 + dy[valid_steps] ** 2) / (4.0 * dt_sec)))
                d_agg = float(np.mean(d_aggs)) if d_aggs else np.nan

                if src_img is not None:
                    xc, yc, sig_fit, _ = fit_2d_gaussian_spot(src_img, x_mean, y_mean, box_radius=6)
                else:
                    xc, yc, sig_fit = x_mean, y_mean, 3.0

                diam_px = float(np.clip(diam_mult * sig_fit, min_d, max_d))
                rad_px = 0.5 * diam_px
                circle_mask = ((xx_full - xc) ** 2 + (yy_full - yc) ** 2) <= (rad_px ** 2)
                if not np.any(circle_mask):
                    circle_mask[int(np.clip(np.rint(yc), 0, h - 1)), int(np.clip(np.rint(xc), 0, w - 1))] = True

                coloc_other_ids = sorted(
                    {str(st) for pt in cluster_tids for st in coloc_sec_map.get(pt, set())}
                )

                f_idx += 1
                object_masks.append(circle_mask)
                raw_records.append({
                    'focus_id': f_idx,
                    'source_track_ids': ",".join(str(t) for t in cluster_tids),
                    'n_merged_tracks': len(cluster_tids),
                    'colocalized_other_track_ids': ",".join(coloc_other_ids),
                    'centroid_x_px': xc,
                    'centroid_y_px': yc,
                    'sigma_px': sig_fit,
                    'equiv_diameter_px': diam_px,
                    'area_px': int(np.sum(circle_mask)),
                    'D_aggresome_um2_s': d_agg,
                })

        # -----------------------------------------------------------------
        # PIPELINE 1B: 1D GAUSSIAN LINE-PROFILE FIT (PREPROCESS CSV SCANS)
        # -----------------------------------------------------------------
        elif method.startswith("1D Gaussian Line-Profile"):
            if self.parent is None:
                return src_img, src_desc, [], [], [], pd.DataFrame()
            search_dirs = self.parent.get_search_dirs_for_field(field_name)
            chan_code = "R" if detect_chan == "Right Channel (R)" else "L"
            object_masks, raw_records = detect_foci_from_line_profiles(
                search_dirs=search_dirs,
                channel_code=chan_code,
                image_shape=(h, w),
                diam_sigma_mult=self.spin_diam_mult.value(),
                min_diam_px=self.spin_min_diam.value(),
                max_diam_px=self.spin_max_diam.value(),
                min_r2=self.spin_line_fit_r2.value(),
                symmetry_mode=self.combo_line_symmetry.currentText(),
                source_image=src_img,
                fit_radius=self.spin_gaussian_fit_radius.value(),
            )


        # -----------------------------------------------------------------
        # PIPELINE 2: PYSTACHIO SPOT DETECTION (FRAME AVG OR FRAME 0)
        # -----------------------------------------------------------------
        elif method.startswith("PySTACHIO"):
            if src_img is None:
                return None, src_desc, [], [], [], pd.DataFrame()
            object_masks, raw_records = detect_foci_pystachio_style(
                src_img,
                snr_threshold=self.spin_snr_thresh.value(),
                diam_sigma_mult=self.spin_diam_mult.value(),
                min_diam_px=self.spin_min_diam.value(),
                max_diam_px=self.spin_max_diam.value(),
                algorithm=self.combo_pystachio_algorithm.currentText(),
                anisotropic_masks=self.chk_ellipse_pystachio.isChecked(),
            )
        # -----------------------------------------------------------------
        # ADDITIONAL IMAGE-BASED FOCI DETECTORS
        # -----------------------------------------------------------------
        elif method in self.METHODS[5:]:
            if src_img is None:
                return None, src_desc, [], [], [], pd.DataFrame()
            object_masks, raw_records = detect_additional_foci(
                src_img, method,
                threshold=self.spin_binary_threshold.value(),
                threshold_percent=self.chk_threshold_percent.isChecked(),
                smooth_sigma=self.spin_smooth_sigma.value(),
                gradient_threshold=self.spin_gradient_threshold.value(),
                min_distance=self.spin_ws_dist.value(),
                min_area=self.spin_min_area.value(),
                max_area=self.spin_max_area.value(),
                min_sigma=self.spin_min_blob_sigma.value(),
                max_sigma=max(self.spin_min_blob_sigma.value(), self.spin_max_blob_sigma.value()),
                n_scales=self.spin_blob_scales.value(),
                response_threshold=self.spin_blob_response.value(),
                diameter_multiplier=self.spin_diam_mult.value(),
                min_diameter=self.spin_min_diam.value(),
                max_diameter=self.spin_max_diam.value(),
                fit_radius=self.spin_gaussian_fit_radius.value(),
            )
        # -----------------------------------------------------------------
        # PIPELINES 3 & 4: OTSU / MULTI-OTSU + OPTIONAL WATERSHEDDING
        # -----------------------------------------------------------------
        else:
            if src_img is None:
                return None, src_desc, [], [], [], pd.DataFrame()

            smooth_sig = self.spin_smooth_sigma.value()
            work_img = ndimage.gaussian_filter(src_img, sigma=smooth_sig) if smooth_sig > 0 else src_img.copy()

            if method.startswith("Multi-Otsu"):
                thresholds = compute_multiotsu_thresholds(work_img, classes=self.spin_multiotsu_classes.value())
                thresh_val = float(thresholds[-1])
            else:
                thresh_val = compute_otsu_threshold(work_img)

            binary_mask = work_img > thresh_val
            object_masks = segment_binary_mask(
                binary_mask,
                use_watershed=self.chk_watershed.isChecked(),
                min_peak_dist=self.spin_ws_dist.value(),
                min_area_px=self.spin_min_area.value(),
                max_area_px=self.spin_max_area.value(),
            )

            for f_idx, obj_m in enumerate(object_masks, 1):
                ys, xs = np.where(obj_m)
                weights = np.maximum(src_img[ys, xs] - np.percentile(src_img, 10), 1e-6)
                xc = float(np.sum(xs * weights) / np.sum(weights))
                yc = float(np.sum(ys * weights) / np.sum(weights))
                area = int(np.sum(obj_m))
                equiv_diam_px = float(2.0 * np.sqrt(area / np.pi))
                raw_records.append({
                    'focus_id': f_idx,
                    'centroid_x_px': xc,
                    'centroid_y_px': yc,
                    'sigma_px': equiv_diam_px / 2.355,
                    'equiv_diameter_px': equiv_diam_px,
                    'area_px': area,
                    'threshold_used': thresh_val,
                })

        # Merge masks if they overlap by > 50%, otherwise keep separate
        object_masks, raw_records = self._merge_overlapping_masks(
            src_img=src_img,
            object_masks=object_masks,
            raw_records=raw_records,
            overlap_threshold=0.50,
        )

        # Recompute final mask geometry after overlap merging (also handles merged ellipses).
        for obj_m, rec in zip(object_masks, raw_records):
            if method not in self.METHODS[5:] and not (method.startswith('PySTACHIO') and self.chk_ellipse_pystachio.isChecked()):
                continue
            area = int(np.sum(obj_m))
            rec['area_px'] = area
            rec['equiv_diameter_px'] = 2.0 * np.sqrt(area / np.pi) if area else 0.0
            if 'sigma_x_px' in rec and 'sigma_y_px' in rec and rec.get('n_merged_tracks', 1) > 1:
                rec['sigma_x_px'] = np.nan
                rec['sigma_y_px'] = np.nan
                rec['gaussian_R2'] = np.nan
        for obj_m, rec in zip(object_masks, raw_records):
            if 'aspect_ratio' not in rec or not np.isfinite(rec.get('aspect_ratio', np.nan)):
                ys, xs = np.where(obj_m)
                if len(xs) > 1:
                    covariance = np.cov(np.vstack((xs, ys)))
                    eig = np.maximum(np.linalg.eigvalsh(covariance), 0)
                    rec['aspect_ratio'] = float(np.sqrt(eig[-1] / eig[0])) if eig[0] > 1e-9 else np.nan
        # Transform masks to primary registration channel
        target_shape = None
        if register_chan != detect_chan:
            target_img, _ = self._load_field_channel_image(
                field_name, register_chan, "Full Video Average (*_avg.tif)", n_frames=1, start_frame=0
            )
            if target_img is not None:
                target_shape = target_img.shape

        registered_masks = self._transform_object_masks_between_channels(
            object_masks,
            src_channel=detect_chan,
            dst_channel=register_chan,
            field_name=field_name,
            target_shape=target_shape,
        )

        # Also transform masks to the other channel if two channels were analysed
        other_chan_masks = []
        if has_two_chans:
            other_shape = None
            if other_chan != detect_chan:
                other_img, _ = self._load_field_channel_image(
                    field_name, other_chan, "Full Video Average (*_avg.tif)", n_frames=1, start_frame=0
                )
                if other_img is not None:
                    other_shape = other_img.shape
            other_chan_masks = self._transform_object_masks_between_channels(
                object_masks,
                src_channel=detect_chan,
                dst_channel=other_chan,
                field_name=field_name,
                target_shape=other_shape,
            )

        # Quantify intensity, stoichiometry, and ALL-FILTERED track mobility per condensate
        bg_level = float(np.median(src_img)) if src_img is not None else 0.0
        summary_df = self._get_all_filtered_summary_df()

        def _map_tracks_to_masks(chan_name: str, mask_list: list) -> dict:
            mapping = {}
            if self.parent is None or self.parent.trajectories_df.empty or not mask_list or summary_df.empty:
                return mapping
            valid_tids = set(
                summary_df[
                    (summary_df['field'] == field_name)
                    & (summary_df['channel'] == chan_name)
                ]['global_track_id'].tolist()
            )
            if not valid_tids:
                return mapping

            f_trks = self.parent.trajectories_df[
                (self.parent.trajectories_df['field'] == field_name)
                & (self.parent.trajectories_df['channel'] == chan_name)
                & (self.parent.trajectories_df['global_track_id'].isin(valid_tids))
            ]
            if f_trks.empty:
                return mapping
            mh, mw = mask_list[0].shape
            for tid, trk in f_trks.groupby('global_track_id'):
                cols = np.rint(trk['x'].values).astype(int)
                rows = np.rint(trk['y'].values).astype(int)
                valid = (rows >= 0) & (rows < mh) & (cols >= 0) & (cols < mw)
                if not np.any(valid):
                    continue
                best_f = 0
                best_hits = 0
                for m_idx, reg_m in enumerate(mask_list, 1):
                    hits = int(np.sum(reg_m[rows[valid], cols[valid]]))
                    if hits > best_hits and (hits / len(rows)) >= 0.5:
                        best_hits = hits
                        best_f = m_idx
                if best_f > 0:
                    mapping[tid] = best_f
            return mapping

        track_to_focus_primary = _map_tracks_to_masks(register_chan, registered_masks)
        track_to_focus_other = _map_tracks_to_masks(other_chan, other_chan_masks) if has_two_chans else {}

        enriched_rows = []
        for idx_r, rec in enumerate(raw_records):
            obj_m = object_masks[idx_r]
            area_px = rec['area_px']
            equiv_diam_nm = rec['equiv_diameter_px'] * pixel_size_um * 1000.0

            if src_img is not None and np.any(obj_m):
                raw_sum = float(np.sum(src_img[obj_m]))
                bg_sub_sum = float(np.sum(np.maximum(src_img[obj_m] - bg_level, 0.0)))
                est_molecules = (bg_sub_sum / isingle_val) if isingle_val > 0 else np.nan
            else:
                raw_sum = np.nan
                bg_sub_sum = np.nan
                est_molecules = np.nan

            f_id = rec['focus_id']
            assigned_tids = [t for t, fid in track_to_focus_primary.items() if fid == f_id]
            n_tracks_in = len(assigned_tids)
            mean_d_in = np.nan
            if n_tracks_in > 0 and not summary_df.empty:
                sub_d = summary_df[summary_df['global_track_id'].isin(assigned_tids)]['D'].dropna()
                if not sub_d.empty:
                    mean_d_in = float(sub_d.mean())

            row = {
                'field': field_name,
                'detection_channel': detect_chan,
                'registered_channel': register_chan,
                'method': method,
                'focus_id': f_id,
                'source_track_ids': rec.get('source_track_ids', ''),
                'cell_id': rec.get('source_track_ids', '') if method.startswith('1D Gaussian Line-Profile') and str(rec.get('source_track_ids', '')).startswith('cell_') and ',' not in str(rec.get('source_track_ids', '')) else '',
                'merged': rec.get('merged', False),
                'n_merged_tracks': rec.get('n_merged_tracks', 1),
                'colocalized_other_track_ids': rec.get('colocalized_other_track_ids', ''),
                'centroid_x_px': rec['centroid_x_px'],
                'centroid_y_px': rec['centroid_y_px'],
                'sigma_px': rec.get('sigma_px', np.nan),
                'sigma_x_px': rec.get('sigma_x_px', np.nan),
                'sigma_y_px': rec.get('sigma_y_px', np.nan),
                'mask_diameter_x_px': rec.get('mask_diameter_x_px', np.nan),
                'mask_diameter_y_px': rec.get('mask_diameter_y_px', np.nan),
                'aspect_ratio': rec.get('aspect_ratio', np.nan),
                'equiv_diameter_px': rec['equiv_diameter_px'],
                'equiv_diameter_nm': equiv_diam_nm,
                'area_px': area_px,
                'integrated_intensity': raw_sum,
                'bg_subtracted_intensity': bg_sub_sum,
                'est_molecules': est_molecules,
                'n_tracks_inside': n_tracks_in,
                'mean_D_inside_um2_s': mean_d_in,
                'D_aggresome_um2_s': rec.get('D_aggresome_um2_s', np.nan),
                'gaussian_amp': rec.get('gaussian_amp', np.nan),
                'gaussian_baseline_C': rec.get('gaussian_baseline_C', np.nan),
                'gaussian_R2': rec.get('gaussian_R2', np.nan),
                'line_gaussian_amp': rec.get('line_gaussian_amp', np.nan),
                'line_gaussian_R2': rec.get('line_gaussian_R2', np.nan),
                'line_gaussian_sigma': rec.get('line_gaussian_sigma', np.nan),
                'gaussian_fit_success': rec.get('gaussian_fit_success', np.nan),
            }

            if has_two_chans:
                other_tids = [t for t, fid in track_to_focus_other.items() if fid == f_id]
                n_other_in = len(other_tids)
                mean_d_other = np.nan
                if n_other_in > 0 and not summary_df.empty:
                    sub_d_o = summary_df[summary_df['global_track_id'].isin(other_tids)]['D'].dropna()
                    if not sub_d_o.empty:
                        mean_d_other = float(sub_d_o.mean())
                row['other_channel'] = other_chan
                row['n_tracks_inside_other_channel'] = n_other_in
                row['mean_D_inside_other_channel_um2_s'] = mean_d_other

            enriched_rows.append(row)

        foci_df = pd.DataFrame(enriched_rows)
        return src_img, src_desc, object_masks, registered_masks, other_chan_masks, foci_df

    # =====================================================================
    # MASK SAVING & REGISTRATION INTO RESULTS VIEWER
    # =====================================================================

    def _save_foci_centres_for_field(self, field_name: str, foci_df: pd.DataFrame, detected_masks: list = None):
        """Save per-field centres in detection-channel coordinates alongside mask stacks."""
        out_dir = self._get_field_results_dir(field_name)
        if not out_dir:
            return ""
        columns = [
            'field', 'focus_id', 'cell_id', 'detection_channel', 'registered_channel',
            'method', 'centroid_x_px', 'centroid_y_px', 'gaussian_fit_success',
            'gaussian_R2', 'sigma_x_px', 'sigma_y_px', 'merged',
        ]
        data = foci_df.reindex(columns=columns).copy() if foci_df is not None else pd.DataFrame(columns=columns)
        data.to_csv(os.path.join(out_dir, 'foci_centres.csv'), index=False)
        #print(f'[FOCI DEBUG] field={field_name} dir={out_dir} CSV rows={len(data)} detection_channels={data["detection_channel"].value_counts(dropna=False).to_dict()} first_centres={data[["focus_id", "cell_id", "centroid_x_px", "centroid_y_px"]].head(5).to_dict("records")}', flush=True)
        channel = self.combo_detect_channel.currentText()
        code = 'R' if channel == 'Right Channel (R)' else 'L'
        stack_path = os.path.join(out_dir, f'foci_detection_stack_{code}.tif')
        if detected_masks:
            channel = self.combo_detect_channel.currentText()
            code = 'R' if channel == 'Right Channel (R)' else 'L'
            stack = np.stack([m.astype(np.uint8) * 255 for m in detected_masks], axis=0)
            self._save_tiff_array(stack_path, stack)
            #print(f'[FOCI DEBUG] saved stack={stack_path} shape={stack.shape} masks={len(detected_masks)}', flush=True)
        elif detected_masks is not None and os.path.exists(stack_path):
            os.remove(stack_path)
        return os.path.join(out_dir, 'foci_centres.csv')
    # =====================================================================
    # MULTI-FORMAT FOCI MASK EXPORT (BINARY, MULTICOLOUR, STACK, OVERLAY)
    # =====================================================================

    @staticmethod
    def _resize_bool_mask(mask: np.ndarray, target_shape: tuple) -> np.ndarray:
        """Resizes a 2D boolean mask to `target_shape` (H, W) using nearest-neighbor interpolation."""
        h, w = target_shape
        mb = np.asarray(mask, dtype=bool)
        if mb.shape == (h, w):
            return mb
        if cv2 is not None:
            return cv2.resize(mb.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        pil_m = Image.fromarray(mb.astype(np.uint8) * 255).resize((w, h), resample=Image.NEAREST)
        return np.array(pil_m) > 0

    @staticmethod
    def _save_tiff_array(filepath: str, arr: np.ndarray, is_rgb: bool = False):
        """Writes an ImageJ-compatible TIFF via `tifffile` (falling back to Pillow if needed)."""
        if tifffile is not None:
            tifffile.imwrite(filepath, arr, imagej=True)
            return
        if arr.ndim == 3 and not is_rgb:
            frames = [Image.fromarray(arr[i]) for i in range(arr.shape[0])]
            frames[0].save(filepath, save_all=True, append_images=frames[1:])
        else:
            Image.fromarray(arr).save(filepath)

    @staticmethod
    def _draw_mask_contours(rgb_img: np.ndarray, mask_2d: np.ndarray, color_rgb: tuple):
        """Draws 1px contours of `mask_2d` onto `rgb_img` in-place."""
        m_uint8 = mask_2d.astype(np.uint8) * 255
        if cv2 is not None:
            contours, _ = cv2.findContours(m_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb_img, contours, -1, color_rgb, thickness=1, lineType=cv2.LINE_AA)
        else:
            eroded = ndimage.binary_erosion(mask_2d, border_value=0)
            outline = mask_2d & (~eroded)
            rgb_img[outline] = color_rgb

    def _get_field_results_dir(self, field_name: str) -> str:
        """Resolves the field's results directory (<Sample>/<Field>/results), creating it if needed."""
        if self.parent and hasattr(self.parent, "get_search_dirs_for_field"):
            search_dirs = self.parent.get_search_dirs_for_field(field_name)
            for d in search_dirs:
                if os.path.basename(os.path.normpath(d)) == "results":
                    os.makedirs(d, exist_ok=True)
                    return d
            if search_dirs:
                os.makedirs(search_dirs[0], exist_ok=True)
                return search_dirs[0]

        if self.parent and field_name in getattr(self.parent, "field_dirs_map", {}):
            info = self.parent.field_dirs_map[field_name]
            sample_dir = info.get("sample_dir", "") if isinstance(info, dict) else os.path.dirname(info)
            if sample_dir:
                res_dir = os.path.join(sample_dir, field_name, "results")
                os.makedirs(res_dir, exist_ok=True)
                return res_dir

        return ""

    def _get_frame_average_for_channel(self, field_name: str, channel_name: str):
        """Computes the frame average for `channel_name` over [start_frame : start_frame + early_frames],
        falling back to pre-saved *_avg.tif or the active source image."""
        img, _ = self._load_field_channel_image(
            field_name,
            channel_name,
            "First N Frames Average",
            n_frames=int(self.spin_early_frames.value()),
            start_frame=int(self.spin_start_frame_offset.value()),
        )
        if img is not None:
            return np.asarray(img, dtype=np.float64)

        if field_name == self.current_field and self.last_source_image is not None:
            return np.asarray(self.last_source_image, dtype=np.float64)

        return None

    def _get_cell_masks_for_channel(
        self, field_name: str, target_channel: str, target_shape: tuple
    ) -> list:
        """Retrieves individual 2D boolean cell masks aligned to `target_channel`."""
        self._sync_and_cache_cell_masks()

        cell_masks = []
        mask_channel = (
            self.parent.combo_mask_channel.currentText()
            if (self.parent is not None and hasattr(self.parent, "combo_mask_channel"))
            else target_channel
        )

        # 1. Check cached / sidebar-loaded non-foci cell masks
        for cache_dict in (self._cell_masks_cache, getattr(self.parent, "field_masks", {})):
            info = cache_dict.get(field_name) if isinstance(cache_dict, dict) else None
            if info and info.get("object_masks"):
                fname = str(info.get("filename", "")).lower()
                if not fname.startswith("foci_"):
                    cell_masks = [np.asarray(m, dtype=bool) for m in info["object_masks"]]
                    break

        if not cell_masks:
            for g_info in (self._global_cell_mask_cache, getattr(self.parent, "global_mask", None)):
                if isinstance(g_info, dict) and g_info.get("object_masks"):
                    fname = str(g_info.get("filename", "")).lower()
                    if not fname.startswith("foci_"):
                        cell_masks = [np.asarray(m, dtype=bool) for m in g_info["object_masks"]]
                        break

        # 2. Otherwise search preprocess.py cell mask outputs in the field directories
        if not cell_masks and self.parent and hasattr(self.parent, "get_search_dirs_for_field"):
            chan_code = "R" if target_channel == "Right Channel (R)" else "L"
            search_dirs = self.parent.get_search_dirs_for_field(field_name)
            candidates = [
                f"all_fits_mask_{chan_code}.tif",
                f"mask_stack_{chan_code}.tif",
                f"all_cells_mask_{chan_code}.tif",
                "fits_stack.tif",
                "all_fits_mask.tif",
                "mask_stack.tif",
                "all_cells_mask.tif",
            ]
            for s_dir in search_dirs:
                for cand in candidates:
                    fpath = os.path.join(s_dir, cand)
                    if os.path.exists(fpath) and hasattr(self.parent, "_load_tif_mask_objects"):
                        try:
                            objs, _ = self.parent._load_tif_mask_objects(fpath)
                            if objs:
                                cell_masks = [np.asarray(m, dtype=bool) for m in objs]
                                mask_channel = target_channel
                                break
                        except Exception as e:
                            print(f"[FociTracker] Warning loading cell mask {fpath}: {e}", flush=True)
                if cell_masks:
                    break

        if not cell_masks:
            return []

        # 3. Transform cell masks into target_channel space if segmented on the opposite channel
        if mask_channel != target_channel:
            cell_masks = self._transform_object_masks_between_channels(
                cell_masks,
                src_channel=mask_channel,
                dst_channel=target_channel,
                field_name=field_name,
                target_shape=target_shape,
            )

        return [self._resize_bool_mask(m, target_shape) for m in cell_masks]

    def _write_foci_mask_bundle(
        self,
        foci_masks: list,
        frame_avg,
        cell_masks: list,
        out_dir: str,
        chan_suffix: str = "",
    ) -> list:
        """Writes:
        1. Binary TIFF ({out_dir}/foci_mask{chan_suffix}.tif)
        2. Multicolour labeled TIFF ({out_dir}/foci_mask{chan_suffix}_colored.tif)
        3. Binary mask stack ({out_dir}/foci_mask_stack{chan_suffix}.tif)
        4. Overlay with purple foci outlines + cell masks on frame average
           ({out_dir}/foci_overlay{chan_suffix}.png and .tif)
        """
        os.makedirs(out_dir, exist_ok=True)

        if frame_avg is not None:
            h, w = frame_avg.shape[:2]
        elif foci_masks:
            h, w = foci_masks[0].shape[:2]
        elif cell_masks:
            h, w = cell_masks[0].shape[:2]
        else:
            return []

        norm_foci = []
        for m in foci_masks:
            mb = self._resize_bool_mask(m, (h, w))
            if np.any(mb):
                norm_foci.append(mb)

        # 1. Binary TIFF (2D uint16 0 / 255, matching preprocess.py)
        if norm_foci:
            binary_2d = np.any(norm_foci, axis=0).astype(np.uint16) * 255
        else:
            binary_2d = np.zeros((h, w), dtype=np.uint16)
        bin_path = os.path.join(out_dir, f"foci_mask{chan_suffix}.tif")
        self._save_tiff_array(bin_path, binary_2d, is_rgb=False)

        # 2. Multicolour TIFF (distinct RGB color per focus, matching preprocess.py)
        labeled = np.zeros((h, w), dtype=np.int32)
        for idx, m in enumerate(norm_foci, start=1):
            labeled[m] = idx

        rng = np.random.RandomState(42)
        colors = rng.randint(60, 256, size=(len(norm_foci) + 1, 3), dtype=np.uint8)
        colors[0] = [0, 0, 0]
        colored_rgb = colors[labeled]
        col_path = os.path.join(out_dir, f"foci_mask{chan_suffix}_colored.tif")
        self._save_tiff_array(col_path, colored_rgb, is_rgb=True)

        # 3. Binary Mask Stack (N_foci, H, W) uint8 (0 / 255)
        if norm_foci:
            stack_arr = np.stack([m.astype(np.uint8) * 255 for m in norm_foci], axis=0)
        else:
            stack_arr = np.zeros((1, h, w), dtype=np.uint8)
        stack_path = os.path.join(out_dir, f"foci_mask_stack{chan_suffix}.tif")
        self._save_tiff_array(stack_path, stack_arr, is_rgb=False)

        # 4. Overlay: frame average + translucent/outlined cell mask + purple foci contours
        if frame_avg is not None:
            f_img = frame_avg.astype(np.float32)
            vmin, vmax = float(np.percentile(f_img, 1)), float(np.percentile(f_img, 99.5))
            if vmax <= vmin:
                vmax = float(np.max(f_img)) if float(np.max(f_img)) > vmin else vmin + 1.0
            bg_norm = np.clip((f_img - vmin) / (vmax - vmin) * 255.0, 0, 255).astype(np.uint8)
        else:
            bg_norm = np.zeros((h, w), dtype=np.uint8)

        overlay_rgb = np.dstack([bg_norm, bg_norm, bg_norm])

        # Overlay cell mask (subtle cyan tint + 1px cyan outline)
        if cell_masks:
            cell_union = np.any(cell_masks, axis=0)
            if np.any(cell_union):
                cyan_tint = np.array([0.0, 220.0, 255.0], dtype=np.float32)
                alpha = 0.18
                blended = (
                    (1.0 - alpha) * overlay_rgb[cell_union].astype(np.float32)
                    + alpha * cyan_tint
                )
                overlay_rgb[cell_union] = np.clip(blended, 0, 255).astype(np.uint8)

            for c_mask in cell_masks:
                self._draw_mask_contours(overlay_rgb, c_mask, (0, 255, 255))

        # Overlay foci masks with purple lines (RGB = 180, 0, 255)
        for f_mask in norm_foci:
            self._draw_mask_contours(overlay_rgb, f_mask, (180, 0, 255))

        overlay_png_path = os.path.join(out_dir, f"foci_overlay{chan_suffix}.png")
        overlay_tif_path = os.path.join(out_dir, f"foci_overlay{chan_suffix}.tif")
        Image.fromarray(overlay_rgb).save(overlay_png_path)
        self._save_tiff_array(overlay_tif_path, overlay_rgb, is_rgb=True)

        return [bin_path, col_path, stack_path, overlay_png_path, overlay_tif_path]

    def _save_detected_mask_bundles(self, field_name, registered_masks, other_masks):
        out_dir = self._get_field_results_dir(field_name)
        if not out_dir:
            return []
        primary_chan = self._get_effective_register_channel()
        other_chan = self._get_other_channel(primary_chan)
        primary_code = "R" if primary_chan == "Right Channel (R)" else "L"
        other_code = "R" if other_chan == "Right Channel (R)" else "L"
        saved = []
        for chan, code, masks in ((primary_chan, primary_code, registered_masks),
                                  (other_chan, other_code, other_masks)):
            if chan == other_chan and not self._has_two_channels():
                continue
            img = self._get_frame_average_for_channel(field_name, chan)
            shape = img.shape[:2] if img is not None else (masks[0].shape if masks else None)
            if shape is None:
                continue
            cells = self._get_cell_masks_for_channel(field_name, chan, shape)
            saved.extend(self._write_foci_mask_bundle(masks, img, cells, out_dir, chan_suffix=f"_{code}"))
            if chan == primary_chan:
                saved.extend(self._write_foci_mask_bundle(masks, img, cells, out_dir, chan_suffix=""))
        return saved

    def save_foci_masks(self):
        """Saves binary TIFF, multicolour TIFF, binary mask stack, and purple-outline
        frame-average overlay (with cell masks) when 'Save Foci Masks' is clicked."""
        primary_chan = self._get_effective_register_channel()
        other_chan = self._get_other_channel(primary_chan)
        primary_code = "R" if primary_chan == "Right Channel (R)" else "L"
        other_code = "R" if other_chan == "Right Channel (R)" else "L"

        # Auto-run detection on current field if nothing is cached yet
        if not self.batch_primary_masks and not self.last_registered_masks and not self.last_detected_masks:
            if self.combo_field.currentText():
                self.run_detection_current_field()

        # Decide whether to save all batch-processed fields or only the active field
        fields_to_save = {}
        if self.batch_primary_masks:
            save_all_batch = True
            if len(self.batch_primary_masks) > 1 and self.current_field in self.batch_primary_masks:
                reply = QMessageBox.question(
                    self,
                    "Save Foci Masks",
                    f"Batch foci masks are available for {len(self.batch_primary_masks)} fields.\n\n"
                    f"Click 'Yes' to save masks for ALL {len(self.batch_primary_masks)} fields, "
                    f"or 'No' to save only '{self.current_field}'.",
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No
                    | QMessageBox.StandardButton.Cancel,
                )
                if reply == QMessageBox.StandardButton.Cancel:
                    return
                save_all_batch = (reply == QMessageBox.StandardButton.Yes)

            if save_all_batch:
                for fld, p_masks in self.batch_primary_masks.items():
                    fields_to_save[fld] = {
                        primary_chan: p_masks,
                        other_chan: self.batch_other_masks.get(fld, []),
                    }
            else:
                fields_to_save[self.current_field] = {
                    primary_chan: self.batch_primary_masks.get(self.current_field, []),
                    other_chan: self.batch_other_masks.get(self.current_field, []),
                }
        elif self.current_field:
            p_masks = self.last_registered_masks if self.last_registered_masks else self.last_detected_masks
            if p_masks:
                fields_to_save[self.current_field] = {
                    primary_chan: p_masks,
                    other_chan: self.last_other_channel_masks,
                }

        if not fields_to_save:
            QMessageBox.warning(
                self,
                "No Foci Masks",
                "No detected foci masks are available to save. "
                "Run 'Detect Foci' first.",
            )
            return

        fallback_dir = ""
        saved_files_total = []

        for fld, ch_map in fields_to_save.items():
            out_dir = self._get_field_results_dir(fld)
            if not out_dir:
                if not fallback_dir:
                    fallback_dir = QFileDialog.getExistingDirectory(
                        self, "Select Output Directory for Foci Masks", "."
                    )
                    if not fallback_dir:
                        return
                out_dir = os.path.join(fallback_dir, fld)

            # Save primary channel (both channel-suffixed and canonical unsuffixed filenames)
            p_masks = ch_map.get(primary_chan, [])
            p_avg = self._get_frame_average_for_channel(fld, primary_chan)
            p_ref_shape = (
                p_avg.shape[:2]
                if p_avg is not None
                else (p_masks[0].shape[:2] if p_masks else (256, 256))
            )
            p_cells = self._get_cell_masks_for_channel(fld, primary_chan, p_ref_shape)

            saved_files_total.extend(
                self._write_foci_mask_bundle(p_masks, p_avg, p_cells, out_dir, chan_suffix=f"_{primary_code}")
            )
            saved_files_total.extend(
                self._write_foci_mask_bundle(p_masks, p_avg, p_cells, out_dir, chan_suffix="")
            )

            # Save opposite channel when 2-channel registration masks exist
            o_masks = ch_map.get(other_chan, [])
            if o_masks:
                o_avg = self._get_frame_average_for_channel(fld, other_chan)
                o_ref_shape = (
                    o_avg.shape[:2] if o_avg is not None else o_masks[0].shape[:2]
                )
                o_cells = self._get_cell_masks_for_channel(fld, other_chan, o_ref_shape)
                saved_files_total.extend(
                    self._write_foci_mask_bundle(o_masks, o_avg, o_cells, out_dir, chan_suffix=f"_{other_code}")
                )

        self.lbl_status.setText(
            f"<b>Saved Foci Masks:</b> {len(fields_to_save)} field(s) ({len(saved_files_total)} files)"
        )
        QMessageBox.information(
            self,
            "Foci Masks Saved",
            f"Saved foci mask bundles for <b>{len(fields_to_save)}</b> field(s) to their results directories:<br><br>"
            "• <code>foci_mask[_L/_R].tif</code> (Binary TIFF)<br>"
            "• <code>foci_mask[_L/_R]_colored.tif</code> (Multicolour TIFF)<br>"
            "• <code>foci_mask_stack[_L/_R].tif</code> (Binary Mask Stack)<br>"
            "• <code>foci_overlay[_L/_R].png / .tif</code> (Frame average + cyan cell mask + purple foci outlines)",
        )

    # =====================================================================
    # BUTTON HANDLERS
    # =====================================================================

    def run_detection_current_field(self):
        field_name = self.combo_field.currentText()
        if not field_name:
            QMessageBox.warning(self, "No Field", "Please select a field first.")
            return

        src_img, src_desc, det_masks, reg_masks, other_masks, foci_df = self.detect_foci_for_field(field_name)
        self.current_field = field_name
        self.last_source_image = src_img
        self.last_source_desc = src_desc
        self.last_detected_masks = det_masks
        self.last_registered_masks = reg_masks
        self.last_other_channel_masks = other_masks
        self.last_foci_df = foci_df
        self._save_foci_centres_for_field(field_name, foci_df, det_masks)
        self._save_detected_mask_bundles(field_name, reg_masks, other_masks)
        self.batch_foci_df = pd.DataFrame()
        self.batch_primary_masks = {}
        self.batch_other_masks = {}
        self.batch_intensity_values = []
        self.batch_field_counts = {}

        detect_chan = self.combo_detect_channel.currentText()
        register_chan = self._get_effective_register_channel()
        n_foci = len(det_masks)
        n_reg = len(reg_masks)

        merge_note = ""
        if not foci_df.empty and 'n_merged_tracks' in foci_df.columns:
            total_src = int(foci_df['n_merged_tracks'].sum())
            if total_src > n_foci:
                merge_note = f" (merged from {total_src} colocalized/overlapping items)"

        status_html = (
            f"<b>Field:</b> {field_name}<br>"
            f"<b>Source:</b> {src_desc}<br>"
            f"<b>Detected ({detect_chan}):</b> {n_foci} foci{merge_note}<br>"
            f"<b>Registered ({register_chan}):</b> {n_reg} foci"
        )
        if self._has_two_channels():
            other_chan = self._get_other_channel(register_chan)
            status_html += f"<br><b>Other Channel ({other_chan}):</b> {len(other_masks)} foci"
        if self.last_cell_mask_status:
            status_html += f"<br><b>Cell Mask Filter (Early Tracks):</b> {self.last_cell_mask_status}"
        self.lbl_status.setText(status_html)
        self.plot()

    def batch_detect_and_register_all_fields(self):
        if self.parent is None:
            return

        fields = [self.combo_field.itemText(i) for i in range(self.combo_field.count())]
        if not fields:
            QMessageBox.warning(self, "No Fields", "No fields available to process.")
            return

        # Cache existing cell masks for analysis without changing the active filter
        self._sync_and_cache_cell_masks()

        register_chan = self._get_effective_register_channel()

        progress = QProgressDialog("Detecting and saving foci masks...", "Cancel", 0, len(fields), self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setValue(0)

        all_dfs = []
        primary_masks_map = {}
        other_masks_map = {}
        total_foci = 0
        batch_intensity_values = []
        batch_field_counts = {}
        current_f = self.combo_field.currentText()

        for idx, fld in enumerate(fields):
            if progress.wasCanceled():
                break
            progress.setLabelText(f"Processing field {idx + 1}/{len(fields)}: {fld}...")
            progress.setValue(idx)
            QApplication.processEvents()

            src_img, src_desc, det_masks, reg_masks, other_masks, f_df = self.detect_foci_for_field(fld)
            self._save_detected_mask_bundles(fld, reg_masks, other_masks)
            self._save_foci_centres_for_field(fld, f_df, det_masks)
            primary_masks_map[fld] = reg_masks
            other_masks_map[fld] = other_masks
            total_foci += len(det_masks)
            batch_field_counts[fld] = len(det_masks)
            if src_img is not None:
                image = np.asarray(src_img, dtype=np.float64)
                valid = np.isfinite(image)
                compatible = [m for m in det_masks if m.shape == image.shape]
                if compatible:
                    union = np.any(compatible, axis=0)
                    batch_intensity_values.append((image[union & valid], image[(~union) & valid]))
            if not f_df.empty:
                all_dfs.append(f_df)

            if fld == current_f:
                self.last_source_image = src_img
                self.last_source_desc = src_desc
                self.last_detected_masks = det_masks
                self.last_registered_masks = reg_masks
                self.last_other_channel_masks = other_masks
                self.last_foci_df = f_df

        progress.setValue(len(fields))
        self.batch_foci_df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
        self.batch_primary_masks = primary_masks_map
        self.batch_other_masks = other_masks_map

        self.batch_intensity_values = batch_intensity_values
        self.batch_field_counts = batch_field_counts
        self.lbl_status.setText(
            f"<b>Batch Complete:</b> {len(fields)} field(s)<br>"
            f"<b>Target Channel:</b> {register_chan}<br>"
            f"<b>Total Foci Detected:</b> {total_foci}"
        )
        self.plot()
        self.combo_plot_view.setCurrentText("Statistics Plots")

    def export_foci_table(self):
        df_to_save = self.batch_foci_df if not self.batch_foci_df.empty else self.last_foci_df
        if df_to_save.empty:
            QMessageBox.warning(self, "No Foci Data", "Run foci detection first before exporting.")
            return

        default_dir = self.parent.root_dir if (self.parent and self.parent.root_dir) else "."
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Export Foci Summary Table",
            os.path.join(default_dir, "foci_tracker_summary.tsv"),
            "TSV Files (*.tsv);;CSV Files (*.csv);;All Files (*)",
        )
        if not filepath:
            return

        sep = "," if filepath.lower().endswith(".csv") else "\t"
        df_to_save.to_csv(filepath, sep=sep, index=False)
        QMessageBox.information(self, "Export Complete", f"Saved {len(df_to_save)} foci rows to:\n{filepath}")

    # =====================================================================
    # HELPER TO RENDER CHANNEL OVERLAY (MASK CONTOURS + FILTERED TRACKS)
    # =====================================================================

    def _plot_channel_mask_and_tracks(
        self,
        ax,
        field_name: str,
        channel_name: str,
        mask_list: list,
        title_prefix: str,
        filtered_summary_df: pd.DataFrame,
    ):
        """Renders channel average image, registered foci mask contours, and ALL-FILTERED
        trajectories partitioned into Inside Foci vs Outside Foci."""
        reg_img, _ = self._load_field_channel_image(
            field_name, channel_name, "Full Video Average (*_avg.tif)", n_frames=1, start_frame=0
        ) if field_name else (None, "")

        if reg_img is not None:
            rvmin, rvmax = np.percentile(reg_img, [1, 99.5])
            if rvmax <= rvmin:
                rvmax = rvmin + 1.0
            ax.imshow(reg_img, cmap='gray', origin='upper', vmin=rvmin, vmax=rvmax)
        elif self.last_source_image is not None:
            ax.imshow(np.zeros_like(self.last_source_image), cmap='gray', origin='upper')

        for m in mask_list:
            ax.contour(m.astype(float), levels=[0.5], colors='#ff4081', linewidths=1.5)

        if (
            self.parent is not None
            and not self.parent.trajectories_df.empty
            and field_name
            and filtered_summary_df is not None
            and not filtered_summary_df.empty
        ):
            valid_tids = set(
                filtered_summary_df[
                    (filtered_summary_df['field'] == field_name)
                    & (filtered_summary_df['channel'] == channel_name)
                ]['global_track_id'].tolist()
            )
            f_trks = self.parent.trajectories_df[
                (self.parent.trajectories_df['field'] == field_name)
                & (self.parent.trajectories_df['channel'] == channel_name)
                & (self.parent.trajectories_df['global_track_id'].isin(valid_tids))
            ]
            union_reg = np.any(mask_list, axis=0) if mask_list else None
            mh, mw = union_reg.shape if union_reg is not None else (0, 0)

            plotted_in = False
            plotted_out = False
            for _, trk in f_trks.groupby('global_track_id'):
                if len(trk) < 2:
                    continue
                trk_s = trk.sort_values('frame')
                tx = trk_s['x'].values
                ty = trk_s['y'].values
                inside = False
                if union_reg is not None:
                    cols = np.rint(tx).astype(int)
                    rows = np.rint(ty).astype(int)
                    valid = (rows >= 0) & (rows < mh) & (cols >= 0) & (cols < mw)
                    if np.any(valid):
                        inside = bool((np.sum(union_reg[rows[valid], cols[valid]]) / len(rows)) >= 0.5)
                if inside:
                    ax.plot(
                        tx, ty, color='#00e676', linewidth=1.1, alpha=0.88,
                        label="Inside Foci" if not plotted_in else None
                    )
                    plotted_in = True
                else:
                    ax.plot(
                        tx, ty, color='#40c4ff', linewidth=0.75, alpha=0.45,
                        label="Outside Foci" if not plotted_out else None
                    )
                    plotted_out = True
            if plotted_in or plotted_out:
                ax.legend(loc='upper right', fontsize=7)

        ax.set_title(
            f"{title_prefix} [{channel_name}] — {len(mask_list)} Object(s)",
            fontsize=9,
        )
        ax.set_xlabel("X (px)", fontsize=8)
        ax.set_ylabel("Y (px)", fontsize=8)

    # =====================================================================
    # MULTI-PANEL DIAGNOSTIC & QUANTITATIVE PLOTTING (2x2 OR 3x2)
    # =====================================================================

    def plot(self, summary_df=None):
        fig = self.canvas.fig
        fig.clf()

        if not self.current_field and self.combo_field.count() > 0:
            self.current_field = self.combo_field.currentText()

        field_name = self.current_field
        detect_chan = self.combo_detect_channel.currentText()
        register_chan = self._get_effective_register_channel()
        has_two_chans = self._has_two_channels()
        other_chan = self._get_other_channel(register_chan)

        # Lazy-load preview image if detection has not been run yet for this field
        if self.last_source_image is None and field_name:
            img, desc = self._load_field_channel_image(
                field_name,
                detect_chan,
                self.combo_image_source.currentText(),
                n_frames=self.spin_early_frames.value(),
                start_frame=self.spin_start_frame_offset.value(),
            )
            self.last_source_image = img
            self.last_source_desc = desc

        # Fetch tracks passing ALL Track Filtering criteria (length, SNR, precision,
        # D bounds, stoichiometry/iSingle, and cell mask filter) for overlays & boxplots
        full_summary_df = self._get_all_filtered_summary_df()

        n_rows = 3 if has_two_chans else 2
        self.canvas.setMinimumHeight(880 if has_two_chans else 580)

        ax1 = fig.add_subplot(n_rows, 2, 1)
        ax2 = fig.add_subplot(n_rows, 2, 2)
        ax3 = fig.add_subplot(n_rows, 2, 3)
        ax4 = fig.add_subplot(n_rows, 2, 4)

        # -----------------------------------------------------------------
        # PANEL 1: Detection Channel Image + Detected Foci Contours
        # -----------------------------------------------------------------
        if self.last_source_image is not None:
            vmin, vmax = np.percentile(self.last_source_image, [1, 99.5])
            if vmax <= vmin:
                vmax = vmin + 1.0
            ax1.imshow(self.last_source_image, cmap='gray', origin='upper', vmin=vmin, vmax=vmax)
            merged_counts = {}
            if not self.last_foci_df.empty and 'n_merged_tracks' in self.last_foci_df.columns:
                for _, frow in self.last_foci_df.iterrows():
                    merged_counts[int(frow['focus_id'])] = int(frow['n_merged_tracks'])

            for idx_m, m in enumerate(self.last_detected_masks, 1):
                n_m = merged_counts.get(idx_m, 1)
                contour_col = '#ffea00' if n_m > 1 else '#00e5ff'
                lbl_txt = f"#{idx_m} (×{n_m})" if n_m > 1 else f"#{idx_m}"
                ax1.contour(m.astype(float), levels=[0.5], colors=contour_col, linewidths=1.4)
                ys, xs = np.where(m)
                if xs.size > 0:
                    ax1.text(
                        float(np.mean(xs)), float(np.min(ys)) - 1.5, lbl_txt,
                        color=contour_col, fontsize=7, fontweight='bold', ha='center'
                    )
            ax1.set_title(
                f"Detection [{detect_chan}] — {len(self.last_detected_masks)} Foci\n{self.last_source_desc}",
                fontsize=9,
            )
        else:
            ax1.text(0.5, 0.5, "No TIFF image loaded for preview", ha='center', va='center', transform=ax1.transAxes)
            ax1.set_title(f"Detection [{detect_chan}]", fontsize=9)
        ax1.set_xlabel("X (px)", fontsize=8)
        ax1.set_ylabel("Y (px)", fontsize=8)

        # -----------------------------------------------------------------
        # PANEL 2: Primary Registered Mask & All-Filtered Tracks Overlay
        # -----------------------------------------------------------------
        self._plot_channel_mask_and_tracks(
            ax2,
            field_name,
            register_chan,
            self.last_registered_masks,
            "Registered Mask",
            filtered_summary_df=full_summary_df,
        )

        # -----------------------------------------------------------------
        # PANEL 3: Primary Channel Diffusion Coeff Inside vs Outside Foci
        # -----------------------------------------------------------------
        d_in, d_out = self._partition_channel_diffusion(
            full_summary_df,
            channel_name=register_chan,
            field_name=field_name,
            single_field_masks=self.last_registered_masks,
            batch_masks_by_field=self.batch_primary_masks,
        )

        d_groups = []
        d_labels = []
        d_colors = []

        if d_in.size > 0:
            d_groups.append(d_in)
            d_labels.append(f"Inside Foci\n(n={len(d_in)})")
            d_colors.append('#00e676')
        if d_out.size > 0:
            d_groups.append(d_out)
            d_labels.append(f"Outside Foci\n(n={len(d_out)})")
            d_colors.append('#40c4ff')

        df_active = self.batch_foci_df if not self.batch_foci_df.empty else self.last_foci_df
        if not df_active.empty and 'D_aggresome_um2_s' in df_active.columns:
            d_agg_vals = df_active['D_aggresome_um2_s'].dropna().values
            if d_agg_vals.size > 0:
                d_groups.append(d_agg_vals)
                d_labels.append(f"Condensate Da\n(n={len(d_agg_vals)})")
                d_colors.append('#ffab40')

        if d_groups:
            _draw_colored_boxplot(ax3, d_groups, d_labels, d_colors)
            ax3.set_ylabel(r"Diffusion Coeff $D$ $[\mu\mathrm{m}^2/\mathrm{s}]$", fontsize=8)
            ax3.set_title(f"Mobility Partitioning [{register_chan}]", fontsize=9)
        else:
            ax3.text(
                0.5, 0.5,
                "Detect or register foci mask to compare\ninside vs outside track diffusion",
                ha='center', va='center', transform=ax3.transAxes, fontsize=8, color='#555'
            )
            ax3.set_title(f"Mobility Partitioning [{register_chan}]", fontsize=9)

        # -----------------------------------------------------------------
        # PANEL 4: Condensate Stoichiometry / Size Summary
        # -----------------------------------------------------------------
        if not df_active.empty and 'est_molecules' in df_active.columns and df_active['est_molecules'].notna().any():
            mols = df_active['est_molecules'].dropna().values
            mols = mols[mols > 0]
            if mols.size > 0:
                ax4.hist(mols, bins=min(20, max(5, len(mols))), color='#008080', alpha=0.75, edgecolor='black', linewidth=0.5)
                ax4.axvline(np.median(mols), color='#D81B60', linestyle='--', linewidth=1.4, label=f"Median: {np.median(mols):.1f}")
                ax4.set_xlabel("Estimated Molecules / Condensate (iSingle units)", fontsize=8)
                ax4.set_ylabel("Condensate Count", fontsize=8)
                ax4.set_title(f"Condensate Stoichiometry (N={len(mols)} foci)", fontsize=9)
                ax4.legend(loc='upper right', fontsize=7)
            else:
                ax4.text(0.5, 0.5, "No positive intensity foci", ha='center', va='center', transform=ax4.transAxes, fontsize=8)
        elif not df_active.empty and 'equiv_diameter_nm' in df_active.columns:
            diams = df_active['equiv_diameter_nm'].dropna().values
            ax4.hist(diams, bins=min(20, max(5, len(diams))), color='#008080', alpha=0.75, edgecolor='black', linewidth=0.5)
            ax4.set_xlabel("Equivalent Diameter (nm)", fontsize=8)
            ax4.set_ylabel("Condensate Count", fontsize=8)
            ax4.set_title(f"Condensate Size Distribution (N={len(diams)} foci)", fontsize=9)
        else:
            ax4.text(0.5, 0.5, "Run foci detection to view\ncondensate stoichiometry & size", ha='center', va='center', transform=ax4.transAxes, fontsize=8, color='#555')
            ax4.set_title("Condensate Properties", fontsize=9)

        # -----------------------------------------------------------------
        # PANELS 5 & 6 (ROW 3): OTHER CHANNEL MASK OVERLAY & D BOXPLOT
        # -----------------------------------------------------------------
        if has_two_chans:
            ax5 = fig.add_subplot(n_rows, 2, 5)
            ax6 = fig.add_subplot(n_rows, 2, 6)

            other_masks_cur = self.last_other_channel_masks
            if not other_masks_cur and self.last_detected_masks and field_name:
                other_masks_cur = self._transform_object_masks_between_channels(
                    self.last_detected_masks,
                    src_channel=detect_chan,
                    dst_channel=other_chan,
                    field_name=field_name,
                )

            self._plot_channel_mask_and_tracks(
                ax5,
                field_name,
                other_chan,
                other_masks_cur,
                "Other Channel Mask",
                filtered_summary_df=full_summary_df,
            )

            d_in_other, d_out_other = self._partition_channel_diffusion(
                full_summary_df,
                channel_name=other_chan,
                field_name=field_name,
                single_field_masks=other_masks_cur,
                batch_masks_by_field=self.batch_other_masks,
            )

            o_groups = []
            o_labels = []
            o_colors = []
            if d_in_other.size > 0:
                o_groups.append(d_in_other)
                o_labels.append(f"Inside Foci\n(n={len(d_in_other)})")
                o_colors.append('#00e676')
            if d_out_other.size > 0:
                o_groups.append(d_out_other)
                o_labels.append(f"Outside Foci\n(n={len(d_out_other)})")
                o_colors.append('#40c4ff')

            if o_groups:
                _draw_colored_boxplot(ax6, o_groups, o_labels, o_colors)
                ax6.set_ylabel(r"Diffusion Coeff $D$ $[\mu\mathrm{m}^2/\mathrm{s}]$", fontsize=8)
                ax6.set_title(f"Mobility Partitioning [{other_chan}]", fontsize=9)
            else:
                ax6.text(
                    0.5, 0.5,
                    f"Detect or register foci mask to compare\ninside vs outside diffusion in {other_chan}",
                    ha='center', va='center', transform=ax6.transAxes, fontsize=8, color='#555'
                )
                ax6.set_title(f"Mobility Partitioning [{other_chan}]", fontsize=9)

        fig.tight_layout(pad=1.4, h_pad=2.0, w_pad=1.8)
        self.canvas.draw()
        self._plot_shape_histograms()
        self._plot_pixel_intensity_histogram()
        self._plot_batch_mobility()
    def _plot_batch_mobility(self):
        fig = self.mobility_canvas.fig
        fig.clf()
        summary = self._get_all_filtered_summary_df()
        primary = self._get_effective_register_channel()
        channels = [primary] + ([self._get_other_channel(primary)] if self._has_two_channels() else [])
        for index, chan in enumerate(channels, 1):
            ax = fig.add_subplot(1, len(channels), index)
            masks = self.batch_primary_masks if chan == primary else self.batch_other_masks
            single = self.last_registered_masks if chan == primary else self.last_other_channel_masks
            d_in, d_out = self._partition_channel_diffusion(summary, chan, self.current_field, single, masks)
            groups, labels, colors = [], [], []
            for values, label, color in ((d_in, 'Inside', '#00e676'), (d_out, 'Outside', '#40c4ff')):
                if len(values):
                    groups.append(values)
                    labels.append(f'{label} (n={len(values)})')
                    colors.append(color)
            if groups:
                _draw_colored_boxplot(ax, groups, labels, colors)
            else:
                ax.text(0.5, 0.5, 'No diffusion measurements', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'Diffusion Inside / Outside [{chan}]', fontsize=9)
            ax.set_ylabel('D (µm²/s)', fontsize=8)
        fig.tight_layout(pad=1.2)
        self.mobility_canvas.draw()

    # =====================================================================
    # PIXEL INTENSITY HISTOGRAM (FULL IMAGE / INSIDE VS OUTSIDE FOCI)
    # =====================================================================
    def _plot_pixel_intensity_histogram(self):
        if not hasattr(self, 'intensity_canvas'):
            return
        fig = self.intensity_canvas.fig
        fig.clf()
        ax = fig.add_subplot(111)
        if self.batch_intensity_values:
            inside = np.concatenate([v[0] for v in self.batch_intensity_values if v[0].size]) if any(v[0].size for v in self.batch_intensity_values) else np.array([])
            outside = np.concatenate([v[1] for v in self.batch_intensity_values if v[1].size]) if any(v[1].size for v in self.batch_intensity_values) else np.array([])
            if inside.size or outside.size:
                edges = np.histogram_bin_edges(np.concatenate([inside, outside]), bins=50)
                if inside.size:
                    ax.hist(inside, bins=edges, density=True, color='#ff4081', alpha=0.55, label=f'Inside Foci (n={inside.size})')
                if outside.size:
                    ax.hist(outside, bins=edges, density=True, color='#40c4ff', alpha=0.55, label=f'Outside Foci (n={outside.size})')
                ax.legend(loc='upper right', fontsize=8)
            ax.set_title('Batch Pixel Intensity: Inside vs Outside Foci', fontsize=9)
            ax.set_xlabel('Pixel Intensity', fontsize=8)
            ax.set_ylabel('Probability Density', fontsize=8)
            fig.tight_layout(pad=1.2)
            self.intensity_canvas.draw()
            return
        img = self.last_source_image
        if img is None:
            ax.text(0.5, 0.5, 'No TIFF image loaded for pixel intensities',
                    ha='center', va='center', transform=ax.transAxes, fontsize=8)
            ax.set_title('Pixel Intensity Distribution', fontsize=9)
        else:
            img = np.asarray(img, dtype=np.float64)
            finite = np.isfinite(img)
            values = img[finite]
            if values.size:
                masks = [np.asarray(m, dtype=bool) for m in self.last_detected_masks
                         if np.shape(m) == img.shape]
                if masks:
                    inside = np.any(masks, axis=0) & finite
                    outside = (~np.any(masks, axis=0)) & finite
                    edges = np.histogram_bin_edges(values, bins=50)
                    if np.any(inside):
                        ax.hist(img[inside], bins=edges, density=True, color='#ff4081', alpha=0.55,
                                label=f'Inside Foci (n={np.count_nonzero(inside)})')
                    if np.any(outside):
                        ax.hist(img[outside], bins=edges, density=True, color='#40c4ff', alpha=0.55,
                                label=f'Outside Foci (n={np.count_nonzero(outside)})')
                    ax.set_title('Pixel Intensity Distribution: Inside vs Outside Foci', fontsize=9)
                    if np.any(inside) or np.any(outside):
                        ax.legend(loc='upper right', fontsize=8)
                else:
                    ax.hist(values, bins=50, density=True, color='#008080', alpha=0.75,
                            edgecolor='black', linewidth=0.5)
                    ax.set_title('Pixel Intensity Distribution (Full Image)', fontsize=9)
            else:
                ax.text(0.5, 0.5, 'No finite pixel intensities',
                        ha='center', va='center', transform=ax.transAxes, fontsize=8)
                ax.set_title('Pixel Intensity Distribution', fontsize=9)
        ax.set_xlabel('Pixel Intensity', fontsize=8)
        ax.set_ylabel('Probability Density', fontsize=8)
        fig.tight_layout(pad=1.2)
        self.intensity_canvas.draw()
    # =====================================================================
    # ADDITIONAL FOCI MASK SIZE / SHAPE HISTOGRAMS
    # =====================================================================
    def _plot_shape_histograms(self, *args):
        if not hasattr(self, 'shape_canvas'):
            return
        fig = self.shape_canvas.fig
        fig.clf()
        df = self.batch_foci_df if not self.batch_foci_df.empty else self.last_foci_df
        bins = self.spin_shape_bins.value() if hasattr(self, 'spin_shape_bins') else 15
        specs = [
            ('area_px', 'Mask Area (px²)', '#008080'),
            ('equiv_diameter_nm', 'Equivalent Mask Diameter (nm)', '#2e6da4'),
            ('aspect_ratio', 'Mask Aspect Ratio (Major / Minor)', '#a050a0'),
            ('sigma_x_px', 'Gaussian σx (px)', '#d88a20'),
            ('sigma_y_px', 'Gaussian σy (px)', '#4b9d56'),
            ('mask_diameter_x_px', 'Mask X Diameter (px)', '#4a78c2'),
              ('mask_diameter_y_px', 'Mask Y Diameter (px)', '#c25a78'),
              ('gaussian_R2', 'Gaussian R²', '#6a1b9a'),
        ]
        for idx, (column, title, color) in enumerate(specs, 1):
            ax = fig.add_subplot(3, 4, idx)
            if not df.empty and column in df.columns:
                vals = pd.to_numeric(df[column], errors='coerce').to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
            else:
                vals = np.array([])
            if vals.size:
                ax.hist(vals, bins=bins, color=color, alpha=0.75, edgecolor='black', linewidth=0.5)
                ax.axvline(np.median(vals), color='#D81B60', linestyle='--', linewidth=1.2)
            else:
                ax.text(0.5, 0.5, 'No measurements', ha='center', va='center', transform=ax.transAxes, fontsize=8)
            ax.set_title(title, fontsize=8)
            ax.set_ylabel('Foci Count', fontsize=8)
            ax.tick_params(labelsize=7)
        ax = fig.add_subplot(3, 4, 9)
        counts = list(self.batch_field_counts.values()) if self.batch_field_counts else ([len(self.last_detected_masks)] if self.last_detected_masks else [])
        if counts:
            ax.hist(counts, bins=min(bins, max(1, len(set(counts)))), color='#008080', alpha=0.75)
        ax.set_title('Condensates Per Field', fontsize=8)
        ax.set_ylabel('Field Count', fontsize=8)
        ax = fig.add_subplot(3, 4, 10)
        if not df.empty and 'merged' in df.columns:
            flags = df['merged'].fillna(False).astype(str).str.lower().isin(('true', '1'))
            ax.bar(['Unmerged', 'Merged'], [int((~flags).sum()), int(flags.sum())], color=['#2e6da4', '#a050a0'])
        ax.set_title('Mask Merging', fontsize=8)
        fig.tight_layout(pad=1.2, w_pad=1.0, h_pad=1.5)
        self.shape_canvas.draw()
