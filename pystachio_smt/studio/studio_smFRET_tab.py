# =========================================================================
# TAB 2: DEDICATED MANUAL smFRET ANALYSIS TAB
# =========================================================================

import os
import copy
import csv
import tempfile
from pathlib import Path
from types import SimpleNamespace
import glob
import traceback
import numpy as np
import tifffile as tf
import cv2
import matplotlib
from scipy.ndimage import gaussian_filter

# Backend selection belongs to the application, not this tab.
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.widgets import RectangleSelector

from PyQt6.QtWidgets import (QApplication, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QSlider, QLineEdit,
                             QLabel, QRadioButton, QGroupBox, QFileDialog, 
                             QButtonGroup, QGridLayout, QCheckBox,
                             QSpinBox, QComboBox, QProgressBar, QDoubleSpinBox,
                             QScrollArea, QSizePolicy, QLayout, QMessageBox)
from PyQt6.QtCore import Qt, QThread, pyqtSignal

import images
import spots
import parameters
import postprocessing
import trajectories
import tracking
from studio.studio_helpers import show_popup

MODULES_LOADED = True



# D: donor emission under donor excitation; F: acceptor emission under donor
# excitation; A: acceptor emission under acceptor excitation. Intensities must
# already be background-subtracted. Alpha = donor leakage F/D, gamma scales D.
# Beta=1 and direct excitation=0 are assumptions, not inferred calibrations.
def corrected_es(donor, acceptor, fret, alpha=0.0, gamma=1.0):
    """Return E_alpha_gamma and S_alpha_gamma; invalid totals are NaN.

    S is an ALEX intensity stoichiometry, not molecular copy number.
    Noise can give finite ratios outside [0,1]; these are never clipped.
    """
    alpha, gamma = float(alpha), float(gamma)
    if not np.isfinite(alpha) or alpha < 0 or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('Alpha must be finite and >= 0; gamma finite and > 0.')
    d, a, f = np.broadcast_arrays(np.asarray(donor, dtype=float),
                                  np.asarray(acceptor, dtype=float),
                                  np.asarray(fret, dtype=float))
    def ratio(n, den):
        out = np.full(den.shape, np.nan, dtype=float)
        np.divide(n, den, out=out, where=np.isfinite(n) & np.isfinite(den) & (den > 0))
        out[~np.isfinite(out)] = np.nan
        return float(out) if out.ndim == 0 else out
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        corrected_f = f - alpha*d
        total = corrected_f + gamma*d
        return ratio(corrected_f, total), ratio(total, total+a)


def _registration(matrix):
    if matrix is None:
        return None
    m = np.asarray(matrix, dtype=float)
    # Legacy main window appended a second homogeneous row to StackReg's 3x3.
    # Accept only that exact redundant-row representation, not arbitrary 4x3 data.
    if m.shape == (4, 3) and np.allclose(m[2:], [[0, 0, 1], [0, 0, 1]]):
        m = m[:3]
    if m.shape not in ((2, 3), (3, 3)) or not np.isfinite(m).all():
        raise ValueError('Registration must be a finite 2x3 or 3x3 affine matrix.')
    if m.shape == (3, 3) and not np.allclose(m[2], [0, 0, 1]):
        raise ValueError('Projective registration is unsupported; expected last row [0,0,1].')
    m = m[:2].copy()
    if abs(np.linalg.det(m[:, :2])) < 1e-12:
        raise ValueError('Registration matrix is singular.')
    return m


def _map_registered(x, y, matrix):
    m = _registration(matrix)
    return (float(x), float(y)) if m is None else tuple(cv2.invertAffineTransform(m) @ [x, y, 1.])


def _fixed_traces(frame_spots, coords):
    """Keep fixed-spot identity across channels; do not relink stationary ROIs."""
    if not frame_spots:
        return []
    values = np.asarray([s.spot_intensity for s in frame_spots], dtype=float)
    if values.shape != (len(frame_spots), len(coords)):
        raise ValueError('Photometry returned mismatched spot counts.')
    return [SimpleNamespace(id=i, intensity=values[:, i].copy(),
                            path=[list(xy) for _ in frame_spots], start_frame=0,
                            end_frame=len(frame_spots)-1, length=len(frame_spots))
            for i, xy in enumerate(coords)]


# -------------------------------------------------------------------------
# Photobleaching and blinking. Each molecule's trace is split at the first
# bleaching event of either dye. Within the pre-bleach part, frames where
# either dye is dark (a blink), plus one guard frame either side, are masked.
# Only unmasked pre-bleach frames are used for E and S; every frame is still
# exported, labelled pre_bleach, blink or post_bleach.
# -------------------------------------------------------------------------

BLEACH_WINDOW_DEFAULT = 5     # running-median width, frames
BLEACH_NSIGMA_DEFAULT = 3.0   # 'on' threshold, in noise sigmas of the smoothed trace


def dye_state(trace, window=BLEACH_WINDOW_DEFAULT, n_sigma=BLEACH_NSIGMA_DEFAULT, per_frame=False):
    """Per-frame on/off state and bleach frame of a background-subtracted trace.

    With per_frame=True, a frame before bleaching is also dark if its raw value
    is below the lower of half the dye's 'on' level (the median before
    bleaching) and `n_sigma` noise sigmas below that level. This catches blinks
    of one or two frames that the running median hides, while rarely calling a
    genuinely 'on' frame dark; for dim dyes the check fades out. Use it
    only on a trace whose noise is independent of E (the acceptor's A): a
    per-frame cut on D + F would select frames on the same noise that enters E.

    The trace is smoothed with a running median of `window` frames (shrinking
    at the ends rather than padding), which removes single-frame spikes
    without blurring steps. A smoothed frame is 'on' when it exceeds `n_sigma`
    times the noise of the smoothed trace, i.e. it is significantly above
    background. The per-frame noise comes from the median absolute
    frame-to-frame difference, so bleaching and blinking steps barely affect it.

    Returns (on, bleach):
      on      boolean array, True where the smoothed trace is above threshold.
              Dark frames before `bleach` are blinks. Without per_frame, blinks
              shorter than about half the window are smoothed away.
      bleach  end of the last run of at least `window` consecutive 'on'
              frames: 0 if the dye is never on, len(trace) if it is still on
              at the end. A dark tail has many frames, so a few short runs
              cross any threshold by chance; requiring a full window stops them
              counting. Errors lean towards an early bleach frame, which
              discards data rather than letting bleached frames into E and S.
    """
    x = np.asarray(trace, dtype=float)
    n = x.size
    if n == 0:
        return np.zeros(0, dtype=bool), 0
    x = np.where(np.isfinite(x), x, 0.0)
    window = max(1, int(window)) | 1          # force odd
    half = window // 2
    padded = np.concatenate([np.full(half, np.nan), x, np.full(half, np.nan)])
    smooth = np.nanmedian(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)
    if n > 1:
        diffs = np.diff(x)
        sigma = 1.4826 * np.median(np.abs(diffs - np.median(diffs))) / np.sqrt(2.0)
    else:
        sigma = 0.0
    # Standard deviation of a running median of `window` Gaussian samples
    threshold = n_sigma * sigma * min(1.0, np.sqrt(np.pi / (2.0 * window)))
    on = smooth > threshold
    edges = np.concatenate([[False], on, [False]])
    starts = np.nonzero(edges[1:] & ~edges[:-1])[0]
    ends = np.nonzero(~edges[1:] & edges[:-1])[0]
    long_runs = ends[(ends - starts) >= min(window, n)]
    bleach = int(long_runs[-1]) if long_runs.size else 0
    if bleach > 1:
        # Blinks: before bleaching, a frame is dark only if it is both not
        # significantly above background and significantly below this dye's
        # own 'on' level. When the two levels can't be told apart (dim dyes),
        # frames are kept rather than selected on noise, which would bias E.
        pre = x[:bleach]
        on_level = np.median(pre)
        d = np.diff(pre)
        sigma_on = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0)
        smooth_cut = min(threshold, on_level - n_sigma * sigma_on * min(1.0, np.sqrt(np.pi / (2.0 * window))))
        on[:bleach] = smooth[:bleach] > smooth_cut
        if per_frame:
            # The lower of half the on level and n_sigma below it, so a
            # genuinely 'on' frame is rarely called dark; for dim dyes the cut
            # falls towards or below zero and the check switches itself off.
            cut = min(0.5 * on_level, on_level - n_sigma * sigma_on)
            on[:bleach] &= pre > cut
    return on, bleach


def bleach_frame(trace, window=BLEACH_WINDOW_DEFAULT, n_sigma=BLEACH_NSIGMA_DEFAULT):
    """First frame of the final dark period of a trace (see dye_state)."""
    return dye_state(trace, window, n_sigma)[1]


def _guard(ok):
    """Also exclude the frame either side of every excluded frame.

    Bleaching or blinking can start part-way through a frame, and in ALEX the
    acceptor-excitation image is taken after the donor-excitation one.
    """
    bad = ~ok
    bad[1:] |= ~ok[:-1]
    bad[:-1] |= ~ok[1:]
    return ~bad


def _annotate_bleaching(trajs_d, trajs_a, trajs_f,
                        window=BLEACH_WINDOW_DEFAULT, n_sigma=BLEACH_NSIGMA_DEFAULT):
    """Attach bleach frames, on/off states and the usable-frame mask to each trace.

    The donor's state is found from D + F (all donor-excited emission), which
    stays bright when only the acceptor goes dark; the acceptor's from A
    (acceptor excitation), which stays bright through genuine low-FRET states.

      donor_bleach, acceptor_bleach  first dark frame after each dye's last
                                     sustained 'on' run (len if never bleached)
      fret_end    exclusive end of the pre-bleach segment: the first bleach of
                  either dye minus one frame (that frame may be partly
                  bleached); the full length if neither dye bleaches
      donor_on, acceptor_on          per-frame on/off states
      fret_mask   frames used for E and S: before fret_end, both dyes on, and
                  not next to a frame where either dye is dark

    The same values go on the donor, acceptor and FRET traces so they stay
    aligned however those lists are later filtered.
    """
    for td, ta, tf in zip(trajs_d, trajs_a, trajs_f):
        d, a, f = (np.asarray(t.intensity, dtype=float) for t in (td, ta, tf))
        n = len(d)
        donor_on, b_d = dye_state(d + f, window, n_sigma)
        # Per-frame check on A only: Cy5-type acceptors blink for single frames,
        # and A's noise is independent of the F and D that make up E.
        acceptor_on, b_a = dye_state(a, window, n_sigma, per_frame=True)
        first = min(b_d, b_a)
        fret_end = n if first >= n else max(0, first - 1)
        mask = _guard(donor_on & acceptor_on) & (np.arange(n) < fret_end)
        for t in (td, ta, tf):
            t.donor_bleach, t.acceptor_bleach, t.fret_end = b_d, b_a, fret_end
            t.donor_on, t.acceptor_on, t.fret_mask = donor_on, acceptor_on, mask


def _fret_end(traj):
    return getattr(traj, 'fret_end', len(traj.intensity))


def _fret_mask(traj):
    """Frames usable for E and S (all pre-bleach frames if not annotated)."""
    mask = getattr(traj, 'fret_mask', None)
    if mask is None:
        mask = np.arange(len(traj.intensity)) < _fret_end(traj)
    return mask


def _window_es(td, ta, tf, start, end, alpha, gamma):
    """E and S from intensities summed over the usable frames in [start, end).

    Usable means pre-bleach with both dyes on (see _annotate_bleaching). NaN
    when the window has no usable frames, so the molecule drops out of
    selections and histograms rather than contributing bleached or blinking
    data.
    """
    use = np.zeros(len(td.intensity), dtype=bool)
    use[max(0, start):max(0, end)] = True
    use &= _fret_mask(td)
    if not use.any():
        return np.nan, np.nan
    return corrected_es(np.sum(np.asarray(td.intensity)[use]), np.sum(np.asarray(ta.intensity)[use]),
                        np.sum(np.asarray(tf.intensity)[use]), alpha, gamma)


def _frame_es(td, ta, tf, alpha, gamma):
    """Per-frame E and S, NaN wherever the frame is not usable for FRET."""
    e, s = corrected_es(td.intensity, ta.intensity, tf.intensity, alpha, gamma)
    e, s = np.array(e, dtype=float, ndmin=1), np.array(s, dtype=float, ndmin=1)
    unusable = ~_fret_mask(td)
    e[unusable] = np.nan
    s[unusable] = np.nan
    return e, s


def _segment(traj, frame):
    if frame >= _fret_end(traj):
        return 'post_bleach'
    return 'pre_bleach' if _fret_mask(traj)[frame] else 'blink'


def estimate_corrections(trajs_d, trajs_a, trajs_f, alpha=0.0, min_frames=3, min_snr=3.0):
    """Estimate alpha (donor leakage) and gamma from this file's molecules.

    Uses molecules whose acceptor bleaches before their donor (bleach frames
    and on/off states from _annotate_bleaching). For each:
      FRET frames        fret_mask: pre-bleach, both dyes on, guard frames removed
      donor-only frames  after acceptor bleaching (one guard frame) and before
                         donor bleaching (one guard frame), donor on, guarded

    alpha_i = sum(F) / sum(D) over the donor-only frames: the acceptor is
              dark, so everything in F is donor leakage.
    gamma_i = dF' / dD across acceptor bleaching, with F' = F - alpha*D. The
              corrected acceptor emission lost equals gamma times the donor
              emission gained, matching E = F' / (F' + gamma*D).

    Masking blinks matters for gamma: donor blinks in the FRET frames lower the
    average D and F' there and bias gamma low. Acceptor blinks shrink dF' and
    dD by the same factor, so they leave gamma unbiased.

    A molecule contributes only if each set has at least `min_frames` frames
    and the changes it relies on exceed `min_snr` standard errors. Medians are
    returned because they are robust to an occasional misdetected step. gamma
    uses the new alpha estimate if there is one, else `alpha`. Direct
    excitation is still assumed to be 0 and beta to be 1.
    """
    alphas, segments = [], []
    for td, ta, tf in zip(trajs_d, trajs_a, trajs_f):
        b_a, b_d = getattr(td, 'acceptor_bleach', None), getattr(td, 'donor_bleach', None)
        if b_a is None or b_d is None or not b_a < b_d:
            continue
        d, f = np.asarray(td.intensity, dtype=float), np.asarray(tf.intensity, dtype=float)
        n = len(d)
        idx = np.arange(n)
        donor_on = getattr(td, 'donor_on', np.ones(n, dtype=bool))
        pre = _fret_mask(td)
        post = _guard(donor_on) & (idx >= b_a + 1) & (idx < b_d - 1)
        d_post, f_post = d[post], f[post]
        if len(d_post) < min_frames:
            continue
        segments.append((d[pre], f[pre], d_post, f_post))
        se = np.std(d_post, ddof=1) / np.sqrt(len(d_post))
        if np.mean(d_post) > min_snr * se and np.sum(d_post) > 0:
            alphas.append(np.sum(f_post) / np.sum(d_post))

    alpha_est = float(np.median(alphas)) if alphas else None
    # A negative estimate means leakage indistinguishable from 0, and 0 is what
    # gets applied, so gamma must be calculated with 0 too.
    alpha_used = max(0.0, alpha_est) if alpha_est is not None else float(alpha)

    gammas = []
    for d_pre, f_pre, d_post, f_post in segments:
        if len(d_pre) < min_frames:
            continue
        fc_pre, fc_post = f_pre - alpha_used * d_pre, f_post - alpha_used * d_post
        d_gain = np.mean(d_post) - np.mean(d_pre)
        f_loss = np.mean(fc_pre) - np.mean(fc_post)
        se_d = np.sqrt(np.var(d_pre, ddof=1) / len(d_pre) + np.var(d_post, ddof=1) / len(d_post))
        se_f = np.sqrt(np.var(fc_pre, ddof=1) / len(fc_pre) + np.var(fc_post, ddof=1) / len(fc_post))
        if d_gain > min_snr * se_d and f_loss > min_snr * se_f:
            gammas.append(f_loss / d_gain)

    def summary(values):
        if not values:
            return None, 0, (np.nan, np.nan)
        return float(np.median(values)), len(values), tuple(np.percentile(values, [25, 75]))

    a, n_a, iqr_a = summary(alphas)
    g, n_g, iqr_g = summary(gammas)
    return SimpleNamespace(alpha=a, alpha_n=n_a, alpha_iqr=iqr_a,
                           gamma=g, gamma_n=n_g, gamma_iqr=iqr_g,
                           alpha_used_for_gamma=alpha_used,
                           n_molecules=len(trajs_d), n_acceptor_first=len(segments),
                           alpha_values=np.array(alphas), gamma_values=np.array(gammas))


# -------------------------------------------------------------------------
# Images, detection and photometry. Shared by the tab, the autodetect worker
# and the batch worker so all three measure molecules the same way.
# -------------------------------------------------------------------------

DETECTION_FRAMES_DEFAULT = 3      # acceptor frames averaged for spot detection
DETECTION_MODELS = ('tophat', 'log')


def _make_image(pixels):
    """PySTACHIO ImageData for a (frames, height, width) array.

    Sets the fields ImageData.read() would set, without reading the TIFF again:
    the tab overwrote everything read() loaded, so each load used to read the
    whole file four times.
    """
    img = images.ImageData()
    img.pixel_data = pixels
    img.num_frames = pixels.shape[0]
    img.frame_size = [pixels.shape[2], pixels.shape[1]]
    img.num_pixels = img.frame_size[0] * img.frame_size[1]
    img.has_mask, img.mask_data = True, np.ones((pixels.shape[1], pixels.shape[2]))
    img.first_frame = 0
    img.exists = True
    return img


def _check_pixel_range(stack):
    """Refuse data that ImageData.as_image() would corrupt.

    as_image() converts frames to 16-bit integers, so negative values, values
    above 65535 and NaN/inf would wrap round silently and give wrong
    intensities everywhere in this tab.
    """
    if stack.size == 0:
        return
    if stack.dtype.kind == 'f' and not np.isfinite(stack).all():
        raise ValueError("The image contains NaN or infinite pixel values. PySTACHIO converts frames to "
                         "16-bit integers, so these would give wrong intensities.")
    lo, hi = stack.min(), stack.max()
    if lo < 0 or hi > 65535:
        raise ValueError(f"Pixel values range from {lo:g} to {hi:g}, outside 0-65535. PySTACHIO converts "
                         "frames to 16-bit integers, so these values would wrap round and give wrong "
                         "intensities. Use raw camera data, or rescale the stack into 0-65535.")


def avg_bounds(current_frame, window_size, direction, max_frames):
    """Frame range [start, end) of a window starting at, centred on or ending at a frame."""
    if direction == "Forward":
        start_idx = current_frame
        end_idx = current_frame + window_size
    elif direction == "Centered":
        start_idx = current_frame - (window_size // 2)
        end_idx = start_idx + window_size
    elif direction == "Trailing":
        start_idx = current_frame - window_size + 1
        end_idx = current_frame + 1
    else:
        start_idx, end_idx = current_frame, current_frame + window_size

    start_idx = max(0, start_idx)
    end_idx = min(max_frames, end_idx)

    if start_idx == end_idx and end_idx < max_frames: end_idx += 1
    elif start_idx == end_idx and start_idx > 0: start_idx -= 1

    return start_idx, end_idx


def _detection_image(data, start, end):
    """One-frame image: the mean of frames [start, end), for spot detection.

    Averaging finds molecules that blink in a single frame and lowers the noise.
    ImageData.as_image() converts it to 16-bit like any raw frame.
    """
    mean = np.mean(np.asarray(data.pixel_data[start:end], dtype=float), axis=0)
    return _make_image(mean[None, :, :])


def _check_detection_model(params):
    """PySTACHIO's track_frame calls exit() for an unknown model, closing the program."""
    model = params.spot_detection_model
    if model not in DETECTION_MODELS:
        raise ValueError(f"Unknown spot_detection_model {model!r}; expected one of {DETECTION_MODELS}.")


def _photometry_signature(params):
    """The settings Spots.get_spot_intensities uses."""
    return int(params.subarray_halfwidth), int(params.inner_mask_radius)


def _box_fits(x, y, frame_size, halfwidth):
    """Whether the photometry box around (x, y) lies wholly inside the frame.

    Spots.get_spot_intensities rounds the position and cuts out +-halfwidth
    pixels. A box crossing the left or top edge returns an intensity of 0, and
    one crossing the right or bottom edge is cut short.
    """
    if not (np.isfinite(x) and np.isfinite(y)):
        return False
    xi, yi = round(x), round(y)
    return (halfwidth <= xi <= frame_size[0] - 1 - halfwidth and
            halfwidth <= yi <= frame_size[1] - 1 - halfwidth)


def measure_molecules(acceptor_coords, map_to_donor, donor_data, acceptor_data, fret_data, params,
                      bleach_window=BLEACH_WINDOW_DEFAULT, bleach_nsigma=BLEACH_NSIGMA_DEFAULT,
                      progress=None):
    """Fixed-position traces in all three channels for a list of acceptor positions.

    A position is dropped (and counted in n_edge) when its photometry box would
    cross an image edge in the acceptor channel or, after mapping, the donor
    channel. Returns a namespace with acceptor and donor coordinates, the three
    trace lists (bleaching annotated), kept_index (positions of the kept
    coordinates in the input list) and n_edge.
    """
    hw = int(params.subarray_halfwidth)
    acc, don, kept, n_edge = [], [], [], 0
    for i, (ax, ay) in enumerate(acceptor_coords):
        ax, ay = float(ax), float(ay)
        dx, dy = map_to_donor(ax, ay)
        if not (_box_fits(ax, ay, acceptor_data.frame_size, hw)
                and _box_fits(dx, dy, donor_data.frame_size, hw)):
            n_edge += 1
            continue
        acc.append([ax, ay]); don.append([float(dx), float(dy)]); kept.append(i)
    result = SimpleNamespace(acceptor=acc, donor=don, kept_index=kept, n_edge=n_edge,
                             trajs_d=[], trajs_a=[], trajs_f=[])
    if not acc:
        return result
    n = donor_data.num_frames
    per_channel = ([], [], [])
    for f in range(n):
        if progress is not None and (f % 5 == 0 or f == n - 1):
            progress(f"Extracting frame {f + 1}/{n}...")
        for target, coords, data in zip(per_channel, (don, acc, acc), (donor_data, acceptor_data, fret_data)):
            s = spots.Spots(frame=f)
            s.set_positions(coords)
            s.num_spots = len(coords)
            s.get_spot_intensities(data[f].as_image(), params)
            target.append(s)
    result.trajs_d = _fixed_traces(per_channel[0], don)
    result.trajs_a = _fixed_traces(per_channel[1], acc)
    result.trajs_f = _fixed_traces(per_channel[2], acc)
    _annotate_bleaching(result.trajs_d, result.trajs_a, result.trajs_f, bleach_window, bleach_nsigma)
    return result


def _snap_to_peak(image, x, y, radius):
    """Start point for refining a clicked spot: the nearest intensity peak.

    PySTACHIO's refine_centres only converges on the true centre when it starts
    within about a pixel of it; from 1.5-3 px it settles about 0.8 px off, and
    from 4 px it can diverge. Autodetect avoids this by starting from detected
    peaks, so a click does the same: the brightest pixel of the lightly smoothed
    image within `radius` of the click, provided it is a genuine local maximum.
    Returns None if the brightest pixel is on the edge of that disc, i.e. the
    spot centre is further away than `radius`.
    """
    img = gaussian_filter(np.asarray(image, dtype=float), 1.0)
    h, w = img.shape
    r = int(np.ceil(radius))
    xi, yi = int(round(x)), int(round(y))
    y0, y1, x0, x1 = max(0, yi - r), min(h, yi + r + 1), max(0, xi - r), min(w, xi + r + 1)
    if y0 >= y1 or x0 >= x1:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    region = np.where((xx - x)**2 + (yy - y)**2 <= radius**2, img[y0:y1, x0:x1], -np.inf)
    k = int(np.argmax(region))
    py, px = int(yy.flat[k]), int(xx.flat[k])
    if img[py, px] < img[max(0, py - 1):py + 2, max(0, px - 1):px + 2].max():
        return None
    return float(px), float(py)


def _spot_positions(spots_res):
    """(n, 2) array of detected positions; tolerant of empty results."""
    if spots_res is None:
        return np.zeros((0, 2))
    return np.asarray(getattr(spots_res, 'positions', []), dtype=float).reshape(-1, 2)


def _in_roi(x, y, roi):
    if roi is None:
        return True
    xmin, xmax, ymin, ymax = roi
    return xmin <= x <= xmax and ymin <= y <= ymax


MOLECULE_COLUMNS = (
    'Traj_ID', 'Acceptor_X', 'Acceptor_Y', 'Donor_X', 'Donor_Y',
    'E_Window', 'S_Window', 'Window_Start', 'Window_End', 'N_Usable_Window',
    'E_All_Usable', 'S_All_Usable', 'N_Usable_Total', 'N_Blink',
    'Mean_Donor_Int', 'Mean_Acceptor_Int', 'Mean_FRET_Int',
    'Donor_Bleach_Frame', 'Acceptor_Bleach_Frame', 'Pre_Bleach_End', 'Passes_ES_Filter')


def _molecule_row(traj_id, acceptor_xy, donor_xy, td, ta, tf, start, end, alpha, gamma, bounds):
    """One row of the per-molecule table, in MOLECULE_COLUMNS order.

    'Usable' frames are those used for E and S: before the first bleaching
    event, both dyes on, not next to a dark frame. Window_End is exclusive.
    """
    mask = np.asarray(_fret_mask(td), dtype=bool)
    n = len(mask)
    in_window = np.zeros(n, dtype=bool)
    in_window[max(0, start):max(0, end)] = True
    e_win, s_win = _window_es(td, ta, tf, start, end, alpha, gamma)
    e_all, s_all = _window_es(td, ta, tf, 0, n, alpha, gamma)

    def usable_mean(trace):
        return float(np.mean(np.asarray(trace.intensity, dtype=float)[mask])) if mask.any() else np.nan

    e_min, e_max, s_min, s_max = bounds
    passes = bool(e_min <= e_win <= e_max and s_min <= s_win <= s_max)
    return (traj_id, acceptor_xy[0], acceptor_xy[1], donor_xy[0], donor_xy[1],
            e_win, s_win, start, end, int((mask & in_window).sum()),
            e_all, s_all, int(mask.sum()), int(_fret_end(td) - mask.sum()),
            usable_mean(td), usable_mean(ta), usable_mean(tf),
            td.donor_bleach, td.acceptor_bleach, _fret_end(td), passes)


REGISTRATION_FILE_HEADER = 'Physical LEFT -> RIGHT coordinates; column vectors [x, y, 1]; channel-local pixels.'


def _registration_3x3(matrix):
    m = _registration(matrix)
    return None if m is None else np.vstack([m, [0.0, 0.0, 1.0]])


def _registration_description(matrix):
    """One-line description of the registration for file headers."""
    m = _registration_3x3(matrix)
    if m is None:
        return "none loaded (donor positions taken to equal acceptor positions)"
    rows = "; ".join(" ".join(f"{v:.10g}" for v in row) for row in m)
    return f"{REGISTRATION_FILE_HEADER} M = [{rows}]"


def _write_registration_file(path, matrix, donor_left):
    """Save the registration in run_registration's file format and convention.

    It can be reloaded with Load Registration Matrix, choosing 'Left to right'.
    """
    m = _registration_3x3(matrix)
    if m is None:
        Path(path).write_text("# No registration matrix was loaded for this analysis: donor positions were "
                              "taken to equal acceptor positions.\n", encoding='utf-8')
        return
    np.savetxt(path, m, header=(REGISTRATION_FILE_HEADER + '\n'
                                f'Used by smFRET batch analysis; donor channel on the {"left" if donor_left else "right"}.'))


def find_batch_files(directory, recursive):
    """TIFF stacks to analyse, matching the extension case-insensitively."""
    pattern = os.path.join(directory, "**", "*") if recursive else os.path.join(directory, "*")
    skip_suffixes = ("_cropped", "_left", "_right", "_donor", "_acceptor", "_fret")
    found = []
    for f in glob.glob(pattern, recursive=recursive):
        path = Path(f)
        if not path.is_file() or path.suffix.lower() not in ('.tif', '.tiff'):
            continue
        if path.stem.lower().endswith(skip_suffixes):
            continue
        found.append(f)
    return sorted(found)


class FullAnalysisWorker(QThread):
    """Detect spots on the averaged acceptor image and measure their traces."""
    result_ready = pyqtSignal(object)
    progress = pyqtSignal(str)

    def __init__(self, acceptor_data, donor_data, fret_data, active_frame, track_params, registration_matrix, roi=None,
                 bleach_window=BLEACH_WINDOW_DEFAULT, bleach_nsigma=BLEACH_NSIGMA_DEFAULT, detect_bounds=None):
        super().__init__()
        self.bleach_window, self.bleach_nsigma = bleach_window, bleach_nsigma
        self.acceptor_data = acceptor_data
        self.donor_data = donor_data
        self.fret_data = fret_data
        self.active_frame = active_frame
        self.track_params = copy.deepcopy(track_params)
        self.registration_matrix = _registration(registration_matrix)
        self.roi = roi
        self.detect_bounds = detect_bounds or (active_frame, active_frame + 1)

    def _map_to_donor(self, ax, ay):
        return _map_registered(ax, ay, self.registration_matrix)

    def run(self):
        result = SimpleNamespace(molecules=None, error=None, featureless=False, n_found=0,
                                 n_outside_roi=0, params=self.track_params, detect_bounds=self.detect_bounds)
        try:
            self.progress.emit("Detecting spots...")
            start, end = self.detect_bounds
            detection = _detection_image(self.acceptor_data, start, end)
            spots_res = tracking.track_frame(detection, self.active_frame, self.track_params)
            result.featureless = bool(getattr(spots_res, 'featureless', False))
            positions = _spot_positions(spots_res)
            result.n_found = len(positions)
            coords = [[x, y] for x, y in positions if _in_roi(x, y, self.roi)]
            result.n_outside_roi = result.n_found - len(coords)
            result.molecules = measure_molecules(
                coords, self._map_to_donor, self.donor_data, self.acceptor_data, self.fret_data,
                self.track_params, self.bleach_window, self.bleach_nsigma, progress=self.progress.emit)
        except BaseException:
            # BaseException as well: PySTACHIO core code can call exit()/sys.exit(),
            # which would otherwise end this thread silently and leave the tab busy.
            result.error = traceback.format_exc()
        self.result_ready.emit(result)


class BatchWorker(QThread):
    result_ready = pyqtSignal(str)
    error = pyqtSignal(str)
    progress = pyqtSignal(int)

    def __init__(self, tab, files_to_process, directory, track_params, win_size, direction, orient_norm, temp_even,
                 n_detect=DETECTION_FRAMES_DEFAULT):
        super().__init__()
        self.tab = SimpleNamespace(
            params=copy.deepcopy(tab.params), roi=copy.deepcopy(tab.roi),
            registration_matrix=_registration(tab.registration_matrix),
            _loaded_orient_norm=orient_norm,
            active_frame=tab.active_frame, alpha=tab.alpha, gamma=tab.gamma,
            e_min=tab.e_min, e_max=tab.e_max, s_min=tab.s_min, s_max=tab.s_max,
            bleach_window=tab.bleach_window, bleach_nsigma=tab.bleach_nsigma,
            donor_data=None, acceptor_data=None, fret_data=None)
        for name in ('get_data', '_build_pystachio_image', '_map_to_donor',
                     'get_avg_bounds', '_registration_for_channels'):
            setattr(self.tab, name, getattr(SmFretTab, name).__get__(self.tab))
        self.files_to_process = files_to_process
        self.directory = directory
        self.source_directory = directory
        self.track_params = copy.deepcopy(track_params)
        self.win_size = win_size
        self.direction = direction
        self.orient_norm = orient_norm
        self.temp_even = temp_even
        self.n_detect = int(n_detect)

    def run(self):
        try:
            with tempfile.TemporaryDirectory(dir=self.source_directory, prefix='.smfret_batch_') as stage:
                self.directory = stage
                if self._process():
                    for output in Path(stage).iterdir():
                        output.replace(Path(self.source_directory) / output.name)
                    self.result_ready.emit(self.source_directory)
        except BaseException:
            # Includes SystemExit from PySTACHIO core code, which would otherwise
            # end the thread silently and leave the tab waiting forever.
            self.error.emit(traceback.format_exc())
        finally:
            self.directory = self.source_directory

    def _process(self):
        try:
            histogram_values = []
            bounds = (self.tab.e_min, self.tab.e_max, self.tab.s_min, self.tab.s_max)
            with open(os.path.join(self.directory, "consolidated_smFRET_raw_all_frames.txt"), "w") as f_raw, \
                 open(os.path.join(self.directory, "consolidated_smFRET_filtered_all_frames.txt"), "w") as f_filt_all, \
                 open(os.path.join(self.directory, "consolidated_smFRET_filtered_first_frame.txt"), "w") as f_filt_first, \
                 open(os.path.join(self.directory, "consolidated_smFRET_molecules.tsv"), "w", newline='') as f_mol:

                writers = [csv.writer(handle, delimiter='\t') for handle in (f_raw, f_filt_all, f_filt_first)]
                for writer in writers:
                    writer.writerow(('Image_Filename', 'Traj_ID', 'X_Coord', 'Y_Coord', 'Frame',
                                     'E_FRET', 'S', 'Donor_Int', 'Acc_Int', 'FRET_Int',
                                     'Segment', 'Donor_Bleach_Frame', 'Acceptor_Bleach_Frame'))
                mol_writer = csv.writer(f_mol, delimiter='\t', lineterminator='\n')
                mol_writer.writerow(('Image_Filename',) + MOLECULE_COLUMNS)
                global_traj_id = 0
                n_traces = n_no_prebleach = n_edge = 0
                featureless_files = []

                for idx, fname in enumerate(self.files_to_process):
                    self.progress.emit(idx + 1)

                    try:
                        self.tab.source_fname = fname
                        self.tab.params.name = str(Path(fname).with_suffix(""))
                        self.tab.get_data(fname, orient_norm=self.orient_norm, temp_even=self.temp_even)
                    except Exception as exc:
                        raise RuntimeError(f"Failed to load {fname}: {exc}") from exc

                    if not self.tab.acceptor_data or self.tab.acceptor_data.num_frames == 0: continue
                    num_frames = self.tab.donor_data.num_frames
                    base_fname = os.path.relpath(fname, self.source_directory)

                    detect_frame = min(self.tab.active_frame, self.tab.acceptor_data.num_frames - 1)
                    d_start, d_end = avg_bounds(detect_frame, self.n_detect, self.direction, num_frames)
                    detection = _detection_image(self.tab.acceptor_data, d_start, d_end)
                    spots_res = tracking.track_frame(detection, detect_frame, self.track_params)
                    if getattr(spots_res, 'featureless', False):
                        featureless_files.append(base_fname)
                        continue

                    coords = [[x, y] for x, y in _spot_positions(spots_res) if _in_roi(x, y, self.tab.roi)]
                    if not coords: continue

                    measured = measure_molecules(
                        coords, self.tab._map_to_donor, self.tab.donor_data, self.tab.acceptor_data,
                        self.tab.fret_data, self.track_params, self.tab.bleach_window, self.tab.bleach_nsigma)
                    n_edge += measured.n_edge

                    start_idx, end_idx = avg_bounds(detect_frame, self.win_size, self.direction, num_frames)

                    for td, ta, tf, acc_xy, don_xy in zip(measured.trajs_d, measured.trajs_a, measured.trajs_f,
                                                          measured.acceptor, measured.donor):
                        d_trace, a_trace, f_trace = td.intensity, ta.intensity, tf.intensity

                        # Averaging window restricted to usable frames (pre-bleach, no blinks)
                        e_avg, s_avg = _window_es(td, ta, tf, start_idx, end_idx, self.tab.alpha, self.tab.gamma)
                        n_traces += 1
                        n_no_prebleach += not np.isfinite(e_avg)

                        passes_filter = (self.tab.e_min <= e_avg <= self.tab.e_max) and (self.tab.s_min <= s_avg <= self.tab.s_max)
                        if passes_filter:
                            histogram_values.append(e_avg)
                        x_coord, y_coord = acc_xy

                        # All frames are written; E and S only where both dyes are unbleached
                        e_frames, s_frames = _frame_es(td, ta, tf, self.tab.alpha, self.tab.gamma)
                        for f_idx in range(num_frames):
                            d_val, a_val, fr_val = d_trace[f_idx], a_trace[f_idx], f_trace[f_idx]
                            row = (base_fname, global_traj_id, x_coord, y_coord, f_idx,
                                   e_frames[f_idx], s_frames[f_idx], d_val, a_val, fr_val,
                                   _segment(td, f_idx), td.donor_bleach, td.acceptor_bleach)
                            writers[0].writerow(row)
                            if passes_filter:
                                writers[1].writerow(row)
                                if f_idx == 0: writers[2].writerow(row)
                        mol_writer.writerow((base_fname,) + _molecule_row(
                            global_traj_id, acc_xy, don_xy, td, ta, tf, start_idx, end_idx,
                            self.tab.alpha, self.tab.gamma, bounds))
                        global_traj_id += 1

            _write_registration_file(os.path.join(self.directory, "consolidated_smFRET_registration_matrix.txt"),
                                     self.tab.registration_matrix, self.orient_norm)

            hw, radius = _photometry_signature(self.track_params)
            with open(os.path.join(self.directory, "consolidated_smFRET_summary.txt"), "w") as f_sum:
                f_sum.write(f"Alpha={self.tab.alpha}; gamma={self.tab.gamma}; beta=1; direct excitation=0\n")
                f_sum.write("E=(F-alpha*D)/(F-alpha*D+gamma*D); S=(F-alpha*D+gamma*D)/(F-alpha*D+gamma*D+A)\n")
                f_sum.write("smFRET Batch Analysis Summary\n=============================\n")
                f_sum.write(f"Processed {len(self.files_to_process)} files.\n\nFilters Applied:\n")
                f_sum.write(f"  E_FRET: {self.tab.e_min} - {self.tab.e_max}  |  Stoich: {self.tab.s_min} - {self.tab.s_max}\n")
                f_sum.write(f"  Averaging: {self.win_size} frames ({self.direction}), usable frames only\n")
                f_sum.write(f"  Photobleaching/blinking: running median {self.tab.bleach_window} frames, threshold {self.tab.bleach_nsigma} sigma\n")
                f_sum.write("  Usable frames: before the first bleaching event (minus one frame), both dyes on, and not next to a frame where either dye is dark\n")
                f_sum.write("  Segment: pre_bleach = usable; blink = before bleaching but masked; post_bleach = after the first bleaching event\n")
                f_sum.write(f"  Bleach frame = first dark frame; equals the frame count if no bleaching was seen\n")
                f_sum.write(f"  {n_no_prebleach} of {n_traces} trajectories had no usable frames in the averaging window and were excluded\n")
                f_sum.write(f"  Histogram: {len(histogram_values)} selected trajectory averages; consolidated_smFRET_histogram.png\n")
                f_sum.write(f"  ROI Active: {f'X=[{self.tab.roi[0]:.1f}, {self.tab.roi[1]:.1f}] Y=[{self.tab.roi[2]:.1f}, {self.tab.roi[3]:.1f}]' if self.tab.roi else 'None (Full Frame)'}\n")
                f_sum.write("\nDetection and photometry:\n")
                f_sum.write(f"  Spot detection: spot_detection_model={self.track_params.spot_detection_model}, on the mean of "
                            f"{self.n_detect} acceptor frames ({self.direction}) from frame {self.tab.active_frame} "
                            "(clipped to each movie)\n")
                f_sum.write(f"  Photometry: subarray_halfwidth={hw}, inner_mask_radius={radius}\n")
                f_sum.write(f"  {n_edge} detected spots were dropped because their measurement box would cross an image edge "
                            "(acceptor channel, or donor channel after registration)\n")
                f_sum.write(f"  Files whose detection image was blank, constant or saturated (no spots): "
                            f"{', '.join(featureless_files) if featureless_files else 'none'}\n")
                f_sum.write("\nChannels and coordinates:\n")
                f_sum.write(f"  Donor channel on the {'left' if self.orient_norm else 'right'}; first frame "
                            f"{'donor' if self.temp_even else 'acceptor'} excitation\n")
                f_sum.write("  Coordinates are channel-local pixels (x = column, y = row). X_Coord/Y_Coord and Acceptor_X/Y are "
                            "acceptor positions; Donor_X/Y are mapped with the registration\n")
                f_sum.write(f"  Registration: {_registration_description(self.tab.registration_matrix)}\n")
                f_sum.write("  Saved as consolidated_smFRET_registration_matrix.txt (reload with 'Left to right')\n")
                f_sum.write("\nOutput files:\n")
                f_sum.write("  consolidated_smFRET_molecules.tsv: one row per molecule; join to the per-frame files on "
                            "Image_Filename and Traj_ID. Window_End is exclusive.\n")

            fig = Figure(figsize=(5, 4))
            FigureCanvasAgg(fig)
            _draw_efret_histogram(fig, histogram_values, "E_FRET Distribution (All Files)")
            fig.savefig(Path(self.directory) / "consolidated_smFRET_histogram.png", dpi=300)
            return True

        except BaseException:
            self.error.emit(traceback.format_exc())


def _draw_efret_histogram(fig, e_vals, title):
    ax = fig.add_subplot(111)
    ax.hist(e_vals, bins=np.linspace(-0.2, 1.2, 29), color='green', alpha=0.7, edgecolor='black')
    ax.set_xlabel("FRET Efficiency (E)")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.grid(True, linestyle='--', alpha=0.5)
    fig.tight_layout()
    return ax


class HistogramWindow(QWidget):
    def __init__(self, parent_tab, e_vals, frame_idx, out_path):
        super().__init__()
        self.setWindowTitle(f"E_FRET Histogram - Frame {frame_idx}")
        self.resize(500, 400)
        
        layout = QVBoxLayout(self)
        self.fig = Figure(figsize=(5, 4))
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas)
        self.ax = _draw_efret_histogram(self.fig, e_vals, f"E_FRET Distribution (Frame {frame_idx})")
        
        try:
            self.fig.savefig(out_path, dpi=300)
            show_popup(self, "Histogram Saved", f"Successfully generated and saved histogram to:\n{out_path}")
        except Exception as e:
            show_popup(self, "Error Saving Histogram", f"Could not save histogram to disk: {e}", critical=True)

    def closeEvent(self, event):
        self.canvas.deleteLater()
        event.accept()


class StoichiometryWindow(QWidget):
    def __init__(self, parent_tab):
        super().__init__()
        self.parent_tab = parent_tab
        self.snapshot = parent_tab.selection_snapshot()
        self.setWindowTitle("Select E/S bounds")
        self.resize(700, 600)
        
        self.E_scatter, self.S_scatter = [], []
        self.traj_E_avg, self.traj_S_avg = [], []
        
        win_size = self.parent_tab.avg_window_spin.value()
        direction = self.parent_tab.avg_direction_combo.currentText()
        active_f = self.parent_tab.active_frame
        max_f = self.parent_tab.donor_data.num_frames if self.parent_tab.donor_data else 0
        
        start_idx, end_idx = self.parent_tab.get_avg_bounds(active_f, win_size, direction, max_f)
        
        for i in range(len(self.parent_tab.trajs_donor)):
            td = self.parent_tab.trajs_donor[i]
            ta = self.parent_tab.trajs_acceptor[i]
            tf = self.parent_tab.trajs_fret[i]

            # Per-frame points and averages use unmasked pre-bleach frames only
            e_vals, s_vals = _frame_es(td, ta, tf, parent_tab.alpha, parent_tab.gamma)
            self.E_scatter.extend(e_vals[_fret_mask(td)])
            self.S_scatter.extend(s_vals[_fret_mask(td)])

            e, st = _window_es(td, ta, tf, start_idx, end_idx, parent_tab.alpha, parent_tab.gamma)
            self.traj_E_avg.append(e)
            self.traj_S_avg.append(st)
            
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        self.fig = Figure(figsize=(6, 5))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas)
        
        self.ax.scatter(self.E_scatter, self.S_scatter, c='blue', alpha=0.15, s=5, edgecolors='none', label='Usable frames')
        self.ax.scatter(self.traj_E_avg, self.traj_S_avg, c='red', alpha=0.9, s=30, edgecolors='k', label='Trajectory Averages')
        
        self.ax.set_xlim(-0.1, 1.1)
        self.ax.set_ylim(-0.1, 1.1)
        self.ax.set_xlabel("FRET Efficiency (E)")
        self.ax.set_ylabel("S")
        self.ax.grid(True, linestyle='--', alpha=0.5)
        self.ax.legend(loc='upper right')
        
        self.selector = RectangleSelector(
            self.ax, self.on_rectangle_selected, button=[1],
            interactive=True, useblit=False,
            props=dict(facecolor='red', edgecolor='red', alpha=0.15, linewidth=2),
        )

        controls = QGridLayout()
        self.bound_boxes = []
        for index, (name, label) in enumerate((
                ('e_min', 'E min:'), ('e_max', 'E max:'),
                ('s_min', 'S min:'), ('s_max', 'S max:'))):
            box = QDoubleSpinBox()
            box.setRange(0.0, 1.0)
            box.setDecimals(4)
            box.setSingleStep(0.01)
            box.setKeyboardTracking(False)
            box.setValue(getattr(self.parent_tab, name))
            setattr(self, name + '_box', box)
            self.bound_boxes.append(box)
            controls.addWidget(QLabel(label), index // 2, 2 * (index % 2))
            controls.addWidget(box, index // 2, 2 * (index % 2) + 1)
            box.valueChanged.connect(self.update_rect)
        layout.addLayout(controls)
        self.bounds_status = QLabel('')
        layout.addWidget(self.bounds_status)

        self.btn_confirm = QPushButton("Confirm selection")
        self.btn_confirm.setStyleSheet("background-color: #2b5b84; color: white; font-weight: bold;")
        self.btn_confirm.clicked.connect(self.confirm_selection)
        layout.addWidget(self.btn_confirm)
        self.update_rect()

    def update_rect(self):
        e_min, e_max, s_min, s_max = [box.value() for box in self.bound_boxes]
        valid = e_min <= e_max and s_min <= s_max
        self.btn_confirm.setEnabled(valid)
        self.bounds_status.setText('' if valid else 'Each minimum must be no greater than its maximum.')
        self.selector.set_visible(valid)
        if valid:
            self.selector.extents = (e_min, e_max, s_min, s_max)
        self.canvas.draw_idle()

    def on_rectangle_selected(self, press, release):
        # Keep the existing 0–1 selection range, including when dragging
        # into the plot margins. The rectangle reflects the rounded values.
        bounds = np.clip(self.selector.extents, 0.0, 1.0)
        for box, value in zip(self.bound_boxes, bounds):
            blocked = box.blockSignals(True)
            box.setValue(float(value))
            box.blockSignals(blocked)
        self.update_rect()

    def confirm_selection(self):
        if self.snapshot != self.parent_tab.selection_snapshot():
            show_popup(self, "Selection changed", "Data or settings changed; reopen E/S selection.")
            return
        e_min, e_max, s_min, s_max = [box.value() for box in self.bound_boxes]
        if e_min > e_max or s_min > s_max:
            return
        
        keep_indices = [i for i, (e, s) in enumerate(zip(self.traj_E_avg, self.traj_S_avg)) 
                        if e_min <= e <= e_max and s_min <= s <= s_max]
                
        if not keep_indices:
            show_popup(self, "Selection Empty", "No spots fall within this selection. Adjust the bounds or draw a new selection.", critical=True)
            return
            
        pt = self.parent_tab
        keep_ids = {pt.trajs_donor[i].id for i in keep_indices}
        pt.apply_es_selection(keep_ids, (e_min, e_max, s_min, s_max))
        self.close()

    def closeEvent(self, event):
        self.selector.set_active(False)
        self.selector.disconnect_events()
        self.canvas.deleteLater()
        event.accept()


class SmFretTab(QWidget):
    def __init__(self, parent_suite=None):
        super().__init__()
        self.parent_suite = parent_suite
        # Every measured molecule lives in self._molecules with a fixed ID. The
        # displayed lists (coords, trajs_donor, ...) are derived from it by the
        # ROI and E/S filters in _apply_filters().
        self._clear_molecules()
        self.donor_data = self.acceptor_data = self.fret_data = None
        self.params = parameters.Parameters()
        self.active_frame = 0
        self.registration_matrix = self.source_fname = None
        self.cb1 = self.cb2 = self.cb3 = None
        self.worker = None
        self.batch_worker = None
        self._busy = False
        self._spot_note = ""
        
        self.e_min, self.e_max, self.s_min, self.s_max = 0.0, 1.0, 0.0, 1.0
        self.roi, self.roi_selectors = None, []
        self._press_pos = self._press_axes = None

        self.alpha, self.gamma = 0.0, 1.0
        self.bleach_window, self.bleach_nsigma = BLEACH_WINDOW_DEFAULT, BLEACH_NSIGMA_DEFAULT
        self._selection_backup = None   # unused; kept because the studio's reset_entire_suite sets it
        self.init_ui()

    # ---- Molecule storage -------------------------------------------------

    def _clear_molecules(self):
        self._molecules = []          # SimpleNamespace(id, acceptor, donor, td, ta, tf)
        self._next_id = 0
        self._es_keep = None          # molecule IDs chosen in the E/S window, or None
        self._photometry_sig = None   # (subarray_halfwidth, inner_mask_radius) used to measure them
        self._photometry_params = None
        self._coords, self._donor_coords = [], []
        self._trajs_donor, self._trajs_acceptor, self._trajs_fret = [], [], []

    def _external_assign(self, name, value):
        """Direct assignment from outside the tab (e.g. the studio's reset_entire_suite).

        Assigning an empty list clears every molecule, so cleared data cannot
        reappear when a filter is later reset. Anything else only replaces the
        displayed list, as before.
        """
        value = list(value)
        if not value:
            self._clear_molecules()
        else:
            setattr(self, name, value)

    coords = property(lambda self: self._coords, lambda self, v: self._external_assign('_coords', v))
    trajs_donor = property(lambda self: self._trajs_donor, lambda self, v: self._external_assign('_trajs_donor', v))
    trajs_acceptor = property(lambda self: self._trajs_acceptor, lambda self, v: self._external_assign('_trajs_acceptor', v))
    trajs_fret = property(lambda self: self._trajs_fret, lambda self, v: self._external_assign('_trajs_fret', v))

    def _make_molecule(self, mol_id, measured, k):
        for t in (measured.trajs_d[k], measured.trajs_a[k], measured.trajs_f[k]):
            t.id = mol_id
        return SimpleNamespace(id=mol_id, acceptor=list(measured.acceptor[k]), donor=list(measured.donor[k]),
                               td=measured.trajs_d[k], ta=measured.trajs_a[k], tf=measured.trajs_f[k])

    def _set_molecules(self, molecules, params):
        """Replace all molecules; the E/S selection is reset."""
        self._molecules = molecules
        self._next_id = max((m.id for m in molecules), default=-1) + 1
        self._photometry_sig = _photometry_signature(params)
        self._photometry_params = copy.deepcopy(params)
        self._es_keep = None
        self.e_min = self.s_min = 0.0
        self.e_max = self.s_max = 1.0
        self._apply_filters()

    def _apply_filters(self):
        """Derive the displayed molecules: ROI first, then the E/S selection."""
        mols = [m for m in self._molecules if _in_roi(m.acceptor[0], m.acceptor[1], self.roi)]
        if self._es_keep is not None:
            mols = [m for m in mols if m.id in self._es_keep]
        self._coords = [list(m.acceptor) for m in mols]
        self._donor_coords = [list(m.donor) for m in mols]
        self._trajs_donor = [m.td for m in mols]
        self._trajs_acceptor = [m.ta for m in mols]
        self._trajs_fret = [m.tf for m in mols]

    def apply_es_selection(self, keep_ids, bounds):
        """Keep only the molecules chosen in the E/S window."""
        self.e_min, self.e_max, self.s_min, self.s_max = bounds
        self._es_keep = set(keep_ids)
        self._apply_filters()
        self.refresh()

    def _map_to_donor(self, x, y):
        return _map_registered(x, y, self._registration_for_channels())

    def _registration_for_channels(self):
        """Convert physical left->right calibration into donor->acceptor."""
        matrix = _registration(self.registration_matrix)
        if matrix is None:
            return None
        normal = getattr(self, '_loaded_orient_norm', True)
        return matrix if normal else cv2.invertAffineTransform(matrix)

    def get_avg_bounds(self, current_frame, window_size, direction, max_frames):
        return avg_bounds(current_frame, window_size, direction, max_frames)

    def _detection_bounds(self):
        """Acceptor frames averaged for detection: same direction as the E/S averaging."""
        n = self.acceptor_data.num_frames
        frame = min(self.active_frame, n - 1)
        return avg_bounds(frame, self.detect_frames_spin.value(), self.avg_direction_combo.currentText(), n)

    def init_ui(self):
        main_layout = QHBoxLayout(self)

        plot_layout = QVBoxLayout()
        self.fig = Figure(figsize=(14, 10))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.mpl_connect('button_press_event', self.on_press)
        self.canvas.mpl_connect('button_release_event', self.on_release)
        self.toolbar = NavigationToolbar(self.canvas, self)
        
        plot_layout.addWidget(self.toolbar)
        plot_layout.addWidget(self.canvas)
        self.build_mosaic()
        
        slider_layout = QHBoxLayout()
        slider_layout.addWidget(QLabel("Frame Index:"))
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setMinimum(0)
        self.frame_slider.setEnabled(False)
        self.frame_slider.valueChanged.connect(self.on_frame_change)
        slider_layout.addWidget(self.frame_slider)
        
        self.frame_label = QLabel("0 / 0")
        slider_layout.addWidget(self.frame_label)
        plot_layout.addLayout(slider_layout)
        main_layout.addLayout(plot_layout, stretch=4)

        controls = QWidget()
        control_layout = QVBoxLayout(controls)
        control_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinAndMaxSize)
        self.btn_pick_file = QPushButton("Load TIF Stack File")
        self.btn_pick_file.clicked.connect(self.pick_file)
        self.btn_clear = QPushButton("Clear")
        self.btn_clear.clicked.connect(self.clear_plot)
        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.clicked.connect(self.refresh)
        
        control_layout.addWidget(self.btn_pick_file)
        control_layout.addWidget(self.btn_clear)
        control_layout.addWidget(self.btn_refresh)

        roi_group = QGroupBox("Region of Interest (ROI)")
        roi_layout = QVBoxLayout()
        self.lbl_roi_status = QLabel("ROI: Full Frame (No Filter)")
        self.lbl_roi_status.setStyleSheet("font-weight: bold; color: #2b5b84;")
        self.btn_reset_roi = QPushButton("Reset ROI")
        self.btn_reset_roi.setStyleSheet("background-color: #5b2b84; color: white; font-weight: bold;")
        self.btn_reset_roi.clicked.connect(self.reset_roi)
        roi_layout.addWidget(self.lbl_roi_status)
        roi_layout.addWidget(self.btn_reset_roi)
        roi_group.setLayout(roi_layout)
        control_layout.addWidget(roi_group)

        avg_group = QGroupBox("E/S averaging")
        avg_layout = QHBoxLayout()
        self.avg_window_spin = QSpinBox()
        self.avg_window_spin.setRange(1, 1000)
        self.avg_window_spin.setValue(5)
        self.avg_direction_combo = QComboBox()
        self.avg_direction_combo.addItems(["Forward", "Centered", "Trailing"])
        
        avg_layout.addWidget(QLabel("Frames to Avg:"))
        avg_layout.addWidget(self.avg_window_spin)
        avg_layout.addWidget(QLabel("Direction:"))
        avg_layout.addWidget(self.avg_direction_combo)
        avg_group.setLayout(avg_layout)
        control_layout.addWidget(avg_group)

        detect_group = QGroupBox("Spot detection")
        detect_layout = QGridLayout(detect_group)
        self.detect_frames_spin = QSpinBox()
        self.detect_frames_spin.setRange(1, 1000)
        self.detect_frames_spin.setValue(DETECTION_FRAMES_DEFAULT)
        self.detect_frames_spin.setToolTip(
            "Acceptor frames averaged for autodetection and for refining clicked spots, in the "
            "E/S averaging direction (Forward starts at the current frame).")
        detect_layout.addWidget(QLabel("Frames to average"), 0, 0)
        detect_layout.addWidget(self.detect_frames_spin, 0, 1)
        self.lbl_spot_status = QLabel("")
        self.lbl_spot_status.setWordWrap(True)
        detect_layout.addWidget(self.lbl_spot_status, 1, 0, 1, 2)
        control_layout.addWidget(detect_group)

        correction_group = QGroupBox("Corrections")
        correction_layout = QGridLayout(correction_group)
        self.alpha_spin = QDoubleSpinBox()
        self.alpha_spin.setRange(0, 10); self.alpha_spin.setDecimals(6)
        self.alpha_spin.setSingleStep(0.01); self.alpha_spin.setValue(self.alpha)
        self.gamma_spin = QDoubleSpinBox()
        self.gamma_spin.setRange(0.000001, 100); self.gamma_spin.setDecimals(6)
        self.gamma_spin.setSingleStep(0.05); self.gamma_spin.setValue(self.gamma)
        correction_layout.addWidget(QLabel("Alpha"), 0, 0)
        correction_layout.addWidget(self.alpha_spin, 0, 1)
        correction_layout.addWidget(QLabel("Gamma"), 1, 0)
        correction_layout.addWidget(self.gamma_spin, 1, 1)
        self.btn_estimate_corrections = QPushButton("Estimate alpha and gamma")
        self.btn_estimate_corrections.setToolTip(
            "Uses molecules whose acceptor bleaches before their donor: alpha from F/D after "
            "acceptor bleaching, gamma from the change in F and D across acceptor bleaching.")
        self.btn_estimate_corrections.clicked.connect(self.estimate_corrections_from_file)
        correction_layout.addWidget(self.btn_estimate_corrections, 2, 0, 1, 2)
        control_layout.addWidget(correction_group)

        bleach_group = QGroupBox("Photobleaching")
        bleach_layout = QGridLayout(bleach_group)
        self.bleach_window_spin = QSpinBox()
        self.bleach_window_spin.setRange(1, 51); self.bleach_window_spin.setSingleStep(2)
        self.bleach_window_spin.setValue(self.bleach_window)
        self.bleach_window_spin.setToolTip("Running-median width (odd). Also the shortest 'on' run that counts.")
        self.bleach_nsigma_spin = QDoubleSpinBox()
        self.bleach_nsigma_spin.setRange(0.5, 20.0); self.bleach_nsigma_spin.setDecimals(1)
        self.bleach_nsigma_spin.setSingleStep(0.5); self.bleach_nsigma_spin.setValue(self.bleach_nsigma)
        self.bleach_nsigma_spin.setToolTip("A dye is 'on' when its smoothed trace is this many noise sigmas above background.")
        bleach_layout.addWidget(QLabel("Median window (frames)"), 0, 0)
        bleach_layout.addWidget(self.bleach_window_spin, 0, 1)
        bleach_layout.addWidget(QLabel("On threshold (sigma)"), 1, 0)
        bleach_layout.addWidget(self.bleach_nsigma_spin, 1, 1)
        self.lbl_bleach_status = QLabel("")
        self.lbl_bleach_status.setWordWrap(True)
        bleach_layout.addWidget(self.lbl_bleach_status, 2, 0, 1, 2)
        control_layout.addWidget(bleach_group)
        self.bleach_window_spin.valueChanged.connect(self.on_bleach_settings_changed)
        self.bleach_nsigma_spin.valueChanged.connect(self.on_bleach_settings_changed)
        self.alpha_spin.valueChanged.connect(self.on_corrections_changed)
        self.gamma_spin.valueChanged.connect(self.on_corrections_changed)
        self.btn_reset_es = QPushButton("Reset E/S bounds")
        self.btn_reset_es.clicked.connect(self.reset_es_selection)

        self.btn_autodetect = QPushButton("Autodetect spots")
        self.btn_autodetect.clicked.connect(self.autodetect_spots)
        self.btn_stoic = QPushButton("Select E/S bounds")
        self.btn_stoic.clicked.connect(self.open_stoic_window)
        self.btn_hist = QPushButton("Show/save E_FRET histogram")
        self.btn_hist.clicked.connect(self.show_histogram)
        
        self.btn_batch_analyse = QPushButton("Analyse all")
        self.btn_batch_analyse.setStyleSheet("background-color: #842b5b; color: white; font-weight: bold;")
        self.btn_batch_analyse.clicked.connect(self.batch_analyse_all)

        self.batch_progress = QProgressBar()
        self.batch_progress.setValue(0)
        self.batch_progress.hide()

        self.chk_subdirs = QCheckBox("Include all subdirectories")
        self.chk_subdirs.setChecked(True)
        
        control_layout.addWidget(self.btn_autodetect)
        control_layout.addWidget(self.btn_stoic)
        control_layout.addWidget(self.btn_reset_es)
        control_layout.addWidget(self.btn_hist)
        control_layout.addWidget(self.btn_batch_analyse)
        control_layout.addWidget(self.batch_progress)
        control_layout.addWidget(self.chk_subdirs)

        temporal_group = QGroupBox("Temporal Deinterleaving (ALEX)")
        temporal_layout = QVBoxLayout()
        self.temporal_cluster = QButtonGroup(self)
        self.rb_temp_even = QRadioButton("First frame: donor excitation")
        self.rb_temp_odd = QRadioButton("First frame: acceptor excitation")
        self.rb_temp_even.setChecked(True)
        self.temporal_cluster.addButton(self.rb_temp_even); self.temporal_cluster.addButton(self.rb_temp_odd)
        temporal_layout.addWidget(self.rb_temp_even); temporal_layout.addWidget(self.rb_temp_odd)
        temporal_group.setLayout(temporal_layout)
        control_layout.addWidget(temporal_group)

        spatial_group = QGroupBox("Spatial Orientation Map (smFRET)")
        spatial_layout = QVBoxLayout()
        self.spatial_cluster = QButtonGroup(self)
        self.rb_orient_norm = QRadioButton("Left: Donor | Right: FRET/Acceptor")
        self.rb_orient_inv = QRadioButton("Left: FRET/Acceptor | Right: Donor")
        self.rb_orient_norm.setChecked(True)
        self.spatial_cluster.addButton(self.rb_orient_norm); self.spatial_cluster.addButton(self.rb_orient_inv)
        spatial_layout.addWidget(self.rb_orient_norm); spatial_layout.addWidget(self.rb_orient_inv)
        spatial_group.setLayout(spatial_layout)
        control_layout.addWidget(spatial_group)
        
        self.rb_temp_even.toggled.connect(self.on_settings_changed)
        self.rb_orient_norm.toggled.connect(self.on_settings_changed)
        
        calib_group = QGroupBox("Calibration & Registration")
        calib_layout = QVBoxLayout()
        self.btn_registration = QPushButton("Calculate Registration Matrix")
        self.btn_registration.clicked.connect(self.parent_suite.run_registration if self.parent_suite else lambda: None)
        self.btn_load_registration = QPushButton("Load Registration Matrix")
        load_registration = getattr(self.parent_suite, 'load_registration', None)
        self.btn_load_registration.setEnabled(callable(load_registration))
        if callable(load_registration):
            self.btn_load_registration.clicked.connect(load_registration)
        self.btn_clear_registration = QPushButton("Clear Registration Matrix")
        self.btn_clear_registration.clicked.connect(self.parent_suite.clear_registration if self.parent_suite else lambda: None)
        calib_layout.addWidget(self.btn_registration)
        calib_layout.addWidget(self.btn_load_registration)
        calib_layout.addWidget(self.btn_clear_registration)
        calib_group.setLayout(calib_layout)
        control_layout.addWidget(calib_group)
        
        control_layout.addWidget(QLabel("Output name"))
        self.outname_box = QLineEdit("smFRET_output.dat")
        control_layout.addWidget(self.outname_box)
        self.btn_save = QPushButton("Export FRET Data")
        self.btn_save.clicked.connect(self.save_data)
        control_layout.addWidget(self.btn_save)
        
        ck_group = QGroupBox("Chung-Kennedy Filter Configuration")
        ck_layout = QVBoxLayout()
        self.ck_yes = QRadioButton("Apply Filter View")
        self.ck_no = QRadioButton("Keep Raw Trajectory View")
        self.ck_yes.setChecked(True)
        ck_layout.addWidget(self.ck_yes); ck_layout.addWidget(self.ck_no)
        ck_group.setLayout(ck_layout)
        control_layout.addWidget(ck_group)
        self.ck_yes.setToolTip("Smooth the displayed intensities only; selection and exports use unsmoothed intensities.")
        self.ck_yes.toggled.connect(self.refresh)
        
        control_layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(325)
        scroll.setWidget(controls)
        self.sidebar_scroll = scroll
        main_layout.addWidget(scroll, stretch=1)
        self._fit_sidebar()

    def _fit_sidebar(self):
        """Make the sidebar wide enough for its widest control plus the vertical scrollbar.

        A fixed width gave a horizontal scrollbar whenever a control was wider
        (a longer label, or a larger system font).
        """
        scroll = self.sidebar_scroll
        needed = (scroll.widget().minimumSizeHint().width()
                  + scroll.verticalScrollBar().sizeHint().width() + 2 * scroll.frameWidth())
        scroll.setMinimumWidth(max(325, needed))

    def showEvent(self, event):
        # Fonts and styles are final once the tab is shown, so fit again
        super().showEvent(event)
        self._fit_sidebar()

    def selection_snapshot(self):
        return (id(self.donor_data), self.active_frame, self.alpha, self.gamma,
                tuple(tuple(c) for c in self.coords), tuple(id(t) for t in self.trajs_donor),
                self.avg_window_spin.value(), self.avg_direction_combo.currentText(),
                repr(self.registration_matrix), self.roi,
                self.bleach_window, self.bleach_nsigma)

    def reset_es_selection(self):
        """Clear the E/S selection: every molecule inside the ROI is shown again."""
        self._es_keep = None
        self.e_min = self.s_min = 0.0
        self.e_max = self.s_max = 1.0
        self._apply_filters()
        self.refresh()

    def on_corrections_changed(self, *_args):
        self.alpha, self.gamma = self.alpha_spin.value(), self.gamma_spin.value()
        if hasattr(self, 'stoic_win'):
            self.stoic_win.close()
        self.reset_es_selection()

    def on_bleach_settings_changed(self, *_args):
        """Re-detect bleaching for all molecules; E/S selections depend on it."""
        spin = self.bleach_window_spin
        if spin.value() % 2 == 0:   # the median window must be odd: show the value actually used
            blocked = spin.blockSignals(True)
            spin.setValue(spin.value() + 1 if spin.value() < spin.maximum() else spin.value() - 1)
            spin.blockSignals(blocked)
        self.bleach_window = spin.value()
        self.bleach_nsigma = self.bleach_nsigma_spin.value()
        if hasattr(self, 'stoic_win'):
            self.stoic_win.close()
        _annotate_bleaching([m.td for m in self._molecules], [m.ta for m in self._molecules],
                            [m.tf for m in self._molecules], self.bleach_window, self.bleach_nsigma)
        self.reset_es_selection()

    def _update_spot_status(self):
        if not self._molecules:
            self.lbl_spot_status.setText(self._spot_note)
            return
        shown = len(self._coords)
        text = f"{len(self._molecules)} molecules"
        if shown != len(self._molecules):
            text += f" ({shown} shown after ROI/E-S filters)"
        self.lbl_spot_status.setText(text + (f". {self._spot_note}" if self._spot_note else "."))

    def _update_bleach_status(self):
        if not self.trajs_donor:
            self.lbl_bleach_status.setText("")
            return
        n = len(self.trajs_donor)
        n_frames = len(self.trajs_donor[0].intensity)
        acc_first = sum(t.acceptor_bleach < t.donor_bleach for t in self.trajs_donor)
        don_first = sum(t.donor_bleach < t.acceptor_bleach for t in self.trajs_donor)
        unbleached = sum(min(t.donor_bleach, t.acceptor_bleach) >= n_frames for t in self.trajs_donor)
        no_fret = sum(not _fret_mask(t).any() for t in self.trajs_donor)
        pre_frames = sum(_fret_end(t) for t in self.trajs_donor)
        blink_frames = pre_frames - sum(int(_fret_mask(t).sum()) for t in self.trajs_donor)
        blink_pct = 100.0 * blink_frames / pre_frames if pre_frames else 0.0
        self.lbl_bleach_status.setText(
            f"{n} molecules: acceptor bleached first {acc_first}, donor first {don_first}, "
            f"neither {unbleached}; no usable frames {no_fret}. "
            f"{blink_pct:.1f}% of pre-bleach frames masked as blinks.")

    def estimate_corrections_from_file(self):
        if not self.trajs_donor:
            show_popup(self, "No molecules", "Autodetect or pick spots first.", critical=True)
            return
        r = estimate_corrections(self.trajs_donor, self.trajs_acceptor, self.trajs_fret, alpha=self.alpha)
        basis = (f"Based on {r.n_acceptor_first} of {r.n_molecules} molecules whose acceptor "
                 f"bleached before the donor.")
        if r.alpha is None and r.gamma is None:
            show_popup(self, "Cannot estimate corrections",
                       basis + "\nNone had clear enough donor-only and FRET segments. Both need "
                       "acceptor bleaching well before donor bleaching within the movie.", critical=True)
            return
        lines = []
        if r.alpha is not None:
            lines.append(f"Alpha (donor leakage): {r.alpha:.4f} from {r.alpha_n} molecules "
                         f"(interquartile range {r.alpha_iqr[0]:.4f} to {r.alpha_iqr[1]:.4f})")
            if r.alpha < 0:
                lines.append("  Negative estimate (leakage indistinguishable from 0): 0 will be applied, "
                             "and gamma was calculated with 0.")
        else:
            lines.append("Alpha: not enough donor-only data; current value kept.")
        if r.gamma is not None:
            lines.append(f"Gamma: {r.gamma:.4f} from {r.gamma_n} molecules "
                         f"(interquartile range {r.gamma_iqr[0]:.4f} to {r.gamma_iqr[1]:.4f}), "
                         f"using alpha = {r.alpha_used_for_gamma:.4f}")
        else:
            lines.append("Gamma: no molecule showed a clear donor increase on acceptor bleaching; current value kept.")
        if min(r.alpha_n or 99, r.gamma_n or 99) < 10:
            lines.append("Fewer than 10 molecules contributed: treat these values with caution.")
        answer = QMessageBox.question(
            self, "Estimated corrections",
            basis + "\n\n" + "\n".join(lines) + "\n\nApply these values?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        for spin, value in ((self.alpha_spin, r.alpha), (self.gamma_spin, r.gamma)):
            if value is not None:
                blocked = spin.blockSignals(True)
                spin.setValue(max(spin.minimum(), min(spin.maximum(), value)))
                spin.blockSignals(blocked)
        self.on_corrections_changed()

    def build_mosaic(self):
        for selector in self.roi_selectors:
            selector.disconnect_events()
        self.fig.clear()
        mosaic = [['image1', 'image2', 'image3'],
                  ['plot1', 'plot1', 'plot1'],
                  ['plot2', 'plot2', 'plot2'],
                  ['plot3', 'plot3', 'plot3'],
                  ['plot4', 'plot4', 'plot4']]
        self.ax_dict = self.fig.subplot_mosaic(mosaic, gridspec_kw={'height_ratios': [5, 1, 1, 1, 1]})
        self.fig.subplots_adjust(left=0.06, right=0.92, top=0.96, bottom=0.06, hspace=0.35, wspace=0.15)
        self.donor_im, self.acc_im, self.fret_im = self.ax_dict['image1'], self.ax_dict['image2'], self.ax_dict['image3']
        self.iplot_donor, self.iplot_acceptor, self.iplot_fret = self.ax_dict['plot1'], self.ax_dict['plot2'], self.ax_dict['plot3']
        self.plot_efret = self.ax_dict['plot4']
        self.cb1 = self.cb2 = self.cb3 = None
        self.apply_plot_labels()

        self.roi_selectors = []
        for ax in [self.donor_im, self.acc_im, self.fret_im]:
            rs = RectangleSelector(
                ax, self._on_roi_select, useblit=False, button=[1],
                minspanx=5, minspany=5, interactive=False,
                props=dict(facecolor='cyan', edgecolor='cyan', alpha=0.25, fill=True)
            )
            self.roi_selectors.append(rs)

        self.canvas.draw_idle()

    def _on_roi_select(self, eclick, erelease):
        if eclick is None or erelease is None or any(v is None for v in (eclick.xdata, eclick.ydata, erelease.xdata, erelease.ydata)): return
        x1, y1 = float(eclick.xdata), float(eclick.ydata)
        x2, y2 = float(erelease.xdata), float(erelease.ydata)

        if abs(x2 - x1) < 3 or abs(y2 - y1) < 3: return
        ax = eclick.inaxes

        if ax == self.donor_im and self.registration_matrix is not None:
            try:
                pts = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]])
                mapped_pts = np.array([np.dot(self._registration_for_channels(), p)[:2] for p in pts])
                xmin, xmax = float(np.min(mapped_pts[:, 0])), float(np.max(mapped_pts[:, 0]))
                ymin, ymax = float(np.min(mapped_pts[:, 1])), float(np.max(mapped_pts[:, 1]))
            except Exception:
                xmin, xmax, ymin, ymax = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
        else:
            xmin, xmax, ymin, ymax = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)

        if self.acceptor_data is not None:
            max_x, max_y = self.acceptor_data.frame_size[0], self.acceptor_data.frame_size[1]
            xmin, xmax = max(0.0, min(xmin, max_x)), max(0.0, min(xmax, max_x))
            ymin, ymax = max(0.0, min(ymin, max_y)), max(0.0, min(ymax, max_y))

        self.roi = (xmin, xmax, ymin, ymax)
        self.lbl_roi_status.setText(f"ROI Active:\nX: [{xmin:.1f}, {xmax:.1f}]\nY: [{ymin:.1f}, {ymax:.1f}]")
        # A new ROI changes which molecules are shown, so the E/S selection is reset
        self.reset_es_selection()

    def reset_roi(self):
        """Remove the ROI; molecules outside it are shown again (E/S selection reset too)."""
        self.roi = None
        self.lbl_roi_status.setText("ROI: Full Frame (No Filter)")
        self.reset_es_selection()

    def apply_plot_labels(self):
        self.iplot_donor.set_ylabel(r"Donor (x10$^3$)")
        self.iplot_acceptor.set_ylabel(r"Acceptor (x10$^3$)")
        self.iplot_fret.set_ylabel(r"FRET (x10$^3$)")
        self.plot_efret.set_ylabel("Corrected E_FRET")
        self.plot_efret.set_xlabel("Frame number")

    def on_settings_changed(self):
        if self._busy:
            return
        if self.source_fname:
            if not self.get_data(self.source_fname): return
            # The old ROI and spots belong to the previous channel layout
            self.roi = None
            self.lbl_roi_status.setText("ROI: Full Frame (No Filter)")
            self.clear_plot(); self.update_ui_limits(); self.draw_images()

    def pick_file(self):
        if self._busy or (self.worker is not None and self.worker.isRunning()): return
        fname, _ = QFileDialog.getOpenFileName(self, "Open TIF Stack", filter="TIFF Files (*.tif *.tiff *.TIF *.TIFF)")
        if not fname: return
        self.load_file(fname, reset_suite=True)

    def load_file(self, fname, reset_suite=False):
        """Load a TIFF stack into this tab; also used for a file given on the command line.

        reset_suite clears the other tabs as an interactive load does. It is off
        by default because the studio loads a command-line file into every tab
        in turn, and resetting here would clear the tabs loaded before this one.
        """
        if self._busy or (self.worker is not None and self.worker.isRunning()):
            return False
        old_name = self.params.name
        self.params.name = str(Path(fname).with_suffix(''))
        if not self.get_data(fname):
            self.params.name = old_name
            return False
        loaded = (self.donor_data, self.acceptor_data, self.fret_data)
        if reset_suite and self.parent_suite: self.parent_suite.reset_entire_suite()
        self.donor_data, self.acceptor_data, self.fret_data = loaded
        self.source_fname = fname
        self.params.name = str(Path(fname).with_suffix(''))
        self.roi = None
        self.lbl_roi_status.setText("ROI: Full Frame (No Filter)")
        self._spot_note = ""
        self.clear_plot()
        self.update_ui_limits()
        self.draw_images()
        return True

    def _build_pystachio_image(self, numpy_array, fname=None):
        return _make_image(numpy_array)

    def get_data(self, fname, orient_norm=None, temp_even=None):
        if not MODULES_LOADED: return
        try:
            orient = self.rb_orient_norm.isChecked() if orient_norm is None else orient_norm
            even = self.rb_temp_even.isChecked() if temp_even is None else temp_even
            
            raw_stack = tf.imread(fname)
            if raw_stack.ndim != 3 or raw_stack.shape[0] < 2 or raw_stack.shape[2] % 2:
                raise ValueError("Expected (frames, height, even width) TIFF with at least two frames.")
            if raw_stack.shape[0] % 2:
                raise ValueError("Odd frame count: trim the incomplete ALEX cycle before import.")
            _check_pixel_range(raw_stack)
            mid_x = raw_stack.shape[2] // 2
            
            ch_left, ch_right = raw_stack[:, :, :mid_x], raw_stack[:, :, mid_x:]
            path_donor, path_acceptor_fret = (ch_left, ch_right) if orient else (ch_right, ch_left)
            
            if even:
                donor, fret, acc = path_donor[0::2], path_acceptor_fret[0::2], path_acceptor_fret[1::2]
            else:
                donor, fret, acc = path_donor[1::2], path_acceptor_fret[1::2], path_acceptor_fret[0::2]
                
            min_len = min(len(donor), len(acc), len(fret))
            donor_data = self._build_pystachio_image(np.ascontiguousarray(donor[:min_len]), fname)
            acceptor_data = self._build_pystachio_image(np.ascontiguousarray(acc[:min_len]), fname)
            fret_data = self._build_pystachio_image(np.ascontiguousarray(fret[:min_len]), fname)
            self.donor_data, self.acceptor_data, self.fret_data = donor_data, acceptor_data, fret_data
            self._loaded_orient_norm = bool(orient)
            return True
        except Exception as e:
            if orient_norm is None: 
                show_popup(self, "Dataset Import Failure", f"Failed to slice unified TIFF stack:\n{e}", critical=True)
            else:
                raise e

    def update_ui_limits(self):
        if self.donor_data is not None:
            self.frame_slider.setMinimum(0)
            self.frame_slider.setMaximum(self.donor_data.num_frames - 1)
            self.frame_slider.setValue(0); self.frame_slider.setEnabled(True)

    def on_frame_change(self, val):
        self.active_frame = val; self.draw_images()

    def draw_images(self):
        if self.donor_data is None: return
        
        for ax in [self.donor_im, self.acc_im, self.fret_im]:
            for img in list(ax.images): img.remove()
            for col in list(ax.collections): col.remove()
            retained = [a for selector in self.roi_selectors if selector.ax is ax for a in selector.artists]
            for patch in list(ax.patches):
                if patch not in retained: patch.remove()
            for line in list(ax.lines):
                if line not in retained: line.remove()
                
        f_idx = self.active_frame
        
        im1 = self.donor_im.imshow(self.donor_data[f_idx].as_image(), cmap='Greys_r')
        self.donor_im.set_xticks([]); self.donor_im.set_yticks([]); self.donor_im.set_title("Donor Channel Stack")
        im2 = self.acc_im.imshow(self.acceptor_data[f_idx].as_image(), cmap='Greys_r')
        self.acc_im.set_xticks([]); self.acc_im.set_yticks([]); self.acc_im.set_title("Acceptor Channel Stack")
        im3 = self.fret_im.imshow(self.fret_data[f_idx].as_image(), cmap='Greys_r')
        self.fret_im.set_xticks([]); self.fret_im.set_yticks([]); self.fret_im.set_title("FRET Channel Stack")
        
        self.cb1 = self.fig.colorbar(im1, ax=self.donor_im) if self.cb1 is None else self.cb1.update_normal(im1) or self.cb1
        self.cb2 = self.fig.colorbar(im2, ax=self.acc_im) if self.cb2 is None else self.cb2.update_normal(im2) or self.cb2
        self.cb3 = self.fig.colorbar(im3, ax=self.fret_im) if self.cb3 is None else self.cb3.update_normal(im3) or self.cb3
        
        self.frame_label.setText(f"Index: {f_idx} / {self.frame_slider.maximum()}")
        max_x, max_y = self.donor_data.frame_size[0], self.donor_data.frame_size[1]
        
        for coord in self.coords:
            ax_c, ay_c = float(coord[0]), float(coord[1])
            self.acc_im.scatter(ax_c, ay_c, marker='x', color='r')
            self.fret_im.scatter(ax_c, ay_c, marker='x', color='r')
            
            dx, dy = self._map_to_donor(ax_c, ay_c)
            if 0 <= dx < max_x and 0 <= dy < max_y:
                self.donor_im.scatter(dx, dy, marker='x', color='r')

        if self.roi is not None:
            xmin, xmax, ymin, ymax = self.roi
            w, h = xmax - xmin, ymax - ymin
            
            self.acc_im.add_patch(patches.Rectangle((xmin, ymin), w, h, linewidth=1.5, edgecolor='cyan', facecolor='none', linestyle='--'))
            self.fret_im.add_patch(patches.Rectangle((xmin, ymin), w, h, linewidth=1.5, edgecolor='cyan', facecolor='none', linestyle='--'))

            if self.registration_matrix is not None:
                try:
                    M_inv = cv2.invertAffineTransform(self._registration_for_channels())
                    M_inv_homo = np.vstack([M_inv, [0, 0, 1]])
                    pts = np.array([[xmin, ymin, 1.0], [xmax, ymin, 1.0], [xmax, ymax, 1.0], [xmin, ymax, 1.0]])
                    mapped_pts = np.dot(pts, M_inv_homo.T)[:, :2]
                    self.donor_im.add_patch(patches.Polygon(mapped_pts, closed=True, fill=False, edgecolor='cyan', linestyle='--', linewidth=1.5))
                except Exception:
                    self.donor_im.add_patch(patches.Rectangle((xmin, ymin), w, h, linewidth=1.5, edgecolor='cyan', facecolor='none', linestyle='--'))
            else:
                self.donor_im.add_patch(patches.Rectangle((xmin, ymin), w, h, linewidth=1.5, edgecolor='cyan', facecolor='none', linestyle='--'))

        self.canvas.draw_idle()

    def refresh(self):
        if self.donor_data is None: return
        self.draw_images()
        self.iplot_donor.clear(); self.iplot_acceptor.clear(); self.iplot_fret.clear(); self.plot_efret.clear()
        self.apply_plot_labels()
        
        self._update_bleach_status()
        self._update_spot_status()
        if len(self.trajs_donor) == 0:
            self.canvas.draw_idle(); return

        num_frames = self.donor_data.num_frames
        max_display = min(len(self.trajs_donor), 50)
        frames = np.arange(num_frames)

        for traj in range(max_display):
            tdonor = np.array(self.trajs_donor[traj].intensity)
            tacc = np.array(self.trajs_acceptor[traj].intensity)
            tfret = np.array(self.trajs_fret[traj].intensity)
            end = min(_fret_end(self.trajs_donor[traj]), num_frames)

            if self.ck_yes.isChecked() and num_frames >= 5:
                try:
                    # The supplied backend leaves its final output sample unset.
                    # Pad once, then remove that extra output: retain all real frames.
                    with np.errstate(divide='ignore', invalid='ignore'):
                        candidate = [np.asarray(postprocessing.chung_kennedy_filter(
                            np.r_[x, x[-1]], 5, 1)[0][:-1], dtype=float)
                                     for x in (tdonor, tacc, tfret)]
                    if all(x.shape == (num_frames,) and np.isfinite(x).all() for x in candidate):
                        tdonor, tacc, tfret = candidate
                except (ValueError, IndexError, FloatingPointError):
                    pass  # Display-only; retain all three raw traces together.

            # Pre-bleach frames solid, post-bleach frames faint in the same colour.
            # The post-bleach line starts one frame early so the trace is continuous.
            for ax, trace in ((self.iplot_donor, tdonor), (self.iplot_acceptor, tacc), (self.iplot_fret, tfret)):
                y = trace[:num_frames] / 10**3
                line, = ax.plot(frames[:end], y[:end], alpha=0.7)
                if end < num_frames:
                    post = max(end - 1, 0)
                    ax.plot(frames[post:], y[post:], color=line.get_color(), alpha=0.3, lw=0.8)

            # E is only meaningful while both dyes are on: gaps mark masked blinks
            with np.errstate(divide='ignore', invalid='ignore'):
                e, _ = corrected_es(tdonor, tacc, tfret, self.alpha, self.gamma)
            e = np.array(e, dtype=float, ndmin=1)
            e[~_fret_mask(self.trajs_donor[traj])] = np.nan
            self.plot_efret.plot(frames[:end], e[:end], alpha=0.7)

        for ax in (self.iplot_donor, self.iplot_acceptor, self.iplot_fret, self.plot_efret):
            ax.set_xlim(0, max(num_frames - 1, 1))
        self.canvas.draw_idle()

    def clear_plot(self):
        self._clear_molecules()
        self.refresh()

    def _measure(self, acceptor_coords, params):
        """Measure molecules in the loaded movie with the given photometry settings."""
        return measure_molecules(acceptor_coords, self._map_to_donor, self.donor_data, self.acceptor_data,
                                 self.fret_data, params, self.bleach_window, self.bleach_nsigma)

    def on_press(self, event):
        if event.inaxes in [self.donor_im, self.acc_im, self.fret_im]:
            self._press_pos, self._press_axes = (event.xdata, event.ydata), event.inaxes
        else:
            self._press_pos = self._press_axes = None

    def on_release(self, event):
        try:
            self._on_release_impl(event)
        except Exception as exc:
            show_popup(self, "Spot extraction failed", str(exc), critical=True)

    def _click_problem(self, refined, click_xy, params):
        """Why a clicked spot should not be added, or None if it is fine."""
        cx, cy = float(refined.positions[0][0]), float(refined.positions[0][1])
        snr, cutoff = float(refined.snr[0]), float(params.snr_filter_cutoff)
        radius = float(params.inner_mask_radius)
        if not (np.isfinite(cx) and np.isfinite(cy)):
            return "No spot found here: the centre refinement failed."
        if not snr > cutoff:
            return (f"No spot found here: its signal-to-noise ratio ({snr:.2f}) is not above the tracking "
                    f"cutoff (snr_filter_cutoff = {cutoff:g}).")
        if not refined.converged[0]:
            return "No spot found here: the centre refinement did not converge."
        drift = float(np.hypot(cx - click_xy[0], cy - click_xy[1]))
        if drift > radius:
            return (f"The spot centre was found {drift:.1f} px from where you clicked, more than the mask radius "
                    f"({radius:g} px), probably on a neighbouring spot. Click closer to the spot's centre.")
        min_sep = 2 * radius
        for m in self._molecules:
            d = float(np.hypot(cx - m.acceptor[0], cy - m.acceptor[1]))
            if d < min_sep:
                return (f"This spot is {d:.1f} px from molecule {m.id}. Spots closer than {min_sep:g} px "
                        "(two mask radii) would share pixels in their intensity measurements.")
        if not _in_roi(cx, cy, self.roi):
            return "The spot lies outside the active ROI."
        return None

    def _on_release_impl(self, event):
        if self._busy: return
        if not self.donor_data or not MODULES_LOADED or self._press_pos is None or event.inaxes != self._press_axes: return
        if event.xdata is None or event.ydata is None or None in self._press_pos: return
        mode = getattr(self.toolbar, 'mode', ''); mode = mode.value if hasattr(mode, 'value') else mode
        if mode != "": return
            
        px, py = self._press_pos
        if np.hypot(event.xdata - px, event.ydata - py) >= 3.0: return
        
        ix, iy = float(event.xdata), float(event.ydata)
        max_x, max_y = self.donor_data.frame_size[0], self.donor_data.frame_size[1]
        
        if event.inaxes == self.donor_im and self.registration_matrix is not None:
            mapped = np.dot(self._registration_for_channels(), np.array([ix, iy, 1.0]))[:2]
            ix, iy = float(mapped[0]), float(mapped[1])
            
        if not (0 <= ix < max_x and 0 <= iy < max_y): return

        # Same tracking settings as autodetect and batch, for refinement and photometry
        try:
            params = self._current_tracking_params()
        except Exception as exc:
            show_popup(self, "Invalid tracking settings", str(exc), critical=True)
            return

        # Refine on the same averaged image autodetect uses, starting from the
        # nearest intensity peak as autodetect does (see _snap_to_peak)
        d_start, d_end = self._detection_bounds()
        detection = _detection_image(self.acceptor_data, d_start, d_end)
        start = _snap_to_peak(detection.pixel_data[0], ix, iy, float(params.inner_mask_radius))
        if start is None:
            show_popup(self, "Spot not added",
                       f"No spot found here: there is no intensity peak within {float(params.inner_mask_radius):g} px "
                       "(the mask radius) of where you clicked.")
            return
        refined = spots.Spots(frame=self.active_frame)
        refined.set_positions([list(start)]); refined.num_spots = 1
        refined.refine_centres(detection, params)
        problem = self._click_problem(refined, (ix, iy), params)
        if problem:
            show_popup(self, "Spot not added", problem)
            return
        new_xy = [float(refined.positions[0][0]), float(refined.positions[0][1])]

        sig = _photometry_signature(params)
        if self._molecules and sig != self._photometry_sig:
            # Settings changed since the existing spots were measured: re-measure all
            # of them so every trace in the tab uses the same photometry.
            old, old_sig = self._molecules, self._photometry_sig
            measured = self._measure([m.acceptor for m in old] + [new_xy], params)
            if len(old) not in measured.kept_index:
                note = " The new spot was not added: its measurement box would cross an image edge."
            else:
                note = ""
            molecules = []
            for k, i in enumerate(measured.kept_index):
                mol_id = old[i].id if i < len(old) else self._next_id
                molecules.append(self._make_molecule(mol_id, measured, k))
            self._set_molecules(molecules, params)
            self._spot_note = ""
            show_popup(self, "Spots re-measured",
                       f"The photometry settings (subarray_halfwidth, inner_mask_radius) are now {sig}, not the "
                       f"{old_sig} used for the existing spots, so all {len(old)} existing spots were re-measured with "
                       f"the current settings.{note}"
                       + (f" {measured.n_edge - (1 if note else 0)} existing spots were dropped at the image edge."
                          if measured.n_edge - (1 if note else 0) > 0 else ""))
        else:
            measured = self._measure([new_xy], params)
            if not measured.acceptor:
                show_popup(self, "Spot not added",
                           "Its intensity measurement box would cross an image edge in the acceptor channel "
                           "or, after registration, the donor channel.")
                return
            molecules = self._molecules + [self._make_molecule(self._next_id, measured, 0)]
            self._set_molecules(molecules, params)   # adding a spot resets the E/S selection, as before
        self.refresh()

    def _current_tracking_params(self):
        """Read and validate the tracking controls before starting analysis."""
        if self.parent_suite and hasattr(self.parent_suite, 'main_analysis_tab'):
            return self.parent_suite.main_analysis_tab.fetch_params_from_ui()
        return copy.deepcopy(self.params)

    def _worker_key(self):
        """What autodetection results depend on; if any change during a run, results are discarded."""
        return (id(self.donor_data), getattr(self, '_loaded_orient_norm', True),
                repr(self.registration_matrix), self.roi)

    def _set_busy(self, busy):
        """Lock controls that change the spots or data while autodetection runs."""
        self._busy = busy
        for widget in (self.btn_pick_file, self.btn_clear, self.btn_autodetect,
                       self.rb_temp_even, self.rb_temp_odd, self.rb_orient_norm, self.rb_orient_inv):
            widget.setEnabled(not busy)
        for selector in self.roi_selectors:
            selector.set_active(not busy)
        if not busy:
            self.btn_autodetect.setText("Autodetect spots")

    def autodetect_spots(self):
        if not self.donor_data or not MODULES_LOADED: return
        if self._busy or (self.worker is not None and self.worker.isRunning()): return
        try:
            track_params = self._current_tracking_params()
            _check_detection_model(track_params)
        except Exception as exc:
            show_popup(self, "Invalid tracking settings", str(exc), critical=True)
            return
        
        try:
            _registration(self.registration_matrix)
        except ValueError as exc:
            show_popup(self, "Registration error", str(exc), critical=True)
            return
        d_start, d_end = self._detection_bounds()
        self._worker_snapshot = self._worker_key()
        self._set_busy(True)
        self.worker = FullAnalysisWorker(self.acceptor_data, self.donor_data, self.fret_data, self.active_frame, track_params, self._registration_for_channels(), roi=self.roi,
                                          bleach_window=self.bleach_window, bleach_nsigma=self.bleach_nsigma,
                                          detect_bounds=(d_start, d_end))
        self.worker.progress.connect(self.btn_autodetect.setText)
        self.worker.result_ready.connect(self._on_analysis_finished)
        self.worker.start()

    def _on_analysis_finished(self, result):
        self._set_busy(False)
        if self._worker_snapshot != self._worker_key():
            show_popup(self, "Autodetect results discarded",
                       "The data, channel layout, registration or ROI changed while autodetection was "
                       "running, so its results no longer apply. Run autodetect again.")
            return
        if result.error:
            show_popup(self, "Autodetect Error", f"Error during spot processing:\n{result.error}", critical=True)
            return
        d_start, d_end = result.detect_bounds
        frames_text = f"frame {d_start}" if d_end - d_start == 1 else f"frames {d_start}-{d_end - 1}"
        if result.featureless:
            show_popup(self, "Autodetect",
                       f"The detection image (mean of acceptor {frames_text}) is blank, constant or saturated, "
                       "so the tophat detector found no background to set its threshold from. No spots detected.")
            return
        m = result.molecules
        edge_text = (f" {m.n_edge} detected spots were dropped because their measurement box would cross an "
                     "image edge (acceptor channel, or donor channel after registration)." if m and m.n_edge else "")
        if m is None or not m.acceptor:
            show_popup(self, "Autodetect", "No valid spots found in the acceptor channel (or active ROI)." + edge_text)
            return
        # Bleach settings may have changed while the worker ran
        _annotate_bleaching(m.trajs_d, m.trajs_a, m.trajs_f, self.bleach_window, self.bleach_nsigma)
        self._set_molecules([self._make_molecule(k, m, k) for k in range(len(m.acceptor))], result.params)
        self._spot_note = f"Detected on the mean of acceptor {frames_text}." + edge_text
        self.refresh()

    def open_stoic_window(self):
        if not self.trajs_donor:
            show_popup(self, "Error", "No spots/trajectories available.", critical=True)
            return
        self.stoic_win = StoichiometryWindow(self); self.stoic_win.show()

    def show_histogram(self):
        if not self.trajs_donor:
            show_popup(self, "Error", "No spots available to build histogram.", critical=True)
            return
            
        win_size = self.avg_window_spin.value()
        direction = self.avg_direction_combo.currentText()
        max_f = self.donor_data.num_frames if self.donor_data else 0
        start_idx, end_idx = self.get_avg_bounds(self.active_frame, win_size, direction, max_f)
        
        # Same pre-bleach window and E/S bounds as the E/S selection and batch export
        e_vals = []
        for td, ta, tf in zip(self.trajs_donor, self.trajs_acceptor, self.trajs_fret):
            e_avg, s_avg = _window_es(td, ta, tf, start_idx, end_idx, self.alpha, self.gamma)
            if self.e_min <= e_avg <= self.e_max and self.s_min <= s_avg <= self.s_max:
                e_vals.append(e_avg)

        if not e_vals:
            show_popup(self, "No FRET data", "No molecule has unbleached frames in the averaging window "
                       "within the E/S bounds. Try an earlier frame or a different window.")
            return
            
        rootname = str(Path(self.source_fname).parent) if self.params.name else os.path.dirname(self.source_fname)
        self.hist_win = HistogramWindow(self, e_vals, self.active_frame, os.path.join(rootname, f"EFRET_hist_frame_{self.active_frame}.png"))
        self.hist_win.show()

    def save_data(self):
        """Write the per-frame export and a per-molecule <name>_summary.tsv beside it."""
        if not self.source_fname or not self.trajs_donor: return
        name = self.outname_box.text().strip()
        if not name or Path(name).name != name or name in ('.', '..'):
            show_popup(self, "Invalid filename", "Enter a filename without a directory.", critical=True)
            return
        destination = Path(self.source_fname).parent / name
        if destination.suffix.lower() in ('.tif', '.tiff'):
            show_popup(self, "Invalid filename", "Export text data with a .dat, .txt or .tsv extension.", critical=True)
            return
        summary_name = Path(name).stem + "_summary.tsv"
        summary_destination = destination.parent / summary_name
        try:
            if not (len(self.coords) == len(self._donor_coords) == len(self.trajs_donor)
                    == len(self.trajs_acceptor) == len(self.trajs_fret)):
                raise ValueError('Coordinate and channel trajectory counts differ.')
            hw, radius = self._photometry_sig if self._photometry_sig else ("?", "?")
            start_idx, end_idx = self.get_avg_bounds(self.active_frame, self.avg_window_spin.value(),
                                                     self.avg_direction_combo.currentText(), self.donor_data.num_frames)
            bounds = (self.e_min, self.e_max, self.s_min, self.s_max)
            with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.smfret_export_') as temp:
                output = Path(temp) / name
                with output.open('w', newline='', encoding='utf-8') as handle:
                    handle.write(f'# alpha={self.alpha}; gamma={self.gamma}; beta=1; direct excitation=0\n')
                    handle.write('# E=(F-alpha*D)/(F-alpha*D+gamma*D); S=(F-alpha*D+gamma*D)/(F-alpha*D+gamma*D+A)\n')
                    handle.write('# Background-subtracted input; raw intensities unchanged; CK display-only; undefined ratios=NaN\n')
                    handle.write(f'# Photobleaching/blinking: running median {self.bleach_window} frames, threshold {self.bleach_nsigma} sigma. '
                                 'All frames written; E_FRET and S are NaN except in usable frames.\n')
                    handle.write('# Segment: pre_bleach = usable (before the first bleaching event minus one frame, both dyes on, '
                                 'not next to a dark frame); blink = before bleaching but masked; post_bleach = after bleaching\n')
                    handle.write('# Bleach frame = first dark frame; equals the frame count if no bleaching was seen\n')
                    handle.write('# Traj_ID: fixed molecule ID within this file (not consecutive after ROI or E/S filtering); '
                                 f'one row per molecule in {summary_name}\n')
                    handle.write('# X_Coord/Y_Coord: acceptor-channel pixels (x = column, y = row); donor positions are in the summary file\n')
                    handle.write(f'# Donor channel on the {"left" if getattr(self, "_loaded_orient_norm", True) else "right"}; '
                                 f'registration: {_registration_description(self.registration_matrix)}\n')
                    handle.write(f'# Photometry: subarray_halfwidth={hw}, inner_mask_radius={radius}. {self._spot_note}\n')
                    writer = csv.writer(handle, delimiter='\t')
                    writer.writerow(('Frame','Traj_ID','X_Coord','Y_Coord','Donor_Int','Acceptor_Int','FRET_Int','E_FRET','S',
                                     'Segment','Donor_Bleach_Frame','Acceptor_Bleach_Frame'))
                    for (x, y), d, a, f in zip(self.coords, self.trajs_donor, self.trajs_acceptor, self.trajs_fret):
                        if not (len(d.intensity) == len(a.intensity) == len(f.intensity) == self.donor_data.num_frames):
                            raise ValueError('Channel trace lengths differ from the dataset.')
                        e, st = _frame_es(d, a, f, self.alpha, self.gamma)
                        for frame in range(len(e)):
                            writer.writerow((frame,d.id,x,y,d.intensity[frame],a.intensity[frame],f.intensity[frame],e[frame],st[frame],
                                             _segment(d, frame), d.donor_bleach, d.acceptor_bleach))
                summary = Path(temp) / summary_name
                with summary.open('w', newline='', encoding='utf-8') as handle:
                    # Plain table, no comment lines, so it loads directly for plotting
                    writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
                    writer.writerow(MOLECULE_COLUMNS)
                    for acc_xy, don_xy, d, a, f in zip(self.coords, self._donor_coords, self.trajs_donor,
                                                       self.trajs_acceptor, self.trajs_fret):
                        writer.writerow(_molecule_row(d.id, acc_xy, don_xy, d, a, f, start_idx, end_idx,
                                                      self.alpha, self.gamma, bounds))
                output.replace(destination)
                summary.replace(summary_destination)
            show_popup(self,"Export Success",f'Exported to: {destination}\nPer-molecule summary: {summary_destination}')
        except Exception as exc:
            show_popup(self,"Export Failure",str(exc),critical=True)

    def batch_analyse_all(self):
        if self.batch_worker is not None and self.batch_worker.isRunning(): return
        directory = QFileDialog.getExistingDirectory(
            self, "Select directory for smFRET analysis",
            os.path.dirname(self.source_fname) if self.source_fname else
            getattr(self.parent_suite, 'working_dir', ''),
        )
        if not directory: return
        files_to_process = find_batch_files(directory, self.chk_subdirs.isChecked())

        if not files_to_process:
            show_popup(self, "Batch Analysis", "No valid TIF files found to process.")
            return

        try:
            track_params = self._current_tracking_params()
            _check_detection_model(track_params)
        except Exception as exc:
            show_popup(self, "Invalid tracking settings", str(exc), critical=True)
            return

        try:
            _registration(self.registration_matrix)
        except ValueError as exc:
            show_popup(self, "Registration error", str(exc), critical=True)
            return
        self.btn_batch_analyse.setEnabled(False)
        self.btn_batch_analyse.setText("Processing...")
        
        self.batch_progress.setMaximum(len(files_to_process))
        self.batch_progress.setValue(0)
        self.batch_progress.show()
        
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        
        win_size = self.avg_window_spin.value()
        direction = self.avg_direction_combo.currentText()
        orient_norm = self.rb_orient_norm.isChecked()
        temp_even = self.rb_temp_even.isChecked()
        
        self.batch_worker = BatchWorker(self, files_to_process, directory, track_params, win_size, direction, orient_norm, temp_even,
                                        n_detect=self.detect_frames_spin.value())
        self.batch_worker.progress.connect(self.batch_progress.setValue)
        self.batch_worker.result_ready.connect(self._on_batch_finished)
        self.batch_worker.error.connect(self._on_batch_error)
        self.batch_worker.start()

    def _on_batch_finished(self, directory):
        self._restore_batch_state()
        show_popup(self, "Batch Analysis Completed", f"Successfully exported consolidated files to:\n{directory}")

    def _on_batch_error(self, err_trace):
        self._restore_batch_state()
        show_popup(self, "Pipeline Failure", f"Batch tracking error:\n\n{err_trace}", critical=True)
        
    def _restore_batch_state(self):
        self.btn_batch_analyse.setEnabled(True)
        self.btn_batch_analyse.setText("Analyse all")
        self.batch_progress.hide()
        QApplication.restoreOverrideCursor()
        
        # Batch state is isolated; there is no live state to restore.
        if self.source_fname: self.params.name = str(Path(self.source_fname).with_suffix(""))
        self.refresh()

    def closeEvent(self, event):
        if any(worker is not None and worker.isRunning() for worker in (self.worker, self.batch_worker)):
            show_popup(self, "Analysis running", "Wait for analysis to finish before closing this tab.")
            event.ignore()
        else:
            event.accept()
