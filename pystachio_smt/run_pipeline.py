#!/usr/bin/env python3
"""
Automated PySTACHIO Processing Pipeline with Subfolder & Multi-Channel Config Support

Features:
  - Directly imports sibling modules (pystachio_smt, fields_of_view, preprocess) from the
    same package directory without hardcoded paths or subprocess overhead.
  - Safe Windows path globbing supporting wildcards across subdirectories.
  - Upfront discovery and summary printout of all matched FL and BF pairs for easy debugging.
  - Explicit debug logging for file pattern matching and path lookups.
  - Supports channel-specific configuration files (--config-left and --config-right) for
    independent tracking/postprocessing parameters per channel.
  - Strips inline comments from stage-isolated config files (.temp_{config_stem}_{task}_config.txt)
    so PySTACHIO can cleanly parse floats/ints/bools without KeyError crashes.
  - Passes local relative video filenames inside cwd=work_dir for proper PySTACHIO .mat generation.
  - Absolute path resolution for config overrides (roi_file, bead_path, model, tmats_path) and
    float threshold extraction from .dat parameter files.
  - Priority transformation matrix lookup (configured tmats_path -> config_dir -> recalculate).
  - Unbuffered logging output for clean, chronological pipeline log tracking.
  - Flexible subset range input via '-r 8,12', '-r 8-12', '-r "(8,12)"', or '-r 30,max'.
  - Command-line task overrides via '--task' / '--tasks' (e.g. '--task track,postprocess').
  - Custom prefix matching via '-p' / '--video-prefix' and '-b' / '--bf-prefix'.
  - Centralized bead outputs (configured tmats_path & config_dir artifacts).
  - Muted TensorFlow C++ noise and Python warnings.
"""

import os
import sys

# Configure environment before importing scientific/ML libraries
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import shutil
import argparse
import subprocess
import glob
import inspect
import re
from pathlib import Path

# Ensure sibling modules in this directory can be imported regardless of working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pystachio_smt
import fields_of_view


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
def run_module_cli(module, argv: list[str], cwd: Path | None = None):
    """
    Executes an imported script's main() entrypoint in-process with isolated
    sys.argv and working directory, restoring both afterward.
    """
    old_argv = sys.argv
    old_cwd = Path.cwd()
    try:
        if cwd is not None:
            os.chdir(cwd)
        sys.argv = [getattr(module, "__file__", module.__name__), *argv]
        if hasattr(module, "main"):
            try:
                module.main()
            except SystemExit as exc:
                if exc.code not in (None, 0):
                    raise
        else:
            raise AttributeError(f"Module '{module.__name__}' does not define a main() function.")
    finally:
        sys.argv = old_argv
        if cwd is not None:
            os.chdir(old_cwd)
        if "matplotlib.pyplot" in sys.modules:
            sys.modules["matplotlib.pyplot"].close("all")


def safe_glob(pattern: str) -> list[str]:
    """
    Ensures wildcards in directory paths work properly on Windows by 
    converting backslashes to forward slashes before calling glob.
    """
    clean_pattern = str(pattern).replace('\\', '/')
    matches = glob.glob(clean_pattern)
    return matches


def parse_range_arg(val: str) -> tuple[int, int | str]:
    """
    Parses range argument inputs like '8,12', '8-12', '(8,12)', '30,max', or '30-max'.
    Returns a tuple of (start_index, end_index_or_string).
    """
    cleaned = val.strip("()'\"[]{} ").lower()
    delimiter = "," if "," in cleaned else ("-" if "-" in cleaned else None)

    if delimiter:
        parts = [p.strip() for p in cleaned.split(delimiter)]
        start = int(parts[0])
        end_val = "max" if parts[1] in ["max", "none", ""] else int(parts[1])
        return start, end_val
    elif cleaned.isdigit():
        return int(cleaned), "max"
    else:
        raise argparse.ArgumentTypeError(
            f"Invalid range format: '{val}'. Expected format '8,12', '8-12', or '30,max'."
        )


def normalize_path(path: Path | str) -> Path:
    """
    Converts a path to an absolute Path object while preserving drive letters (C:\\, D:\\, Y:\\, Z:\\).
    Avoids Path.resolve() which expands mapped drives into UNC network paths that break TensorFlow/h5py.
    """
    p = Path(path)
    return p.absolute() if not p.is_absolute() else p


def get_target_tmats_path(config_dir: Path, config_params: dict) -> Path:
    """
    Resolves the configured tmats_path against config_dir while preserving drive letters
    and collapsing '..' segments. Falls back to config_dir / 'transformation_matrix.npy'.
    """
    raw_tmats = str(config_params.get("tmats_path", "")).strip().strip("'\"")
    if not raw_tmats:
        return normalize_path(config_dir / "transformation_matrix.npy")

    cand = Path(raw_tmats)
    if not cand.is_absolute():
        cand = config_dir / cand

    resolved = Path(os.path.normpath(os.path.abspath(str(cand))))
    if resolved.suffix.lower() not in {".npy", ".mat"}:
        resolved = resolved / "transformation_matrix.npy"
    return resolved


def find_existing_tmats(config_dir: Path, config_params: dict) -> Path | None:
    """
    Searches for an existing transformation matrix in priority order:
      1. Configured tmats_path
      2. config_dir / 'transformation_matrix.npy'
    Returns None if neither exists (signaling that bead registration is required).
    """
    configured_tmats = get_target_tmats_path(config_dir, config_params)
    if configured_tmats.is_file():
        return configured_tmats

    config_dir_tmats = normalize_path(config_dir / "transformation_matrix.npy")
    if config_dir_tmats.is_file():
        return config_dir_tmats

    return None


def parse_config(config_path: Path) -> dict:
    """Parses key=value parameters and task strings from a PySTACHIO config file, stripping UTF-8 BOM and comments."""
    params = {}
    if not config_path or not config_path.exists():
        if config_path:
            print(f"Warning: Config file {config_path} does not exist.", flush=True)
        return params

    # 'utf-8-sig' automatically strips any leading \ufeff Byte Order Mark (BOM)
    with open(config_path, "r", encoding="utf-8-sig", errors="ignore") as f:
        for line in f:
            raw_content = line.replace('\r', '').split("#")[0].strip()
            if not raw_content:
                continue
            if "=" in raw_content:
                key, val = raw_content.split("=", 1)
                clean_key = key.lstrip('\ufeff').strip().lower().replace(" ", "_")
                params[clean_key] = val.strip()
            elif "," in raw_content or raw_content.lower() in ["preprocess", "track", "postprocess", "fovs"]:
                params["task"] = raw_content.lower()

    return params


def resolve_threshold_param(raw_val: str, config_dir: Path, default: str = "0.5") -> str:
    """
    Extracts a float threshold if raw_val points to a .dat parameter file,
    or returns the numeric string directly.
    """
    val = str(raw_val).strip().strip("'\"")
    if not val:
        return default

    try:
        float(val)
        return val
    except ValueError:
        pass

    param_path = Path(val)
    if not param_path.is_absolute():
        param_path = normalize_path(config_dir / param_path)

    if param_path.is_file():
        with open(param_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                clean = line.split("#")[0].split("//")[0].strip()
                if not clean:
                    continue

                parts = re.split(r"[:=\t]+", clean, maxsplit=1)
                if len(parts) >= 2:
                    key, v = parts[0].strip().lower().replace(" ", "_"), parts[1].strip()
                    if key in ["threshold", "threshold_param", "model_params", "param", "thresh"]:
                        m = re.search(r"[-+]?\d*\.\d+|\d+", v)
                        if m:
                            return str(float(m.group()))
                else:
                    m = re.search(r"^[-+]?\d*\.\d+|\d+$", clean)
                    if m:
                        val_float = float(m.group())
                        if 0.0 <= val_float <= 1.0:
                            return str(val_float)

    print(f"Warning: Could not parse float threshold from '{raw_val}'. Falling back to {default}.", flush=True)
    return default


def prepare_step_config(config_path: Path, target_task: str, overrides: dict = None) -> Path:
    """
    Creates a clean temporary stage config file where:
    1. target_task is explicitly written on Line 1.
    2. UTF-8 BOM markers (\ufeff) and carriage returns (\r) are completely stripped.
    3. Inline comments (# ...) are stripped so PySTACHIO parses numbers/floats properly.
    4. Task-specific and field-specific parameter overrides take precedence.
    """
    config_dir = normalize_path(config_path.parent)
    safe_task_name = target_task.replace(",", "_")
    temp_config_path = config_dir / f".temp_{config_path.stem}_{safe_task_name}_config.txt"

    overrides = overrides or {}
    clean_overrides = {
        str(k).lstrip('\ufeff').strip().replace(" ", "_"): str(v).strip()
        for k, v in overrides.items() if v is not None
    }
    override_lookup = {k.lower(): v for k, v in clean_overrides.items()}
    written_keys = set()

    lines_to_write = [f"{target_task}\n"]
    known_tasks = {"preprocess", "track", "postprocess", "fovs", "track,postprocess", "postprocess,track"}

    if config_path.exists():
        # Open with 'utf-8-sig' to automatically purge UTF-8 BOM markers
        with open(config_path, "r", encoding="utf-8-sig", errors="ignore") as f_in:
            for line in f_in:
                # Strip carriage returns, inline comments, and leading BOM
                raw_content = line.replace('\r', '').split("#")[0].lstrip('\ufeff').strip()
                if not raw_content:
                    continue

                # Omit any standalone task directive lines in body
                if raw_content.lower() in known_tasks:
                    continue

                if "=" in raw_content:
                    key_part, val_part = raw_content.split("=", 1)
                    key_part = key_part.strip().replace(" ", "_")
                    val_part = val_part.strip()

                    if key_part.lower() in override_lookup:
                        lines_to_write.append(f"{key_part}={override_lookup[key_part.lower()]}\n")
                        written_keys.add(key_part.lower())
                    else:
                        lines_to_write.append(f"{key_part}={val_part}\n")
                        written_keys.add(key_part.lower())

    # Append any new overrides not present in base config
    for k, v in clean_overrides.items():
        if k.lower() not in written_keys:
            lines_to_write.append(f"{k}={v}\n")

    with open(temp_config_path, "w", encoding="utf-8") as f_out:
        f_out.writelines(lines_to_write)

    return temp_config_path


def purge_all_stale_matrices(config_dir: Path, root_dir: Path, target_tmats: Path | None = None):
    """
    If no transformation matrix exists at either target_tmats or config_dir, remove lingering
    transformation_matrix.npy files only within subdirectories of config_dir
    (never in parent directories, sibling subdirectories, or target_tmats).
    """
    config_dir_norm = normalize_path(config_dir)
    target_tmats_norm = normalize_path(target_tmats) if target_tmats else (config_dir_norm / "transformation_matrix.npy")
    config_tmats_norm = config_dir_norm / "transformation_matrix.npy"

    if target_tmats_norm.is_file() or config_tmats_norm.is_file():
        return

    print("\n[Pipeline Setup] Transformation matrix not found in tmats_path or config directory.", flush=True)
    print("[Pipeline Setup] Purging stray transformation_matrix.npy files in subdirectories...", flush=True)

    search_bases = [config_dir_norm]
    root_dir_norm = normalize_path(root_dir)
    if config_dir_norm in root_dir_norm.parents:
        search_bases.append(root_dir_norm)

    seen: set[str] = set()
    purged_count = 0
    protected_keys = {
        os.path.normcase(str(target_tmats_norm)),
        os.path.normcase(str(config_tmats_norm)),
    }

    for search_base in search_bases:
        if not search_base.exists():
            continue
        for stale in search_base.rglob("transformation_matrix.npy"):
            stale_norm = normalize_path(stale)
            norm_key = os.path.normcase(str(stale_norm))
            if norm_key in seen or norm_key in protected_keys:
                continue
            seen.add(norm_key)

            # Only purge from subdirectories strictly inside config_dir
            if config_dir_norm not in stale_norm.parents or stale_norm.parent == config_dir_norm:
                continue

            try:
                stale_norm.unlink()
                print(f"  - Deleted stale matrix: {stale_norm}", flush=True)
                purged_count += 1
            except OSError as e:
                print(f"  - Warning: Could not delete {stale_norm}: {e}", flush=True)

    if purged_count == 0:
        print("  - No stray matrices found in subdirectories. Ready for fresh bead registration.\n", flush=True)
    else:
        print(f"  - Successfully purged {purged_count} stray matrix file(s).\n", flush=True)


def move_bead_outputs_to_config_dir(
    work_dir: Path,
    config_dir: Path,
    config_params: dict = None,
    target_tmats: Path | None = None
):
    """
    Copies bead registration artifacts into config_dir and saves transformation_matrix.npy
    to target_tmats without ever deleting or overwriting an existing master file.
    """
    config_dir_norm = normalize_path(config_dir)
    target_tmats_norm = normalize_path(target_tmats) if target_tmats else (config_dir_norm / "transformation_matrix.npy")
    target_tmats_key = os.path.normcase(str(target_tmats_norm))
    results_dir = normalize_path(work_dir) / "results"

    search_dirs = [normalize_path(work_dir), results_dir, config_dir_norm.parent]

    if config_params:
        bead_path_str = config_params.get("bead_path", "").strip()
        if bead_path_str:
            bead_path = Path(bead_path_str)
            if not bead_path.is_absolute():
                bead_path = normalize_path(config_dir_norm / bead_path)
            bead_parent = bead_path.parent
            if bead_parent.exists() and bead_parent not in search_dirs:
                search_dirs.append(bead_parent)
            for bead_folder in bead_parent.glob(f"{bead_path.name}*"):
                if bead_folder.is_dir() and bead_folder not in search_dirs:
                    search_dirs.append(bead_folder)

    bead_patterns = [
        "Registered_overlay_beads_*.png",
        "Registered_overlay_*.png",
        "registered_*.png",
        "*summed*.tif",
        "*summed*.png",
        "*bead*.png",
        "*bead*.tif",
        "transformation_matrix.npy",
        "ncc_scores.png",
        "ncc_scores.csv",
        "registration.csv"
    ]

    for search_dir in search_dirs:
        if not search_dir.exists():
            continue

        for pattern in bead_patterns:
            for file_path in search_dir.glob(pattern):
                if not file_path.is_file():
                    continue
                if "MMStack" in file_path.name or file_path.name.endswith(".ome.tif"):
                    continue

                src_abs = normalize_path(file_path)
                dest_abs = config_dir_norm / file_path.name

                if file_path.name in {"transformation_matrix.npy", target_tmats_norm.name}:
                    # Only promote to target_tmats if no matrix exists there yet; never overwrite or unlink
                    if not target_tmats_norm.exists() and os.path.normcase(str(src_abs)) != target_tmats_key:
                        target_tmats_norm.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(str(src_abs), str(target_tmats_norm))
                        print(f"[Pipeline Sync] Saved transformation matrix -> {target_tmats_norm}", flush=True)
                else:
                    if os.path.normcase(str(src_abs)) == os.path.normcase(str(dest_abs)):
                        continue
                    try:
                        shutil.copy2(str(src_abs), str(dest_abs))
                    except OSError as e:
                        print(f"Warning: Could not copy {file_path.name}: {e}", flush=True)


def get_bf_index(i: int, video_prefix: str, bf_prefix: str | None, step: int = 2) -> int:
    """
    Determine brightfield index based on filename prefixes and step.
    Step 2: always use i-1.
    Step 1: use i for different prefixes, otherwise i-1.
    """
    video = str(video_prefix or "").strip().replace("\\", "/")
    bf = str(bf_prefix or "").strip().replace("\\", "/")

    if step == 2 or not bf or bf == video:
        return i - 1

    return i

def find_pair_files(
    root_dir: Path,
    i: int,
    video_prefix: str,
    bf_prefix: str | None = None,
    static_bf_path: Path | None = None,
    verbose: bool = True,
    step: int = 2
) -> tuple[Path | None, Path | None]:
    """Locates FL (index i) and BF (index i-1 or static bf_path) files across flat and nested directories with strict index boundaries."""
    bf_num = get_bf_index(i, video_prefix, bf_prefix, step)
    effective_bf_prefix = bf_prefix if (bf_prefix and bf_prefix.strip()) else video_prefix

    def glob_to_regex(fragment: str) -> str:
        out = []
        for ch in fragment:
            if ch == '*':
                out.append('.*')
            elif ch == '?':
                out.append('.')
            else:
                out.append(re.escape(ch))
        return ''.join(out)

    def make_index_regex(pref: str, idx: int) -> re.Pattern:
        leaf = pref.replace('\\', '/').split('/')[-1]
        if leaf:
            return re.compile(rf"(?:{glob_to_regex(leaf)}|ffield_){idx}(?:[^0-9]|$)")
        return re.compile(rf"(?:^|[^0-9]){idx}(?:[^0-9]|$)")

    def execute_glob(pref: str, idx: int) -> Path | None:
        if not pref:
            return None
        pref_clean = pref.replace('\\', '/')
        idx_re = make_index_regex(pref_clean, idx)
        patterns = [
            f"{pref_clean}{idx}.tif",
            f"{pref_clean}{idx}.tiff",
            f"{pref_clean}{idx}_*.tif",
            f"{pref_clean}{idx}_*.tiff",
            f"{pref_clean}{idx}/*.tif",
            f"{pref_clean}{idx}/*.tiff",
            f"{pref_clean}{idx}_*/*.tif",
            f"{pref_clean}{idx}_*/*.tiff",
            f"{pref_clean}{idx}*/*.tif",
            f"{pref_clean}{idx}*/*.tiff",
        ]
        for pat in patterns:
            matches = safe_glob(pat)
            valid = [
                Path(m) for m in matches
                if Path(m).is_file()
                and not any(part == "results" or part.endswith("_results") for part in Path(m).parts)
                and Path(m).suffix.lower() in ['.tif', '.tiff']
                and idx_re.search(str(Path(m)).replace('\\', '/'))
            ]
            if valid:
                found = sorted(valid)[0]
                if verbose:
                    print(f"[DEBUG FILE MATCH] Pattern '{pat}' -> Found: {found}", flush=True)
                return found
        return None

    if verbose:
        print(f"[DEBUG PAIR SEARCH] --- Index {i} ---", flush=True)
        print(f"[DEBUG PAIR SEARCH] FL Prefix: '{video_prefix}' (Target Index: {i})", flush=True)
    fl_file = execute_glob(video_prefix, i)

    if verbose:
        print(f"[DEBUG PAIR SEARCH] BF Prefix: '{effective_bf_prefix}' (Target Index: {bf_num})", flush=True)
    bf_file = execute_glob(effective_bf_prefix, bf_num)

    # Fallback search with strict non-digit boundary after the index
    if not fl_file or not bf_file:
        fl_re = make_index_regex(video_prefix, i)
        bf_re = make_index_regex(effective_bf_prefix, bf_num)

        for p in sorted(root_dir.rglob("*.tif*")):
            if not p.is_file() or p.suffix.lower() not in ['.tif', '.tiff']:
                continue
            if any(part == "results" or part.endswith("_results") for part in p.parts):
                continue
            p_str = str(p).replace('\\', '/')

            if not fl_file and fl_re.search(p_str):
                fl_file = p
                if verbose:
                    print(f"[DEBUG FILE MATCH] RGLOB Fallback FL -> Found: {fl_file}", flush=True)
            elif not bf_file and bf_re.search(p_str):
                bf_file = p
                if verbose:
                    print(f"[DEBUG FILE MATCH] RGLOB Fallback BF -> Found: {bf_file}", flush=True)

            if fl_file and bf_file:
                break

    # Fallback to a single static brightfield file if specified in config (e.g. ./data/brightfield.tif)
    if not bf_file and static_bf_path and static_bf_path.is_file():
        bf_file = static_bf_path
        if verbose:
            print(f"[DEBUG FILE MATCH] Using static BF file -> {bf_file}", flush=True)

    if verbose:
        if not fl_file:
            print(f"[DEBUG PAIR SEARCH] WARNING: FL File missing for index {i}", flush=True)
        if not bf_file:
            print(f"[DEBUG PAIR SEARCH] WARNING: BF File missing for index {bf_num} (Pair Index {i})", flush=True)

    return fl_file, bf_file


def discover_and_print_pairs(
    root_dir: Path,
    video_prefix: str,
    bf_prefix: str | None,
    start: int,
    end: int,
    step: int,
    static_bf_path: Path | None = None
) -> list[tuple[int, Path | None, Path | None]]:
    """
    Resolves all (FL, BF) file pairs across the target range upfront and prints
    a structured summary table at the start of execution for easy debugging.
    """
    pair_indices = list(range(start, end + 1, step))
    resolved_pairs: list[tuple[int, Path | None, Path | None]] = []

    for i in pair_indices:
        fl_file, bf_file = find_pair_files(
            root_dir,
            i,
            video_prefix,
            bf_prefix,
            static_bf_path=static_bf_path,
            verbose=False,
            step=step
        )
        resolved_pairs.append((i, fl_file, bf_file))

    print("==================================================", flush=True)
    print(f"MATCHED FL / BF PAIRS SUMMARY (Target Range: {start} to {end}, step={step})", flush=True)
    print("==================================================", flush=True)

    complete_count = 0
    for pair_idx, (i, fl_file, bf_file) in enumerate(resolved_pairs, 1):
        bf_num = get_bf_index(i, video_prefix, bf_prefix, step)
        is_complete = bool(fl_file and bf_file)
        if is_complete:
            complete_count += 1
            status_tag = ""
        else:
            status_tag = " [INCOMPLETE - WILL SKIP IN PREPROCESS]"

        fl_display = str(fl_file) if fl_file else "<MISSING>"
        bf_display = str(bf_file) if bf_file else "<MISSING>"

        print(f"  Pair {pair_idx} [FL {i} / BF {bf_num}]{status_tag}:", flush=True)
        print(f"    FL: {fl_display}", flush=True)
        print(f"    BF: {bf_display}", flush=True)

    total_count = len(resolved_pairs)
    missing_count = total_count - complete_count
    print("--------------------------------------------------", flush=True)
    print(f"Summary: {complete_count}/{total_count} complete FL/BF pair(s) matched"
          + (f" ({missing_count} incomplete/missing)." if missing_count else "."), flush=True)
    print("==================================================\n", flush=True)

    return resolved_pairs


def detect_max_pair(root_dir: Path, video_prefix: str) -> int:
    """Scans current and nested subdirectories for the highest pair index matching video_prefix."""
    max_idx = 0
    if not video_prefix:
        return max_idx

    def _glob_to_re(fragment: str) -> str:
        return ''.join('.*' if c == '*' else ('.' if c == '?' else re.escape(c)) for c in fragment)

    pref_clean = video_prefix.replace('\\', '/')
    leaf_prefix = pref_clean.split('/')[-1]
    if leaf_prefix:
        idx_re = re.compile(rf"(?:{_glob_to_re(leaf_prefix)}|ffield_)(\d+)(?:[^0-9]|$)")
    else:
        idx_re = re.compile(r"(?:^|[^0-9])(\d+)(?:[^0-9]|$)")

    matches = safe_glob(f"{pref_clean}*")
    if not matches:
        matches = [str(p) for p in root_dir.rglob("*.tif*") if "results" not in p.parts]

    for m in matches:
        p = Path(m)
        if any(part == "results" or part.endswith("_results") for part in p.parts):
            continue
        match = idx_re.search(str(p).replace('\\', '/'))
        if match:
            max_idx = max(max_idx, int(match.group(1)))

    if max_idx == 0:
        for folder in root_dir.rglob("*"):
            if folder.is_dir() and "field" in folder.name.lower():
                m = re.search(r'(\d+)(?:[^0-9]|$)', folder.name)
                if m:
                    max_idx = max(max_idx, int(m.group(1)))

    print(f"[DEBUG MAX INDEX] Auto-detected highest pair index: {max_idx}", flush=True)
    return max_idx


# ==============================================================================
# PIPELINE STAGES
# ==============================================================================
def step_1_preprocessing(
    config_path: Path,
    video_prefix: str,
    bf_prefix: str | None,
    start: int,
    end: int,
    step: int,
    precomputed_pairs: list[tuple[int, Path | None, Path | None]] | None = None
):
    """Step 1: Batch Preprocessing using preprocess.py (with ALEX deinterleaving)"""
    print("\n==================================================", flush=True)
    print("STEP 1: PREPROCESSING (preprocess)", flush=True)
    print("==================================================", flush=True)

    root_dir = Path(".")
    config_params = parse_config(config_path)
    config_dir = normalize_path(config_path.parent)

    try:
        import preprocess
    except ImportError as exc:
        sys.exit(f"ERROR: Could not import preprocess module from '{SCRIPT_DIR}': {exc}")

    # Search priority: 1) configured tmats_path, 2) config_dir, 3) recalculate & save to target_tmats
    target_tmats = get_target_tmats_path(config_dir, config_params)
    existing_tmats = find_existing_tmats(config_dir, config_params)

    if existing_tmats is None:
        purge_all_stale_matrices(config_dir, root_dir, target_tmats=target_tmats)
        move_bead_outputs_to_config_dir(root_dir, config_dir, config_params, target_tmats=target_tmats)
        existing_tmats = find_existing_tmats(config_dir, config_params)

    if existing_tmats is not None:
        print(f"[Pipeline Setup] Using existing transformation matrix: {existing_tmats}", flush=True)
    else:
        print(f"[Pipeline Setup] No transformation matrix found in tmats_path or config_dir. Will calculate and save to: {target_tmats}", flush=True)

    # Resolve optional static BF file from config if bf_path points to an actual file
    static_bf_path = None
    raw_bf_cfg = config_params.get("bf_path", "").strip()
    if raw_bf_cfg:
        cand_bf = Path(raw_bf_cfg) if Path(raw_bf_cfg).is_absolute() else normalize_path(config_dir / raw_bf_cfg)
        if cand_bf.is_file():
            static_bf_path = cand_bf

    # Build resolved path overrides for path-like settings
    path_keys = ["roi_file", "bead_path", "model"]
    base_overrides = {}

    active_tmats = existing_tmats if existing_tmats is not None else target_tmats
    base_overrides["tmats_path"] = str(active_tmats)

    for key in path_keys:
        val = config_params.get(key, "").strip()
        if val:
            is_path_like = ("/" in val or "\\" in val or ":" in val or val.endswith((".dat", ".roi", ".keras", ".h5", ".pth", ".pt", ".onnx")))
            if is_path_like:
                val_path = Path(val)
                if not val_path.is_absolute():
                    abs_path = normalize_path(config_dir / val_path)
                else:
                    abs_path = normalize_path(val_path)
                base_overrides[key] = str(abs_path)
            else:
                base_overrides[key] = val

    raw_model_params = config_params.get("model_params", "").strip().strip("'\"")

    if raw_model_params:
        model_params_path = Path(raw_model_params)
        if not model_params_path.is_absolute():
            model_params_path = normalize_path(config_dir / model_params_path)
    
        base_overrides["model_params"] = str(model_params_path)
        print(f"[Pipeline Setup] UNet parameter file: {model_params_path}", flush=True)
    
    base_overrides["threshold_param"] = config_params.get("threshold_param", "0.5")

    if precomputed_pairs is not None:
        pairs_to_run = precomputed_pairs
    else:
        pairs_to_run = [
            (i, *find_pair_files(root_dir, i, video_prefix, bf_prefix, static_bf_path=static_bf_path, step=step))
            for i in range(start, end + 1, step)
        ]

    total_pairs = len(pairs_to_run)

    for pair_idx, (i, fl_file, bf_file) in enumerate(pairs_to_run, 1):
        bf_num = get_bf_index(i, video_prefix, bf_prefix, step)

        if not fl_file or not bf_file:
            print(f"Skipping Pair {pair_idx}/{total_pairs} (Index {i}): No matching FL/BF pair found.", flush=True)
            continue

        work_dir = normalize_path(fl_file.parent)
        results_dir = work_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        # Re-check existing tmats on each iteration so Pair 2+ reuses any matrix created in Pair 1
        existing_tmats = find_existing_tmats(config_dir, config_params)
        current_tmats = existing_tmats if existing_tmats is not None else target_tmats

        local_tmats = work_dir / "transformation_matrix.npy"
        if existing_tmats is not None and not local_tmats.exists():
            shutil.copy2(str(existing_tmats), str(local_tmats))

        fl_rel = fl_file.name
        bf_rel = os.path.relpath(normalize_path(bf_file), work_dir)

        print("--------------------------------------------------", flush=True)
        print(f"Preprocessing Pair {pair_idx} of {total_pairs} [FL {i} / BF {bf_num} | Target Range: {start}-{end}]", flush=True)
        print(f"  Working Dir: {work_dir}", flush=True)
        print(f"  FL Video:    {fl_rel}", flush=True)
        print(f"  BF Video:    {bf_rel}", flush=True)
        print("--------------------------------------------------", flush=True)

        # Merge field-specific parameter overrides with base path settings
        overrides = dict(base_overrides)
        overrides["video_path"] = fl_rel
        overrides["bf_path"] = bf_rel
        overrides["save_dir"] = "./results"
        overrides["tmats_path"] = str(current_tmats)

        merged = {**config_params, **overrides}

        cli_args = [
            "--video_path", str(merged.get("video_path", fl_rel)),
            "--bf_path", str(merged.get("bf_path", bf_rel)),
            "--bead_path", str(merged.get("bead_path", "")),
            "--save_dir", str(merged.get("save_dir", "./results")),
            "--use_channel", str(merged.get("channel", merged.get("use_channel", "L"))),
            "--num_channels", str(merged.get("num_channels", "1")),
            "--start_channel", str(merged.get("start_channel", "L")),
            "--frame_avg", str(merged.get("frame_avg", "5")),
            "--num_frames", str(merged.get("num_frames", "0")),
            "--ALEX", str(merged.get("alex", "False")),
            "--pixel_size", str(merged.get("pxsize", merged.get("pixel_size", "0.120"))),
            "--mask_type", str(merged.get("mask_type", "AI")),
            "--threshold_param", str(merged.get("threshold_param", "0.5")),
            "--dilations", str(merged.get("dilations", "1")),
            "--area_filter", str(merged.get("area_filter", "100")),
            "--eccentricity_filter", str(merged.get("eccentricity_filter", "0.0")),
            "--cell_fit_err", str(merged.get("cell_fit_err", "0.0")),
            "--inv_bf", str(merged.get("inv_bf", "False")),
            "--mask_prefix", str(merged.get("mask_prefix", "mask")),
            "--tmats_path", str(merged.get("tmats_path", str(current_tmats))),
            "--roi_channel", str(merged.get("roi_channel", "L")),
            "--roi_file", str(merged.get("roi_file", "")),
            "--manual_registration", str(merged.get("manual_registration", "False")),
            "--manual_pairs", str(merged.get("manual_pairs", "10")),
            "--use_otsu", str(merged.get("use_otsu", "False")),
            "--cell_fitting", str(merged.get("cell_fitting", "False")),
            "--overwrite", str(merged.get("overwrite", "True")),
        ]
        # Only pass model arguments when values are provided.
        for key in ("model_type", "model", "model_params"):
            value = str(merged.get(key, "")).strip()
            if value:
                cli_args.extend([f"--{key}", value])

        print(f"[RUN PIPELINE] Running preprocess with args: {' '.join(cli_args)}", flush=True)
        if hasattr(preprocess, "main"):
            run_module_cli(preprocess, cli_args, cwd=work_dir)
        else:
            subprocess.run([sys.executable, str(preprocess.__file__), *cli_args], cwd=work_dir, check=True)

        # Sweep all bead artifacts into config_dir and promote transformation_matrix.npy to target_tmats
        move_bead_outputs_to_config_dir(work_dir, config_dir, config_params, target_tmats=target_tmats)


def find_raw_tracking_files(root_dir: Path, video_prefix: str, target_indices: list[int]) -> list[Path]:
    """
    Locates raw .tif/.tiff videos matching video_prefix across target_indices (or directly via glob
    if video_prefix contains wildcards and no indexed matches exist), excluding results folders.
    """
    found_files: list[Path] = []
    seen: set[str] = set()
    pref_clean = video_prefix.replace("\\", "/").strip()
    leaf_prefix = Path(pref_clean).name

    def _add_if_valid(candidate: Path):
        if not candidate.is_file():
            return
        if candidate.suffix.lower() not in [".tif", ".tiff"]:
            return
        if any(part == "results" or part.endswith("_results") for part in candidate.parts):
            return
        norm_key = os.path.normcase(str(normalize_path(candidate)))
        if norm_key not in seen:
            seen.add(norm_key)
            found_files.append(normalize_path(candidate))

    # 1. Search by index across target_indices
    for idx in target_indices:
        patterns = [
            f"{pref_clean}{idx}.tif",
            f"{pref_clean}{idx}.tiff",
            f"{pref_clean}{idx}_*.tif",
            f"{pref_clean}{idx}_*.tiff",
            f"{pref_clean}{idx}/*.tif",
            f"{pref_clean}{idx}/*.tiff",
            f"{pref_clean}{idx}*/*.tif",
            f"{pref_clean}{idx}*/*.tiff",
        ]
        matched_for_idx = False
        for pat in patterns:
            for m in safe_glob(pat):
                p = Path(m)
                if re.search(rf"{re.escape(leaf_prefix)}{idx}(?:[^0-9]|$)", str(p).replace("\\", "/")):
                    _add_if_valid(p)
                    matched_for_idx = True

        if not matched_for_idx:
            idx_regex = re.compile(rf"{re.escape(leaf_prefix)}{idx}(?:[^0-9]|$)")
            for p in sorted(root_dir.rglob("*.tif*")):
                if p.suffix.lower() in [".tif", ".tiff"] and idx_regex.search(str(p).replace("\\", "/")):
                    _add_if_valid(p)

    # 2. Fallback for non-indexed wildcard patterns (e.g., 'data/*_cropped.tif' or 'cell_*.tif')
    if not found_files:
        glob_patterns = [pref_clean] if any(c in pref_clean for c in ["*", "?"]) else [f"{pref_clean}*.tif", f"{pref_clean}*.tiff"]
        for pat in glob_patterns:
            for m in sorted(safe_glob(pat)):
                _add_if_valid(Path(m))

    return found_files


def step_2_tracking(
    tracking_config_path: Path,
    video_prefix: str,
    start: int,
    end: int,
    step: int,
    tracking_tasks: list,
    left_config_path: Path | None = None,
    right_config_path: Path | None = None
):
    """Step 2: Tracking & Postprocessing across Subdirectories with optional Channel-Specific Configs"""
    print("\n==================================================", flush=True)
    print("STEP 2: TRACKING & POSTPROCESSING", flush=True)
    print("==================================================", flush=True)

    l_config = left_config_path if left_config_path else tracking_config_path
    r_config = right_config_path if right_config_path else tracking_config_path

    base_params = parse_config(tracking_config_path)
    l_params = parse_config(l_config) if l_config != tracking_config_path else base_params
    r_params = parse_config(r_config) if r_config != tracking_config_path else base_params

    # Determine num_channels from master or channel configs
    num_channels_base = int(base_params.get("num_channels", 1))
    num_channels_l = int(l_params.get("num_channels", 1))
    num_channels_r = int(r_params.get("num_channels", 1))

    if left_config_path and right_config_path:
        num_channels = 2
    else:
        num_channels = max(num_channels_base, num_channels_l, num_channels_r)

    channels_to_process = ["L_channel", "R_channel"] if num_channels == 2 else ["L_channel"]

    print("Tracking Configuration Overview:", flush=True)
    print(f"  * Master/Default Tracking Config: {tracking_config_path.name}", flush=True)
    if left_config_path:
        print(f"  * Left Channel Config:  {left_config_path.name}", flush=True)
    if right_config_path:
        print(f"  * Right Channel Config: {right_config_path.name}", flush=True)
    print(f"  * Total Channels to Process: {num_channels}\n", flush=True)

    all_results_dirs = sorted([normalize_path(p) for p in Path(".").rglob("results") if p.is_dir()])
    target_indices = sorted(range(start, end + 1, step))
    leaf_prefix = Path(video_prefix.replace("\\", "/")).name
    results_dirs = []

    # Filter results directories to match active pair range
    for rdir in all_results_dirs:
        parent_name = rdir.parent.name
        for idx in target_indices:
            if (
                re.search(rf"(?:^|[^0-9]){idx}(?:[^0-9]|$)", parent_name)
                and (
                    f"{leaf_prefix}{idx}" in parent_name
                    or f"field{idx}" in parent_name.lower()
                    or f"ffield_{idx}" in parent_name
                )
            ):
                results_dirs.append(rdir)
                break

    # Check whether preprocessed channel files actually exist in the matched results directories
    has_preprocessed_channels = any(
        (rdir / f"{ch}.tif").exists()
        for rdir in results_dirs
        for ch in channels_to_process
    )

    task_str = ",".join(tracking_tasks)

    # --- MODE A: PREPROCESSED TRACKING (results/L_channel.tif & R_channel.tif) ---
    if results_dirs and has_preprocessed_channels:
        total_dirs = len(results_dirs)
        for dir_idx, results_dir in enumerate(results_dirs, 1):
            field_results_name = f"{results_dir.parent.name}_results"
            field_results_dir = results_dir.parent.parent / field_results_name
            field_results_dir.mkdir(parents=True, exist_ok=True)

            print("--------------------------------------------------", flush=True)
            print(f"Tracking Preprocessed Directory {dir_idx} of {total_dirs}: {results_dir}", flush=True)
            print(f"  -> Saving tracking outputs to: {field_results_dir}", flush=True)
            print("--------------------------------------------------", flush=True)

            for channel in channels_to_process:
                channel_tif = results_dir / f"{channel}.tif"
                if not channel_tif.exists():
                    print(f"Warning: {channel_tif.name} not found in {results_dir}. Skipping channel.", flush=True)
                    continue

                chan_config = l_config if channel == "L_channel" else r_config
                chan_params = l_params if channel == "L_channel" else r_params
                chan_label = "Left Channel (L)" if channel == "L_channel" else "Right Channel (R)"

                raw_alex = chan_params.get("alex", base_params.get("alex", "false"))
                alex_enabled = raw_alex.lower() in ["true", "1", "yes"]
                base_frame_time = float(chan_params.get("frame_time", 0.0035))
                tracking_frame_time = base_frame_time * 2.0 if alex_enabled else base_frame_time

                print(f"--> Processing {channel}.tif ({tracking_tasks}) [{chan_label}]", flush=True)
                print(f"    Config File: {chan_config.name}", flush=True)
                print(f"    Base frame_time: {base_frame_time}s | Effective tracking frame_time: {tracking_frame_time}s | Preprocessed ALEX: {alex_enabled}", flush=True)

                overrides = {
                    "video_path": f"{channel}.tif",
                    "name": channel,
                    "frame_time": str(tracking_frame_time),
                    "ALEX": "False"
                }

                step_config = prepare_step_config(chan_config, task_str, overrides=overrides)
                cli_args = ["-r", str(step_config)]

                pre_existing = {p.name: p.stat().st_mtime_ns for p in results_dir.iterdir() if p.is_file()}
                print(f"[RUN PIPELINE] Running pystachio_smt with args: {' '.join(cli_args)}", flush=True)
                run_module_cli(pystachio_smt, cli_args, cwd=results_dir)

                moved_count = 0
                for item in results_dir.iterdir():
                    if not item.is_file():
                        continue
                    if item.name not in pre_existing or item.stat().st_mtime_ns != pre_existing[item.name]:
                        dest = field_results_dir / item.name
                        if dest.exists():
                            dest.unlink()
                        shutil.move(str(item), str(dest))
                        moved_count += 1

                print(f"    Moved {moved_count} output file(s) -> {field_results_dir}", flush=True)
        return

    # --- MODE B: RAW VIDEO TRACKING (No preprocess run; match files via video_prefix) ---
    root_dir = normalize_path(Path("."))
    raw_files = find_raw_tracking_files(root_dir, video_prefix, target_indices)

    if not raw_files:
        print(f"Warning: No preprocessed 'results' directories or raw files matching '{video_prefix}' found for range ({start}-{end}).", flush=True)
        return

    print(f"No preprocessed 'results' found. Tracking {len(raw_files)} raw video(s) matching '{video_prefix}'...\n", flush=True)

    for file_idx, raw_file in enumerate(raw_files, 1):
        work_dir = raw_file.parent
        # Save to <field_folder>_results if in a field subfolder, or <video_stem>_results if flat
        if work_dir != root_dir:
            field_results_dir = work_dir.parent / f"{work_dir.name}_results"
        else:
            field_results_dir = work_dir / f"{raw_file.stem}_results"
        field_results_dir.mkdir(parents=True, exist_ok=True)

        print("--------------------------------------------------", flush=True)
        print(f"Tracking Raw Video {file_idx} of {len(raw_files)}: {raw_file}", flush=True)
        print(f"  -> Saving tracking outputs to: {field_results_dir}", flush=True)
        print("--------------------------------------------------", flush=True)

        # Keep ALEX and frame_time from config since raw video has not been deinterleaved
        overrides = {
            "video_path": raw_file.name,
            "name": raw_file.stem,
        }

        step_config = prepare_step_config(tracking_config_path, task_str, overrides=overrides)
        cli_args = ["-r", str(step_config)]

        pre_existing = {p.name: p.stat().st_mtime_ns for p in work_dir.iterdir() if p.is_file()}
        print(f"[RUN PIPELINE] Running pystachio_smt with args: {' '.join(cli_args)}", flush=True)
        run_module_cli(pystachio_smt, cli_args, cwd=work_dir)

        moved_count = 0
        for item in work_dir.iterdir():
            if not item.is_file():
                continue
            if item.name not in pre_existing or item.stat().st_mtime_ns != pre_existing[item.name]:
                dest = field_results_dir / item.name
                if dest.exists():
                    dest.unlink()
                shutil.move(str(item), str(dest))
                moved_count += 1

        print(f"    Moved {moved_count} output file(s) -> {field_results_dir}", flush=True)


def step_3_fields_of_view(config_path: Path, tmats_path: str):
    """Step 3: Fields of View Summary Generation"""
    print("\n==================================================", flush=True)
    print("STEP 3: FIELDS OF VIEW SUMMARY", flush=True)
    print("==================================================", flush=True)

    config_params = parse_config(config_path)
    config_dir = normalize_path(config_path.parent)
    num_channels = int(config_params.get("num_channels", 1))
    channel = config_params.get("channel", config_params.get("use_channel", "L"))

    # Search priority: 1) configured tmats_path, 2) config_dir, 3) fallback CLI argument
    tmats_file = find_existing_tmats(config_dir, config_params)
    if tmats_file is None and tmats_path:
        cand_tmats = Path(tmats_path) if Path(tmats_path).is_absolute() else Path(os.path.normpath(os.path.abspath(str(config_dir / tmats_path))))
        if cand_tmats.is_file():
            tmats_file = cand_tmats
    if tmats_file is None:
        tmats_file = get_target_tmats_path(config_dir, config_params)

    folder_name = str(config_dir)
    save_dir = str(config_dir)

    sig = inspect.signature(fields_of_view.main)
    if len(sig.parameters) >= 5:
        print(
            f"[RUN PIPELINE] Calling fields_of_view.main("
            f"folder_name={folder_name!r}, save_dir={save_dir!r}, "
            f"num_channels={num_channels}, channel={channel!r}, tmats_path={str(tmats_file)!r})",
            flush=True
        )
        old_cwd = Path.cwd()
        try:
            os.chdir(config_dir)
            fields_of_view.main(folder_name, save_dir, num_channels, channel, str(tmats_file))
        finally:
            os.chdir(old_cwd)
            if "matplotlib.pyplot" in sys.modules:
                sys.modules["matplotlib.pyplot"].close("all")
    else:
        cli_args = [
            f"--tmats_path={tmats_file}",
            f"--save_dir={save_dir}",
            f"--num_channels={num_channels}",
            f"--channel={channel}"
        ]
        print(f"[RUN PIPELINE] Running fields_of_view with args: {' '.join(cli_args)}", flush=True)
        run_module_cli(fields_of_view, cli_args, cwd=config_dir)


# ==============================================================================
# MAIN CLI ENTRYPOINT
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Automated PySTACHIO Analysis Pipeline")

    parser.add_argument("-c", "--config", type=str, default="config_all.txt",
                        help="Path to master config file (default: config_all.txt)")
    parser.add_argument("-t", "--tracking-config", type=str, default=None,
                        help="Path to default tracking config file (defaults to master config if omitted)")
    parser.add_argument("-p", "--video-prefix", type=str, default=None,
                        help="Custom video/folder prefix (defaults to video_path parameter in config)")
    parser.add_argument("-b", "--bf-prefix", type=str, default=None,
                        help="Custom brightfield path/folder prefix (defaults to video-prefix with index i-1)")

    parser.add_argument("--config-left", "--left-config", "--tracking-config-left", type=str, default=None,
                        help="Path to left channel config file (overrides tracking config for L_channel)")
    parser.add_argument("--config-right", "--right-config", "--tracking-config-right", type=str, default=None,
                        help="Path to right channel config file (overrides tracking config for R_channel)")

    parser.add_argument("--task", "--tasks", type=str, default=None,
                        help="Override task list directive from config (e.g., 'track' or 'track,postprocess')")

    parser.add_argument("-r", "--range", type=parse_range_arg, default=None,
                        help="Field pair range subset in format '8,12', '8-12', '(8,12)', or '30,max'")

    parser.add_argument("--start", type=int, default=2, help="Starting field pair index (default: 2)")
    parser.add_argument("--end", type=int, default=None, help="Ending field pair index (default: auto-detected)")
    parser.add_argument("--step", type=int, default=2, help="Step index increment (default: 2)")

    parser.add_argument("--show-plots", action="store_true", default=None,
                        help="Display interactive plot windows (sets MPLBACKEND=TkAgg if True, Agg if False)")

    args = parser.parse_args()

    config_path = normalize_path(args.config)
    left_config_path = normalize_path(args.config_left) if args.config_left else None
    right_config_path = normalize_path(args.config_right) if args.config_right else None

    # Fallback to left config if default master config doesn't exist but left config was specified
    if not config_path.exists() and left_config_path and left_config_path.exists():
        config_path = left_config_path

    if not config_path.exists():
        sys.exit(f"ERROR: Configuration file '{config_path}' not found.")

    tracking_config_path = normalize_path(args.tracking_config) if args.tracking_config else config_path

    config_params = parse_config(config_path)

    raw_task_str = args.task if args.task else config_params.get("task", "preprocess,track,postprocess")
    task_list = [t.strip().lower() for t in raw_task_str.split(",")]

    run_preprocess = "preprocess" in task_list
    tracking_tasks = [t for t in task_list if t in ["track", "postprocess"]]
    run_fovs = run_preprocess or "fovs" in task_list

    config_show_plots = config_params.get("show_plots", "false").lower() in ["true", "1", "yes"]
    show_plots = args.show_plots if args.show_plots is not None else config_show_plots

    target_backend = "TkAgg" if show_plots else "Agg"
    os.environ["MPLBACKEND"] = target_backend
    if "matplotlib" in sys.modules:
        sys.modules["matplotlib"].use(target_backend, force=True)

    if show_plots:
        print("Plotting Mode: Displaying figures interactively (MPLBACKEND=TkAgg)", flush=True)
    else:
        print("Plotting Mode: Headless mode (MPLBACKEND=Agg)", flush=True)

    video_prefix = args.video_prefix.strip() if args.video_prefix else config_params.get("video_path", "").strip()
    if not video_prefix:
        sys.exit("ERROR: 'video_prefix' / 'video_path' is missing or empty in config and command-line options.")

    bf_prefix = (
        args.bf_prefix.strip()
        if args.bf_prefix
        else config_params.get(
            "bf_prefix",
            config_params.get("bf_path", "")
        ).strip())
    
    root_dir = Path(".")

    # Auto-detect maximum pair index across dataset using safe_glob
    detected_max = detect_max_pair(root_dir, video_prefix)
    if detected_max == 0:
        detected_max = 42

    # Determine start and end values based on -r/--range or defaults
    if args.range:
        start_val, end_val_raw = args.range
        end_val = detected_max if end_val_raw == "max" else int(end_val_raw)
    else:
        start_val = args.start
        end_val = detected_max if args.end is None else args.end

    tmats_path = config_params.get("tmats_path", "./transformation_matrix.npy")

    print(f"Loaded Master Config: {config_path.name}", flush=True)
    if tracking_config_path != config_path:
        print(f"Loaded Default Tracking Config: {tracking_config_path.name}", flush=True)
    if left_config_path:
        print(f"Loaded Left Channel Config: {left_config_path.name}", flush=True)
    if right_config_path:
        print(f"Loaded Right Channel Config: {right_config_path.name}", flush=True)

    print(f"Using Video/Folder Prefix: '{video_prefix}'", flush=True)
    print(f"Using Brightfield Prefix:  '{bf_prefix if bf_prefix else (video_prefix + ' [i-1]')}'", flush=True)
    print(f"Target Pair Range: {start_val} to {end_val} (step={args.step}) [Max Detected: {detected_max}]", flush=True)
    print(f"Tasks Parsed: {task_list}", flush=True)
    print(f"  * Run Preprocessing: {run_preprocess}", flush=True)
    print(f"  * Run Tracking Tasks: {tracking_tasks}", flush=True)
    print(f"  * Run FOV Summary:    {run_fovs}\n", flush=True)

    try:
        if run_preprocess:
            config_dir = normalize_path(config_path.parent)
            static_bf_path = None
            raw_bf_cfg = config_params.get("bf_path", "").strip()
            if raw_bf_cfg:
                cand_bf = Path(raw_bf_cfg) if Path(raw_bf_cfg).is_absolute() else normalize_path(config_dir / raw_bf_cfg)
                if cand_bf.is_file():
                    static_bf_path = cand_bf

            matched_pairs = discover_and_print_pairs(
                root_dir,
                video_prefix,
                bf_prefix,
                start_val,
                end_val,
                args.step,
                static_bf_path=static_bf_path
            )

            step_1_preprocessing(
                config_path,
                video_prefix,
                bf_prefix,
                start_val,
                end_val,
                args.step,
                precomputed_pairs=matched_pairs
            )

        if tracking_tasks:
            step_2_tracking(
                tracking_config_path,
                video_prefix,
                start_val,
                end_val,
                args.step,
                tracking_tasks=tracking_tasks,
                left_config_path=left_config_path,
                right_config_path=right_config_path
            )

        if run_fovs:
            step_3_fields_of_view(config_path, tmats_path)

        print("\nPipeline execution completed successfully!", flush=True)
    finally:
        # Clean up temporary stage config files across all config directories
        config_dirs = {
            normalize_path(cfg.parent)
            for cfg in [config_path, tracking_config_path, left_config_path, right_config_path]
            if cfg is not None and cfg.exists()
        }
        for c_dir in config_dirs:
            for temp_file in c_dir.glob(".temp_*_config.txt"):
                try:
                    temp_file.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()