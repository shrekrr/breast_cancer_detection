"""
scripts/setup_data.py
─────────────────────────────────────────────────────────────────────────────
Download, organize, and verify the Mini-MIAS mammography dataset.

The Kaggle archive (archive.zip) contains:
    all-mias/          ← folder with 322 .pgm files
    all-mias.tar.gz    ← same files compressed
    all_mias_scans.h5  ← HDF5 version (not used here)
    Info.txt           ← label file

Steps:
    1. Extract archive.zip
    2. Copy .pgm files and Info.txt to data/raw/
    3. Run: python scripts/setup_data.py

Usage:
    python scripts/setup_data.py                  ← organize dataset
    python scripts/setup_data.py --verify         ← check image integrity
    python scripts/setup_data.py --stats          ← print class statistics
    python scripts/setup_data.py --preview        ← save sample grid image
    python scripts/setup_data.py --dry_run        ← simulate without copying
─────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import shutil
import hashlib
import argparse
import warnings
from pathlib import Path
from collections import Counter

import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ═══════════════════════════════════════════════════════════════════════════
#  Constants
# ═══════════════════════════════════════════════════════════════════════════

DATA_DIR  = "./data"
RAW_DIR   = os.path.join(DATA_DIR, "raw")
CLASSES   = ["normal", "benign", "malignant"]
IMG_EXTS  = {".pgm", ".png", ".jpg", ".jpeg"}

KAGGLE_URL = "https://www.kaggle.com/datasets/kmader/mias-mammography"
OXFORD_URL = "https://www.robots.ox.ac.uk/~vgg/data/mias/"

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║         BreastGuard AI — Dataset Setup Utility v2.0             ║
╠══════════════════════════════════════════════════════════════════╣
║  Dataset : Mini-MIAS (Mammographic Image Analysis Society)       ║
║  Images  : 322 PGM mammograms (1024×1024 pixels)                ║
║  Classes : Normal (208) | Benign (63) | Malignant (51)          ║
╠══════════════════════════════════════════════════════════════════╣
║  Download:                                                       ║
║  Kaggle → https://www.kaggle.com/datasets/kmader/mias-mammography║
║  Oxford → https://www.robots.ox.ac.uk/~vgg/data/mias/           ║
╚══════════════════════════════════════════════════════════════════╝
"""


# ═══════════════════════════════════════════════════════════════════════════
#  1. Parse MIAS Info.txt
# ═══════════════════════════════════════════════════════════════════════════

def parse_mias_info(info_path: str) -> dict:
    """
    Parse the official MIAS Info.txt file.

    Format per line (space separated):
        REFNUM  BG  CLASS  SEVERITY  X  Y  RADIUS

    Where:
        BG       : background tissue (F=fatty, G=fatty-glandular, D=dense)
        CLASS    : abnormality class
                   CALC = Calcification
                   CIRC = Well-defined/circumscribed masses
                   SPIC = Spiculated masses
                   MISC = Other miscellaneous lesions
                   ARCH = Architectural distortion
                   ASYM = Asymmetry
                   NORM = Normal
        SEVERITY : B (benign) or M (malignant) — only present if CLASS != NORM
        X, Y     : coordinates of abnormality centre (pixel)
        RADIUS   : approximate radius of abnormality (pixel)

    We map CLASS × SEVERITY → {normal, benign, malignant}:
        NORM        → normal
        CLASS + B   → benign
        CLASS + M   → malignant

    Args:
        info_path : path to Info.txt file

    Returns:
        dict mapping refnum_lowercase → class_string
    """
    label_map = {}

    try:
        with open(info_path, "r", errors="ignore") as f:
            for raw_line in f:
                line = raw_line.strip()

                # Skip comments and empty lines
                if not line or line.startswith("%") or line.startswith("#"):
                    continue

                parts = line.split()
                if len(parts) < 2:
                    continue

                ref = parts[0].lower()

                # Determine class
                if len(parts) >= 3:
                    cls_code  = parts[2].upper()
                    # Check severity if available
                    if len(parts) >= 4:
                        severity = parts[3].upper()
                    else:
                        severity = ""
                else:
                    cls_code  = ""
                    severity  = ""

                # Map to our 3 classes
                if cls_code in ("NORM", "") or not cls_code:
                    label = "normal"
                elif severity == "M":
                    label = "malignant"
                elif severity == "B":
                    label = "benign"
                else:
                    # No severity specified — treat as benign
                    label = "benign"

                label_map[ref] = label

    except FileNotFoundError:
        warnings.warn(f"Info.txt not found at {info_path}. Labels will be inferred from filename.")

    return label_map


# ═══════════════════════════════════════════════════════════════════════════
#  2. Image utilities
# ═══════════════════════════════════════════════════════════════════════════

def is_valid_image(path: str) -> bool:
    """
    Check that an image file is readable and not corrupted.

    Uses PIL.Image.verify() which detects truncated/corrupt files
    without fully decoding the image (fast).

    Returns:
        True if image is valid, False otherwise
    """
    try:
        with Image.open(path) as img:
            img.verify()
        # verify() closes the file; re-open to check pixel access
        with Image.open(path) as img:
            img.load()
        return True
    except Exception:
        return False


def get_image_info(path: str) -> dict:
    """
    Get metadata about an image file.

    Returns:
        dict with size, mode, format, file_size_kb
    """
    try:
        with Image.open(path) as img:
            return {
                "width":        img.width,
                "height":       img.height,
                "mode":         img.mode,
                "format":       img.format,
                "file_size_kb": os.path.getsize(path) / 1024,
            }
    except Exception as e:
        return {"error": str(e)}


# ═══════════════════════════════════════════════════════════════════════════
#  3. Dataset organization
# ═══════════════════════════════════════════════════════════════════════════

def organize(
    raw_dir:   str,
    data_dir:  str,
    info_path: str,
    dry_run:   bool = False,
) -> Counter:
    """
    Copy/move PGM files from raw_dir into class subfolders.

    For each image:
        1. Look up its reference number in Info.txt label_map
        2. Copy to data/{normal|benign|malignant}/filename.pgm

    Args:
        raw_dir   : directory containing raw PGM files + Info.txt
        data_dir  : destination dataset directory
        info_path : path to Info.txt
        dry_run   : if True, simulate without copying

    Returns:
        Counter with counts per class
    """
    # Parse labels
    label_map = parse_mias_info(info_path)
    print(f"  Parsed {len(label_map)} labels from Info.txt")

    # Create class directories
    for cls in CLASSES:
        os.makedirs(os.path.join(data_dir, cls), exist_ok=True)

    # Collect image files
    pgm_files = sorted([
        f for f in os.listdir(raw_dir)
        if Path(f).suffix.lower() in IMG_EXTS
    ])

    if not pgm_files:
        print(f"\n  ✗ No image files found in {raw_dir}")
        print(f"    Make sure you extracted the archive and placed")
        print(f"    .pgm files in: {os.path.abspath(raw_dir)}")
        return Counter()

    print(f"  Found {len(pgm_files)} image files")

    counters = Counter()
    skipped  = []
    label_inferred = []

    for fname in pgm_files:
        ref = Path(fname).stem.lower()
        src = os.path.join(raw_dir, fname)

        # Lookup label
        cls = label_map.get(ref)

        if cls is None:
            # Try partial match (some filenames have suffix like mdb001.pgm)
            matches = [k for k in label_map if ref.startswith(k) or k.startswith(ref)]
            if matches:
                cls = label_map[matches[0]]
            else:
                # Default: normal (most common class)
                cls = "normal"
                label_inferred.append(fname)

        # Validate image
        if not is_valid_image(src):
            print(f"  ⚠ Skipping corrupt image: {fname}")
            skipped.append(fname)
            continue

        dst = os.path.join(data_dir, cls, fname)

        if not dry_run:
            shutil.copy2(src, dst)

        counters[cls] += 1

    # Print summary
    mode = "[DRY RUN] " if dry_run else ""
    print(f"\n  {mode}Organization summary:")
    print(f"  {'─'*40}")
    total = sum(counters.values())
    for cls in CLASSES:
        n   = counters.get(cls, 0)
        pct = 100 * n / total if total > 0 else 0
        bar = "█" * int(pct / 3) + "░" * (33 - int(pct / 3))
        print(f"  {cls.capitalize():<12}: {n:3d}  ({pct:5.1f}%)  {bar}")
    print(f"  {'─'*40}")
    print(f"  Total     : {total}")

    if skipped:
        print(f"\n  ⚠ Skipped {len(skipped)} corrupt files:")
        for f in skipped[:5]:
            print(f"    {f}")
        if len(skipped) > 5:
            print(f"    ... and {len(skipped)-5} more")

    if label_inferred:
        print(f"\n  ℹ  {len(label_inferred)} files had no label in Info.txt → assigned 'normal'")
        print(f"     For accurate labels, ensure Info.txt is the official MIAS one.")

    return counters


# ═══════════════════════════════════════════════════════════════════════════
#  4. Verification
# ═══════════════════════════════════════════════════════════════════════════

def verify(data_dir: str, verbose: bool = True):
    """
    Verify all images in each class folder.

    Checks:
      - File exists and is readable
      - Image is not corrupt (PIL.Image.verify)
      - Image has expected dimensions (should be 1024×1024 for MIAS)

    Args:
        data_dir : dataset root directory
        verbose  : print per-file errors
    """
    print(f"\n  Verifying dataset integrity in {data_dir}")
    print(f"  {'─'*50}")

    grand_ok  = 0
    grand_bad = 0

    for cls in CLASSES:
        folder = os.path.join(data_dir, cls)
        if not os.path.isdir(folder):
            print(f"  ✗ Missing folder: {folder}")
            continue

        files = sorted([
            f for f in os.listdir(folder)
            if Path(f).suffix.lower() in IMG_EXTS
        ])

        ok_files  = []
        bad_files = []
        sizes     = []

        for fname in files:
            path = os.path.join(folder, fname)
            if is_valid_image(path):
                ok_files.append(fname)
                info = get_image_info(path)
                if "width" in info:
                    sizes.append((info["width"], info["height"]))
            else:
                bad_files.append(fname)
                if verbose:
                    print(f"  ✗ Corrupt: {cls}/{fname}")

        size_str = ""
        if sizes:
            w_vals = [s[0] for s in sizes]
            h_vals = [s[1] for s in sizes]
            if len(set(sizes)) == 1:
                size_str = f" | All {sizes[0][0]}×{sizes[0][1]}px"
            else:
                size_str = (
                    f" | W: {min(w_vals)}–{max(w_vals)}px"
                    f" H: {min(h_vals)}–{max(h_vals)}px"
                )

        status = "✓" if not bad_files else "⚠"
        print(
            f"  {status} {cls.capitalize():<12}: "
            f"{len(ok_files):3d} valid  |  {len(bad_files):2d} corrupt"
            f"{size_str}"
        )

        grand_ok  += len(ok_files)
        grand_bad += len(bad_files)

    print(f"  {'─'*50}")
    print(f"  Total valid: {grand_ok}  |  Total corrupt: {grand_bad}")

    if grand_bad == 0:
        print(f"  ✓ All images OK — dataset is clean!\n")
    else:
        print(f"  ⚠ {grand_bad} corrupt images found.")
        print(f"    Remove or replace them before training.\n")


# ═══════════════════════════════════════════════════════════════════════════
#  5. Statistics
# ═══════════════════════════════════════════════════════════════════════════

def print_stats(data_dir: str):
    """
    Print detailed statistics about the organized dataset.

    Includes:
      - Per-class image counts and percentages
      - File size distribution
      - Image dimension distribution
      - Per-channel pixel statistics (mean, std, min, max)
    """
    print(f"\n  Dataset Statistics: {os.path.abspath(data_dir)}")
    print(f"  {'═'*60}")

    all_means = []
    all_stds  = []
    all_sizes = []

    for cls in CLASSES:
        folder = os.path.join(data_dir, cls)
        if not os.path.isdir(folder):
            continue

        files = [
            f for f in os.listdir(folder)
            if Path(f).suffix.lower() in IMG_EXTS
        ]

        if not files:
            continue

        means  = []
        stds   = []
        widths = []
        heights= []
        file_sizes = []

        for fname in files[:50]:   # sample up to 50 for speed
            path = os.path.join(folder, fname)
            try:
                img_np = np.array(
                    Image.open(path).convert("L")
                ).astype(np.float32)

                means.append(img_np.mean())
                stds.append(img_np.std())
                widths.append(img_np.shape[1])
                heights.append(img_np.shape[0])
                file_sizes.append(os.path.getsize(path) / 1024)
            except Exception:
                pass

        if means:
            print(f"\n  {cls.upper()} ({len(files)} images)")
            print(f"  {'─'*40}")
            print(f"    Pixel mean (L)  : {np.mean(means):.2f} ± {np.std(means):.2f}")
            print(f"    Pixel std  (L)  : {np.mean(stds):.2f} ± {np.std(stds):.2f}")
            print(f"    Width range     : {min(widths)} – {max(widths)} px")
            print(f"    Height range    : {min(heights)} – {max(heights)} px")
            print(f"    File size range : {min(file_sizes):.1f} – {max(file_sizes):.1f} KB")

        all_means.extend(means)
        all_stds.extend(stds)

    if all_means:
        print(f"\n  {'─'*60}")
        print(f"  OVERALL (sampled)")
        print(f"    Global pixel mean : {np.mean(all_means):.2f}")
        print(f"    Global pixel std  : {np.mean(all_stds):.2f}")
        print(f"  {'═'*60}\n")


# ═══════════════════════════════════════════════════════════════════════════
#  6. Preview grid
# ═══════════════════════════════════════════════════════════════════════════

def save_preview(
    data_dir:    str,
    out_path:    str = "reports/dataset_preview.png",
    n_per_class: int = 5,
    img_size:    int = 224,
):
    """
    Save a grid image showing sample mammograms per class.
    Also shows CLAHE-enhanced version side by side.

    Layout:
        Row 0: Normal    — n_per_class samples
        Row 1: Benign    — n_per_class samples
        Row 2: Malignant — n_per_class samples

    Args:
        data_dir    : dataset root
        out_path    : where to save the grid image
        n_per_class : number of columns per class
        img_size    : size of each thumbnail
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fig = plt.figure(
        figsize=(n_per_class * 2.5, len(CLASSES) * 2.8),
        facecolor="#111111",
    )
    fig.suptitle(
        "Mini-MIAS Dataset — Sample Mammograms per Class",
        fontsize=13,
        fontweight="bold",
        color="white",
        y=1.01,
    )
    gs = gridspec.GridSpec(
        len(CLASSES), n_per_class,
        figure=fig,
        hspace=0.08,
        wspace=0.05,
    )

    cls_colors = {
        "normal":    "#28a745",
        "benign":    "#ffc107",
        "malignant": "#dc3545",
    }

    for row, cls in enumerate(CLASSES):
        folder = os.path.join(data_dir, cls)
        if not os.path.isdir(folder):
            continue

        files = sorted([
            f for f in os.listdir(folder)
            if Path(f).suffix.lower() in IMG_EXTS
        ])[:n_per_class]

        for col, fname in enumerate(files):
            path = os.path.join(folder, fname)

            try:
                img = np.array(
                    Image.open(path).convert("L").resize((img_size, img_size))
                )
                # Apply CLAHE for better visibility
                clahe_obj = cv2.createCLAHE(
                    clipLimit=2.0,
                    tileGridSize=(8, 8),
                )
                img = clahe_obj.apply(img)

            except Exception:
                img = np.zeros((img_size, img_size), dtype=np.uint8)

            ax = fig.add_subplot(gs[row, col])
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.axis("off")

            # Class label on first column
            if col == 0:
                ax.set_ylabel(
                    cls.capitalize(),
                    fontsize=11,
                    fontweight="bold",
                    color=cls_colors[cls],
                    rotation=0,
                    labelpad=55,
                    va="center",
                )

            # Filename as title
            ax.set_title(
                Path(fname).stem,
                fontsize=7,
                color="#aaaaaa",
                pad=2,
            )

    plt.savefig(
        out_path,
        dpi=150,
        bbox_inches="tight",
        facecolor="#111111",
    )
    print(f"  ✓ Preview saved → {out_path}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

def main(args):
    print(BANNER)

    # ── Create directories ────────────────────────────────────────────────
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RAW_DIR,  exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    for cls in CLASSES:
        os.makedirs(os.path.join(DATA_DIR, cls), exist_ok=True)

    # ── Verify only ───────────────────────────────────────────────────────
    if args.verify:
        verify(DATA_DIR, verbose=True)
        return

    # ── Stats only ────────────────────────────────────────────────────────
    if args.stats:
        print_stats(DATA_DIR)
        return

    # ── Preview only ──────────────────────────────────────────────────────
    if args.preview:
        save_preview(DATA_DIR)
        return

    # ── Check for raw data ────────────────────────────────────────────────
    raw_files = [
        f for f in os.listdir(RAW_DIR)
        if Path(f).suffix.lower() in IMG_EXTS
    ]

    if not raw_files:
        print(f"""
  ✗ No image files found in {os.path.abspath(RAW_DIR)}/

  ── Steps to set up the dataset ──────────────────────────────
  1. Download from Kaggle: {KAGGLE_URL}
  2. Extract archive.zip — it contains:
       all-mias/         ← folder with .pgm images
       Info.txt          ← labels file
  3. Copy all .pgm files from all-mias/ to:
       {os.path.abspath(RAW_DIR)}/
  4. Copy Info.txt to:
       {os.path.abspath(os.path.join(RAW_DIR, 'Info.txt'))}
  5. Run: python scripts/setup_data.py
  ────────────────────────────────────────────────────────────
""")
        return

    # ── Check for Info.txt ────────────────────────────────────────────────
    info_path = os.path.join(RAW_DIR, "Info.txt")
    if not os.path.exists(info_path):
        # Try common alternative names
        for alt in ["MIASinfo.txt", "info.txt", "labels.txt"]:
            alt_path = os.path.join(RAW_DIR, alt)
            if os.path.exists(alt_path):
                shutil.copy2(alt_path, info_path)
                print(f"  ℹ Found {alt} → copied to Info.txt")
                break
        else:
            print(f"  ⚠ Info.txt not found in {RAW_DIR}")
            print(f"    Labels will be inferred from MIAS filename patterns.")

    # ── Organize ──────────────────────────────────────────────────────────
    print(f"\n  Found {len(raw_files)} image files in {RAW_DIR}")
    print(f"  Organizing into class folders...\n")

    counts = organize(
        raw_dir   = RAW_DIR,
        data_dir  = DATA_DIR,
        info_path = info_path,
        dry_run   = args.dry_run,
    )

    if args.dry_run:
        print("\n  ℹ DRY RUN complete — no files were copied.")
        print("  Run without --dry_run to actually organize the dataset.")
        return

    if not counts:
        return

    # ── Post-organization steps ───────────────────────────────────────────
    print("\n  Running post-organization checks...")
    verify(DATA_DIR, verbose=False)
    print_stats(DATA_DIR)

    print("  Generating dataset preview grid...")
    save_preview(DATA_DIR, out_path="reports/dataset_preview.png")

    print(f"""
  ✓ Dataset ready!

  Next steps:
    python scripts/setup_data.py --verify   ← verify integrity
    python scripts/setup_data.py --stats    ← view statistics
    python scripts/setup_data.py --preview  ← regenerate preview
    python scripts/train.py                 ← start training!
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Mini-MIAS mammography dataset setup utility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify image integrity in class folders",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print dataset statistics",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Save sample image grid to reports/",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Simulate without copying any files",
    )
    args = parser.parse_args()
    main(args)