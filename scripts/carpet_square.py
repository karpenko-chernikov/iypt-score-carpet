from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
import os
import math
import re
import time
import sys
from tqdm import tqdm

# ---------- Paths ----------
FILE_NAME = str(Path(__file__).resolve().parents[1] / "data" / "restored_battles.txt")
OUTPUT_ROOT = "output_вр"

# ---------- English labels (year ticks must fit 39 rows without overlap) ----------
YEAR_LABEL_SIZE = 7
AXIS_LABEL_SIZE = 12
CBAR_TICK_SIZE = 10
CBAR_LABEL_SIZE = 12
CBAR_LABEL = "Score"
YEAR_AXIS_LABEL = "Year"
SCORE_INDEX_LABEL = "Score index"
ONLY_YEARLY = "--yearly-only" in sys.argv

# ---------- 1. Read file ----------
print("=" * 72)
print("STEP 1/4  Reading battle scores from restored_battles.txt")
print("=" * 72)
all_values = []
years = []

with open(FILE_NAME, "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

i = 0
while i < len(lines):
    line = lines[i]
    if re.match(r"^\d{4}-[^-]+-[A-Z]$", line):
        year_match = re.match(r"^(\d{4})", line)
        if year_match:
            year = int(year_match.group(1))
            i += 1
            while i < len(lines) and not re.match(r"^\d{4}-[^-]+-[A-Z]$", lines[i]):
                parts = lines[i].split()
                for p in parts:
                    try:
                        val = float(p)
                        if val.is_integer() and 1 <= val <= 10:
                            all_values.append(int(val))
                            years.append(year)
                    except ValueError:
                        pass
                i += 1
    else:
        i += 1

print(f"  Total scores: {len(all_values)}")
if not all_values:
    print("  ERROR: no scores found.")
    sys.exit(1)

print(f"  Score range: {min(all_values)} – {max(all_values)}")
print(f"  Years: {min(years)} – {max(years)}  ({len(set(years))} unique)")
if 2026 not in years:
    print("  WARNING: year 2026 is missing from the data!")
else:
    n_2026 = sum(1 for y in years if y == 2026)
    print(f"  Year 2026: {n_2026} scores included")

# ---------- 2. Matrices ----------
print()
print("=" * 72)
print("STEP 2/4  Building matrices")
print("=" * 72)

N = math.ceil(math.sqrt(len(all_values)))
square_matrix = np.full((N, N), np.nan)
for i, val in enumerate(all_values):
    square_matrix[i // N, i % N] = val
print(f"  Square matrix: {square_matrix.shape}")

year_to_values = {}
for year, val in zip(years, all_values):
    year_to_values.setdefault(year, []).append(val)

sorted_years = sorted(year_to_values.keys())
max_len = max(len(vals) for vals in year_to_values.values())

yearly_matrix = np.full((len(sorted_years), max_len), np.nan)
for i, y in enumerate(sorted_years):
    vals = year_to_values[y]
    yearly_matrix[i, : len(vals)] = vals
print(f"  Yearly matrix: {yearly_matrix.shape}  (rows={sorted_years[0]}..{sorted_years[-1]})")


def interpolate_array(arr, target_len):
    if len(arr) == target_len:
        return arr
    x_old = np.linspace(0, 1, len(arr))
    x_new = np.linspace(0, 1, target_len)
    return np.interp(x_new, x_old, arr)


yearly_square_matrix = np.full((len(sorted_years), max_len), np.nan)
for i, y in enumerate(sorted_years):
    vals = np.array(year_to_values[y])
    if len(vals) == 1:
        yearly_square_matrix[i, :] = vals[0]
    else:
        yearly_square_matrix[i, :] = interpolate_array(vals, max_len)
print(f"  Yearly-square (interpolated) matrix: {yearly_square_matrix.shape}")

# ---------- 3. Parameters ----------
print()
print("=" * 72)
print("STEP 3/4  Palette / rendering parameters")
print("=" * 72)

DPI = 300
PIXELS_PER_CELL = 30
SCREEN_HEIGHT_PX = 1400
SCREEN_WIDTH_PX = 2200

tab20_hex = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#aec7e8",
    "#ffbb78",
    "#98df8a",
    "#ff9896",
    "#c5b0d5",
    "#c49c94",
    "#f7b6d2",
    "#c7c7c7",
    "#dbdb8d",
    "#9edae5",
]
color_names = [
    "blue",
    "orange",
    "green",
    "red",
    "purple",
    "brown",
    "pink",
    "gray",
    "olive",
    "cyan",
    "light_blue",
    "light_orange",
    "light_green",
    "light_red",
    "light_purple",
    "light_brown",
    "light_pink",
    "light_gray",
    "light_olive",
    "light_cyan",
]
colors_list = [
    (f"{i + 1:02d}_{color_names[i]}_{hex_code[1:]}", hex_code)
    for i, hex_code in enumerate(tab20_hex)
]

gammas = np.round(np.linspace(0.2, 3.0, 15), 1).tolist()
gradient_names = [
    "viridis",
    "plasma",
    "inferno",
    "magma",
    "cividis",
    "coolwarm",
    "RdYlGn",
    "Spectral",
    "seismic",
    "rainbow",
    "jet",
    "turbo",
    "hot",
    "cool",
    "spring",
    "summer",
    "autumn",
    "winter",
    "gist_earth",
    "terrain",
]

TOTAL_YEARLY = (
    len(gammas)  # yearly gray
    + len(colors_list) * len(gammas)  # yearly color
    + len(gradient_names)  # yearly gradient
    + len(gammas)  # yearly-square gray
    + len(colors_list) * len(gammas)  # yearly-square color
    + len(gradient_names)  # yearly-square gradient
)
TOTAL_SQUARE = (
    len(gammas)  # square gray
    + len(colors_list) * len(gammas)  # square color
    + len(gradient_names)  # square gradient
)
TOTAL_FILES = TOTAL_YEARLY if ONLY_YEARLY else (TOTAL_SQUARE + TOTAL_YEARLY)

print(f"  DPI={DPI}, pixels/cell={PIXELS_PER_CELL}")
print(f"  Colors={len(colors_list)}, gammas={len(gammas)}, gradients={len(gradient_names)}")
print(f"  Mode: {'yearly only' if ONLY_YEARLY else 'all carpets'}")
print(f"  Planned PNG files: {TOTAL_FILES}")
print(f"  Output folder: {OUTPUT_ROOT}/")
print(f"  Labels: English, year ticks={YEAR_LABEL_SIZE}pt, axes={AXIS_LABEL_SIZE}pt, cbar={CBAR_TICK_SIZE}pt")


# ---------- 4. Save helpers ----------
def save_with_axes(matrix, folder, name, cmap, vmin=1, vmax=10, ylabels=None, gamma=1.0):
    os.makedirs(folder, exist_ok=True)
    h, w = matrix.shape

    fig_height = SCREEN_HEIGHT_PX / DPI
    aspect_ratio = w / h
    fig_width = fig_height * aspect_ratio * 0.45

    max_width = SCREEN_WIDTH_PX / DPI
    if fig_width > max_width:
        fig_width = max_width

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=DPI)
    if gamma != 1.0:
        norm = PowerNorm(gamma, vmin=vmin, vmax=vmax)
        im = ax.imshow(
            matrix, cmap=cmap, interpolation="nearest", aspect="auto", norm=norm
        )
    else:
        im = ax.imshow(
            matrix,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
            aspect="auto",
        )

    if ylabels is not None:
        ax.set_yticks(range(len(ylabels)))
        ax.set_yticklabels([str(y) for y in ylabels], fontsize=YEAR_LABEL_SIZE)
        ax.set_ylabel(YEAR_AXIS_LABEL, fontsize=AXIS_LABEL_SIZE, labelpad=6)
    else:
        ax.set_ylabel("")

    ax.set_xticks([])
    ax.set_xlabel(SCORE_INDEX_LABEL, fontsize=AXIS_LABEL_SIZE, labelpad=6)
    ax.tick_params(axis="y", which="major", length=3, width=0.8, pad=2)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, fraction=0.046, pad=0.04)
    cbar.set_ticks(np.arange(1, vmax + 1, 1))
    cbar.ax.tick_params(labelsize=CBAR_TICK_SIZE, length=5, width=1.2)
    cbar.set_label(CBAR_LABEL, fontsize=CBAR_LABEL_SIZE, labelpad=12)

    plt.tight_layout()
    plt.savefig(os.path.join(folder, name + ".png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def save_no_axes(matrix, folder, name, cmap, vmin=1, vmax=10, gamma=1.0):
    os.makedirs(folder, exist_ok=True)
    h, w = matrix.shape
    figsize = (w * PIXELS_PER_CELL / DPI, h * PIXELS_PER_CELL / DPI)
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)

    if gamma != 1.0:
        norm = PowerNorm(gamma, vmin=vmin, vmax=vmax)
        im = ax.imshow(
            matrix, cmap=cmap, interpolation="nearest", aspect="equal", norm=norm
        )
    else:
        im = ax.imshow(
            matrix,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
            aspect="equal",
        )

    ax.axis("off")
    cbar = fig.colorbar(
        im, ax=ax, shrink=0.55, location="right", fraction=0.046, pad=0.04
    )
    cbar.set_ticks(np.arange(1, vmax + 1, 1))
    cbar.ax.tick_params(labelsize=CBAR_TICK_SIZE + 4, length=6, width=1.4)
    cbar.set_label(CBAR_LABEL, fontsize=CBAR_LABEL_SIZE + 4, labelpad=14)

    plt.subplots_adjust(left=0.05, right=0.85, top=0.95, bottom=0.05)
    plt.savefig(
        os.path.join(folder, name + ".png"),
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)


# ---------- 5. Full generation with detailed progress ----------
print()
print("=" * 72)
print("STEP 4/4  Generating all carpets")
print("=" * 72)

start_total = time.time()
os.makedirs(OUTPUT_ROOT, exist_ok=True)

jobs = []

# 5.1–5.3 Square variants (skipped with --yearly-only)
if not ONLY_YEARLY:
    for gamma in gammas:
        name = f"carpet_gray_gamma{gamma:.1f}".replace(".", "_")
        jobs.append(
            (
                "Square / grayscale",
                f"{OUTPUT_ROOT}/Квадрат чб",
                name,
                "no_axes",
                square_matrix,
                "gray_r",
                None,
                gamma,
            )
        )

    for folder_name, hex_color in colors_list:
        for gamma in gammas:
            name = f"carpet_{folder_name}_gamma{gamma:.1f}".replace(".", "_")
            jobs.append(
                (
                    f"Square / color / {folder_name}",
                    f"{OUTPUT_ROOT}/Квадрат цвет/{folder_name}",
                    name,
                    "no_axes",
                    square_matrix,
                    ("custom", folder_name, hex_color),
                    None,
                    gamma,
                )
            )

    for gname in gradient_names:
        name = f"carpet_gradient_{gname}_square"
        jobs.append(
            (
                f"Square / gradient / {gname}",
                f"{OUTPUT_ROOT}/Квадрат градиент",
                name,
                "no_axes",
                square_matrix,
                gname,
                None,
                1.0,
            )
        )

# 5.4 Yearly gray
for gamma in gammas:
    name = f"yearly_gray_gamma{gamma:.1f}".replace(".", "_")
    jobs.append(
        (
            "By year / grayscale",
            f"{OUTPUT_ROOT}/По годам чб",
            name,
            "with_axes",
            yearly_matrix,
            "gray_r",
            sorted_years,
            gamma,
        )
    )

# 5.5 Yearly color
for folder_name, hex_color in colors_list:
    for gamma in gammas:
        name = f"yearly_{folder_name}_gamma{gamma:.1f}".replace(".", "_")
        jobs.append(
            (
                f"By year / color / {folder_name}",
                f"{OUTPUT_ROOT}/По годам цвет/{folder_name}",
                name,
                "with_axes",
                yearly_matrix,
                ("custom", folder_name, hex_color),
                sorted_years,
                gamma,
            )
        )

# 5.6 Yearly gradient
for gname in gradient_names:
    name = f"yearly_gradient_{gname}"
    jobs.append(
        (
            f"By year / gradient / {gname}",
            f"{OUTPUT_ROOT}/По годам градиент",
            name,
            "with_axes",
            yearly_matrix,
            gname,
            sorted_years,
            1.0,
        )
    )

# 5.7 Yearly-square gray
for gamma in gammas:
    name = f"yearly_square_gray_gamma{gamma:.1f}".replace(".", "_")
    jobs.append(
        (
            "By year (square) / grayscale",
            f"{OUTPUT_ROOT}/По годам в квадрате чб",
            name,
            "with_axes",
            yearly_square_matrix,
            "gray_r",
            sorted_years,
            gamma,
        )
    )

# 5.8 Yearly-square color
for folder_name, hex_color in colors_list:
    for gamma in gammas:
        name = f"yearly_square_{folder_name}_gamma{gamma:.1f}".replace(".", "_")
        jobs.append(
            (
                f"By year (square) / color / {folder_name}",
                f"{OUTPUT_ROOT}/По годам в квадрате цвет/{folder_name}",
                name,
                "with_axes",
                yearly_square_matrix,
                ("custom", folder_name, hex_color),
                sorted_years,
                gamma,
            )
        )

# 5.9 Yearly-square gradient
for gname in gradient_names:
    name = f"yearly_square_gradient_{gname}"
    jobs.append(
        (
            f"By year (square) / gradient / {gname}",
            f"{OUTPUT_ROOT}/По годам в квадрате градиент",
            name,
            "with_axes",
            yearly_square_matrix,
            gname,
            sorted_years,
            1.0,
        )
    )

assert len(jobs) == TOTAL_FILES, f"job count mismatch: {len(jobs)} vs {TOTAL_FILES}"

pbar = tqdm(
    jobs,
    total=TOTAL_FILES,
    desc="Generating",
    unit="img",
    ncols=120,
    bar_format=(
        "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}"
    ),
    dynamic_ncols=True,
    mininterval=0.2,
)

for section, folder, name, mode, matrix, cmap_spec, ylabels, gamma in pbar:
    gamma_tag = f"gamma={gamma:.1f}" if gamma != 1.0 else "gamma=1.0"
    pbar.set_postfix_str(
        f"{section} | {name}.png | {gamma_tag}", refresh=False
    )
    pbar.set_description(f"[{section}]")

    if isinstance(cmap_spec, tuple) and cmap_spec[0] == "custom":
        _, folder_name, hex_color = cmap_spec
        cmap = LinearSegmentedColormap.from_list(
            folder_name, ["white", hex_color], N=256
        )
    else:
        cmap = cmap_spec

    if mode == "no_axes":
        save_no_axes(matrix, folder, name, cmap=cmap, vmin=1, vmax=10, gamma=gamma)
    else:
        save_with_axes(
            matrix,
            folder,
            name,
            cmap=cmap,
            vmin=1,
            vmax=10,
            gamma=gamma,
            ylabels=ylabels,
        )

pbar.close()

total_time = time.time() - start_total
print()
print("=" * 72)
print("DONE")
print("=" * 72)
print(f"  Created: {TOTAL_FILES} PNG files")
print(f"  Time:    {total_time:.1f} s  ({total_time / 60:.1f} min)")
print(f"  Speed:   {TOTAL_FILES / total_time:.2f} img/s")
print(f"  Folder:  {os.path.abspath(OUTPUT_ROOT)}")
print(f"  Years:   {sorted_years[0]} – {sorted_years[-1]} (includes 2026)")
print(f"  Labels:  English, enlarged (Year / Score index / Score)")
print("=" * 72)
