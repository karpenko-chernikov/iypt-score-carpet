import numpy as np
import matplotlib.pyplot as plt
import re

# ---------- 1. Read file ----------
FILE_NAME = "restored_battles.txt"
print("Reading file...")
all_values = []
years = []

with open(FILE_NAME, 'r', encoding='utf-8') as f:
    lines = [line.strip() for line in f if line.strip()]

i = 0
while i < len(lines):
    line = lines[i]
    if re.match(r'^\d{4}-[^-]+-[A-Z]$', line):
        year_match = re.match(r'^(\d{4})', line)
        if year_match:
            year = int(year_match.group(1))
            i += 1
            while i < len(lines) and not re.match(r'^\d{4}-[^-]+-[A-Z]$', lines[i]):
                parts = lines[i].split()
                for p in parts:
                    try:
                        val = float(p)
                        if val.is_integer() and 1 <= val <= 10:
                            all_values.append(int(val))
                            years.append(year)
                    except Exception:
                        pass
                i += 1
    else:
        i += 1

print(f"Total scores: {len(all_values)}")
print(f"Year range: {min(years)} – {max(years)}")
if not all_values:
    print("Error: no scores found.")
    exit()

# ---------- 2. Group by year ----------
year_to_values = {}
for year, val in zip(years, all_values):
    year_to_values.setdefault(year, []).append(val)

sorted_years = sorted(year_to_values.keys())
max_len = max(len(vals) for vals in year_to_values.values())

yearly_matrix = np.full((len(sorted_years), max_len), np.nan)
for i, y in enumerate(sorted_years):
    vals = year_to_values[y]
    yearly_matrix[i, :len(vals)] = vals

# ---------- 3. Shared parameters ----------
FONT_SIZE_RISKS = 28
FONT_SIZE_SQUARE = 36
AXIS_LINEWIDTH = 3.5
TICK_WIDTH = 2.5
TICK_LENGTH = 10
DPI = 600

step = 500
if max_len < 100:
    step = 50
elif max_len < 500:
    step = 100

xticks = []
xticklabels = []
for x in range(0, max_len, step):
    xticks.append(x)
    xticklabels.append(str(x))

if xticks[-1] + step < max_len:
    xticks.append(max_len - 1)
    xticklabels.append(str(max_len - 1))


def style_axes(ax, font_size):
    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LINEWIDTH)
        spine.set_color('black')
    ax.tick_params(
        axis='both',
        which='major',
        width=TICK_WIDTH,
        length=TICK_LENGTH,
        labelsize=font_size,
    )
    ax.xaxis.label.set_size(font_size)
    ax.yaxis.label.set_size(font_size)


# ---------- 4. Chart 1: ticks every 5th year ----------
fig1, ax1 = plt.subplots(figsize=(18, 12))
im1 = ax1.imshow(
    yearly_matrix, cmap='jet', vmin=1, vmax=10, aspect='auto', interpolation='nearest'
)

ax1.set_yticks(range(len(sorted_years)))
labels_yearly = []
for i, y in enumerate(sorted_years):
    if i % 5 == 0 or y == sorted_years[-1]:
        labels_yearly.append(str(y))
    else:
        labels_yearly.append("")
ax1.set_yticklabels(labels_yearly, fontsize=FONT_SIZE_RISKS)
ax1.set_ylabel("Year", fontsize=FONT_SIZE_RISKS)

ax1.set_xticks(xticks)
ax1.set_xticklabels(xticklabels, fontsize=FONT_SIZE_RISKS)
ax1.set_xlabel("Ordinal score number within a single tournament", fontsize=FONT_SIZE_RISKS)
style_axes(ax1, FONT_SIZE_RISKS)

cbar1 = fig1.colorbar(im1, ax=ax1, shrink=0.8, label="Score value (1–10)")
cbar1.set_ticks(np.arange(1, 11, 1))
cbar1.ax.tick_params(labelsize=FONT_SIZE_RISKS, width=TICK_WIDTH, length=TICK_LENGTH)
cbar1.ax.yaxis.label.set_size(FONT_SIZE_RISKS)
cbar1.outline.set_linewidth(AXIS_LINEWIDTH)

plt.tight_layout()
plt.savefig("yearly_gradient_jet_yearly_5.png", dpi=DPI, bbox_inches='tight')
plt.close(fig1)
print("✅ Saved: yearly_gradient_jet_yearly_5.png")

# ---------- 5. Chart 2: square, all years labeled ----------
fig2, ax2 = plt.subplots(figsize=(20, 18))
im2 = ax2.imshow(
    yearly_matrix, cmap='jet', vmin=1, vmax=10, aspect='auto', interpolation='nearest'
)

ax2.set_yticks(range(len(sorted_years)))
ax2.set_yticklabels(sorted_years, fontsize=FONT_SIZE_SQUARE)
ax2.set_ylabel("Year", fontsize=FONT_SIZE_SQUARE)

ax2.set_xticks(xticks)
ax2.set_xticklabels(xticklabels, fontsize=FONT_SIZE_SQUARE)
ax2.set_xlabel("Ordinal score number within a single tournament", fontsize=FONT_SIZE_SQUARE)
style_axes(ax2, FONT_SIZE_SQUARE)

cbar2 = fig2.colorbar(im2, ax=ax2, shrink=0.7, label="Score value (1–10)")
cbar2.set_ticks(np.arange(1, 11, 1))
cbar2.ax.tick_params(labelsize=FONT_SIZE_SQUARE, width=TICK_WIDTH, length=TICK_LENGTH)
cbar2.ax.yaxis.label.set_size(FONT_SIZE_SQUARE)
cbar2.outline.set_linewidth(AXIS_LINEWIDTH)

plt.tight_layout()
plt.savefig("yearly_gradient_jet_square.png", dpi=DPI, bbox_inches='tight')
plt.close(fig2)
print("✅ Saved: yearly_gradient_jet_square.png")

print("\n✅ Done! Both charts created (including 2026).")
print(f"   - Every-5th-year labels: font {FONT_SIZE_RISKS} pt")
print(f"   - Square chart: font {FONT_SIZE_SQUARE} pt")
print(f"   - DPI: {DPI}")
