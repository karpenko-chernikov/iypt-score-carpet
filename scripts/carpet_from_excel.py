import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
import os
import re
import math
import time

# ---------- ANSI-цвета для вывода ----------
class Color:
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    END = '\033[0m'

def print_step(msg):
    print(Color.BLUE + Color.BOLD + "► " + msg + Color.END)
def print_info(msg):
    print(Color.GREEN + "  ✓ " + msg + Color.END)
def print_warn(msg):
    print(Color.YELLOW + "  ⚠ " + msg + Color.END)
def print_error(msg):
    print(Color.RED + "  ✗ " + msg + Color.END)

start_time = time.time()
def elapsed():
    return f"{time.time() - start_time:.1f} с"

# ---------- 1. Чтение Excel ----------
print_step("ШАГ 1: Чтение Excel-файла")
FILE_NAME = "1988-2025_iypt_table_history_pfs_small.xlsx"
try:
    df = pd.read_excel(FILE_NAME, sheet_name=0)
    print_info(f"Файл прочитан. Строк: {len(df)}, столбцов: {len(df.columns)}  ({elapsed()})")
except FileNotFoundError:
    print_error(f"Файл {FILE_NAME} не найден.")
    exit()

# ---------- 2. Поиск колонок SPm и i ----------
print_step("ШАГ 2: Поиск колонок SPm и i")
spm_cols = []
i_cols = []
for col in df.columns:
    if 'SPm' in str(col):
        spm_cols.append(col)
    if re.match(r'^i\d+$', str(col).strip()):
        i_cols.append(col)

def extract_number(s):
    nums = re.findall(r'\d+', str(s))
    return int(nums[0]) if nums else 0

spm_cols = sorted(spm_cols, key=extract_number)
i_cols = sorted(i_cols, key=extract_number)

if not spm_cols:
    print_error("Не найдено колонок SPm.")
    print("Доступные столбцы:", df.columns.tolist())
    exit()
print_info(f"Найдено {len(spm_cols)} колонок SPm: {spm_cols}")
print_info(f"Найдено {len(i_cols)} колонок i: {i_cols}")
if len(spm_cols) < 4:
    print_warn(f"Найдено только {len(spm_cols)} колонок SPm, ожидается 4.")

# ---------- 3. Извлечение данных ----------
print_step("ШАГ 3: Извлечение данных с учётом порядка выступлений")
if 'Year' not in df.columns:
    print_error("Столбец 'Year' не найден.")
    exit()

rows_data = []
total_expected = 3806
print_info("Обработка строк...")

for idx, row in df.iterrows():
    year_val = row['Year']
    if pd.isna(year_val):
        continue
    try:
        year = int(float(year_val))
    except:
        continue
    pairs = []
    for place_idx in range(len(spm_cols)):
        sp_col = spm_cols[place_idx]
        i_col = i_cols[place_idx] if place_idx < len(i_cols) else None
        if i_col is None:
            continue
        sp_val = row.get(sp_col)
        i_val = row.get(i_col)
        if pd.isna(sp_val) or pd.isna(i_val):
            continue
        try:
            sp = float(sp_val)
            order = int(float(i_val))
        except:
            continue
        pairs.append((order, sp))
    if not pairs:
        continue
    pairs.sort(key=lambda x: x[0])
    ordered_sp = [sp for _, sp in pairs]
    rows_data.append((year, ordered_sp))

records = []
for year, sp_list in rows_data:
    for sp in sp_list:
        records.append((year, sp))

print_info(f"Извлечено {len(records)} оценок SPm  ({elapsed()})")
if len(records) != total_expected:
    print_warn(f"Ожидалось {total_expected}, получено {len(records)}.")
if not records:
    print_error("Нет данных.")
    exit()

records.sort(key=lambda x: x[0])
all_sp = [r[1] for r in records]
print_info(f"Диапазон SPm: {min(all_sp):.1f} – {max(all_sp):.1f}")

# ---------- 4. Подготовка матриц ----------
print_step("ШАГ 4: Формирование матриц")
print_info("  • Квадратная матрица...")
N = math.ceil(math.sqrt(len(all_sp)))
square_matrix = np.full((N, N), np.nan)
for i, val in enumerate(all_sp):
    square_matrix[i // N, i % N] = val

print_info("  • Матрица по годам (разная ширина)...")
year_to_sp = {}
for year, sp in records:
    year_to_sp.setdefault(year, []).append(sp)
sorted_years = sorted(year_to_sp.keys())
max_len = max(len(lst) for lst in year_to_sp.values())
yearly_matrix = np.full((len(sorted_years), max_len), np.nan)
for i, y in enumerate(sorted_years):
    sps = year_to_sp[y]
    yearly_matrix[i, :len(sps)] = sps

print_info("  • Матрица по годам с интерполяцией до квадрата...")
def interpolate_array(arr, target_len):
    if len(arr) == target_len:
        return arr
    x_old = np.linspace(0, 1, len(arr))
    x_new = np.linspace(0, 1, target_len)
    return np.interp(x_new, x_old, arr)

yearly_square_matrix = np.full((len(sorted_years), max_len), np.nan)
for i, y in enumerate(sorted_years):
    sps = np.array(year_to_sp[y])
    if len(sps) == 1:
        yearly_square_matrix[i, :] = sps[0]
    else:
        yearly_square_matrix[i, :] = interpolate_array(sps, max_len)

print_info(f"Матрицы готовы. Квадрат {square_matrix.shape}, по годам {yearly_matrix.shape}  ({elapsed()})")

# ---------- 5. Настройки качества ----------
print_step("ШАГ 5: Настройка параметров качества")
DPI = 600
PIXELS_PER_CELL = 80
print_info(f"Разрешение: {DPI} DPI, ячейка: {PIXELS_PER_CELL} пикс.")
print_info("Ожидаемый размер одного PNG: 20–40 МБ")

# ---------- 6. Палитры ----------
tab20_hex = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
    '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5',
    '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5'
]
color_names = [
    'blue', 'orange', 'green', 'red', 'purple',
    'brown', 'pink', 'gray', 'olive', 'cyan',
    'light_blue', 'light_orange', 'light_green', 'light_red', 'light_purple',
    'light_brown', 'light_pink', 'light_gray', 'light_olive', 'light_cyan'
]
colors_list = [(f"{color_names[i]}_{tab20_hex[i][1:]}", tab20_hex[i]) for i in range(20)]

gammas = np.round(np.linspace(0.2, 3.0, 15), 1).tolist()
gradient_names = [
    'viridis', 'plasma', 'inferno', 'magma', 'cividis',
    'coolwarm', 'RdYlGn', 'Spectral', 'seismic', 'rainbow',
    'jet', 'turbo', 'hot', 'cool', 'spring', 'summer',
    'autumn', 'winter', 'gist_earth', 'terrain'
]

print_info(f"Цветов: {len(colors_list)}, гамм: {len(gammas)}, градиентов: {len(gradient_names)}")

# ---------- 7. Функции сохранения с улучшенным colorbar (тики 0,20,30,40,50,60) ----------
def setup_colorbar(cbar, vmin=0, vmax=60):
    """Устанавливает тики: 0, 20, 30, 40, 50, 60."""
    ticks = [0, 20, 30, 40, 50, 60]
    cbar.set_ticks(ticks)
    cbar.ax.tick_params(labelsize=4, pad=1)  # очень мелкий шрифт и минимальный отступ

def save_with_axes(matrix, folder, name, cmap, vmin=0, vmax=60,
                   ylabels=None, cbar_label="SPm", gamma=1.0):
    os.makedirs(folder, exist_ok=True)
    h, w = matrix.shape
    figsize = (w * PIXELS_PER_CELL / DPI, h * PIXELS_PER_CELL / DPI)
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    if gamma != 1.0:
        norm = PowerNorm(gamma, vmin=vmin, vmax=vmax)
        im = ax.imshow(matrix, cmap=cmap, interpolation='nearest', aspect='auto', norm=norm)
    else:
        im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest', aspect='auto')
    if ylabels is not None:
        ax.set_yticks(range(len(ylabels)))
        ax.set_yticklabels(ylabels, fontsize=6)
    ax.set_ylabel("Год", fontsize=8)
    ax.set_xticks([])
    ax.set_xlabel("")
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, label=cbar_label, fraction=0.046, pad=0.04)
    setup_colorbar(cbar, vmin, vmax)
    plt.tight_layout()
    plt.savefig(os.path.join(folder, name + '.png'), dpi=DPI, bbox_inches='tight')
    plt.close(fig)

def save_no_axes(matrix, folder, name, cmap, vmin=0, vmax=60, gamma=1.0):
    os.makedirs(folder, exist_ok=True)
    h, w = matrix.shape
    figsize = (w * PIXELS_PER_CELL / DPI, h * PIXELS_PER_CELL / DPI)
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    if gamma != 1.0:
        norm = PowerNorm(gamma, vmin=vmin, vmax=vmax)
        im = ax.imshow(matrix, cmap=cmap, interpolation='nearest', aspect='equal', norm=norm)
    else:
        im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest', aspect='equal')
    ax.axis('off')
    cbar = fig.colorbar(im, ax=ax, shrink=0.5, label="SPm", location='right', fraction=0.046, pad=0.04)
    setup_colorbar(cbar, vmin, vmax)
    plt.subplots_adjust(left=0.05, right=0.85, top=0.95, bottom=0.05)
    plt.savefig(os.path.join(folder, name + '.png'), dpi=DPI, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)

# ---------- 8. Генерация всех вариантов ----------
print_step("ШАГ 6: Генерация изображений")
total_files = 0
start_gen = time.time()

# 8.1. Квадрат чб
print_info("  → Квадрат чб (15 файлов)...")
folder = "output/Квадрат чб"
for gamma in gammas:
    name = f"carpet_gray_gamma{gamma:.1f}".replace('.', '_')
    save_no_axes(square_matrix, folder, name, cmap='gray_r', vmin=0, vmax=60, gamma=gamma)
    total_files += 1
print_info(f"    Готово. ({elapsed()})")

# 8.2. Квадрат цвет
print_info("  → Квадрат цвет (20×15 = 300 файлов)...")
for folder_name, hex_color in colors_list:
    color_folder = f"output/Квадрат цвет/{folder_name}"
    for gamma in gammas:
        cmap = LinearSegmentedColormap.from_list(folder_name, ['white', hex_color], N=256)
        name = f"carpet_{folder_name}_gamma{gamma:.1f}".replace('.', '_')
        save_no_axes(square_matrix, color_folder, name, cmap=cmap, vmin=0, vmax=60, gamma=gamma)
        total_files += 1
print_info(f"    Готово. ({elapsed()})")

# 8.3. Квадрат градиент
print_info("  → Квадрат градиент (20 файлов)...")
for gname in gradient_names:
    cmap = plt.get_cmap(gname)
    name = f"carpet_gradient_{gname}_square"
    save_no_axes(square_matrix, "output/Квадрат градиент", name, cmap=cmap, vmin=0, vmax=60)
    total_files += 1
print_info(f"    Готово. ({elapsed()})")

# 8.4. По годам чб
print_info("  → По годам чб (15 файлов)...")
folder = "output/По годам чб"
for gamma in gammas:
    name = f"yearly_gray_gamma{gamma:.1f}".replace('.', '_')
    save_with_axes(yearly_matrix, folder, name, cmap='gray_r', vmin=0, vmax=60, gamma=gamma, ylabels=sorted_years)
    total_files += 1
print_info(f"    Готово. ({elapsed()})")

# 8.5. По годам цвет
print_info("  → По годам цвет (20×15 = 300 файлов)...")
for folder_name, hex_color in colors_list:
    color_folder = f"output/По годам цвет/{folder_name}"
    for gamma in gammas:
        cmap = LinearSegmentedColormap.from_list(folder_name, ['white', hex_color], N=256)
        name = f"yearly_{folder_name}_gamma{gamma:.1f}".replace('.', '_')
        save_with_axes(yearly_matrix, color_folder, name, cmap=cmap, vmin=0, vmax=60, gamma=gamma, ylabels=sorted_years)
        total_files += 1
print_info(f"    Готово. ({elapsed()})")

# 8.6. По годам градиент
print_info("  → По годам градиент (20 файлов)...")
for gname in gradient_names:
    cmap = plt.get_cmap(gname)
    name = f"yearly_gradient_{gname}"
    save_with_axes(yearly_matrix, "output/По годам градиент", name, cmap=cmap, vmin=0, vmax=60, ylabels=sorted_years)
    total_files += 1
print_info(f"    Готово. ({elapsed()})")

# 8.7. По годам в квадрате чб
print_info("  → По годам в квадрате чб (15 файлов)...")
folder = "output/По годам в квадрате чб"
for gamma in gammas:
    name = f"yearly_square_gray_gamma{gamma:.1f}".replace('.', '_')
    save_with_axes(yearly_square_matrix, folder, name, cmap='gray_r', vmin=0, vmax=60, gamma=gamma, ylabels=sorted_years)
    total_files += 1
print_info(f"    Готово. ({elapsed()})")

# 8.8. По годам в квадрате цвет
print_info("  → По годам в квадрате цвет (20×15 = 300 файлов)...")
for folder_name, hex_color in colors_list:
    color_folder = f"output/По годам в квадрате цвет/{folder_name}"
    for gamma in gammas:
        cmap = LinearSegmentedColormap.from_list(folder_name, ['white', hex_color], N=256)
        name = f"yearly_square_{folder_name}_gamma{gamma:.1f}".replace('.', '_')
        save_with_axes(yearly_square_matrix, color_folder, name, cmap=cmap, vmin=0, vmax=60, gamma=gamma, ylabels=sorted_years)
        total_files += 1
print_info(f"    Готово. ({elapsed()})")

# 8.9. По годам в квадрате градиент
print_info("  → По годам в квадрате градиент (20 файлов)...")
for gname in gradient_names:
    cmap = plt.get_cmap(gname)
    name = f"yearly_square_gradient_{gname}"
    save_with_axes(yearly_square_matrix, "output/По годам в квадрате градиент", name, cmap=cmap, vmin=0, vmax=60, ylabels=sorted_years)
    total_files += 1
print_info(f"    Готово. ({elapsed()})")

# ---------- Итог ----------
total_time = time.time() - start_time
print_step("✅ ГЕНЕРАЦИЯ ЗАВЕРШЕНА")
print_info(f"Создано файлов: {total_files}")
print_info(f"Общее время: {total_time:.1f} сек ({total_time/60:.1f} мин)")
print_info(f"Среднее время на файл: {total_time/total_files:.2f} сек")
print_info(f"Папка output/ содержит все файлы.")
print_info(f"Разрешение: {DPI} DPI, ячейка {PIXELS_PER_CELL} пикс.")
print(Color.GREEN + Color.BOLD + "\n💡 Метки colorbar: 0, 20, 30, 40, 50, 60 — без 10, шрифт 4 пт, отступ 1." + Color.END)