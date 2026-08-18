# IYPT score carpet

Visual and statistical analysis of **IYPT fight scores**, 1988–2026.

The “carpet” is a space-filling layout of every recorded integer grade 1–10. Colour is the grade; the vertical axis is year. Next to the poster there are tests that ask whether the grades are *too uniform* for independent judges.

## What is in the data

| File | Source |
|---|---|
| `data/restored_battles.txt` | Reconstructed fight sheets (year–team–stage, then grades) |
| `data/upd_iypt_88-22_for_artem.dat` | Machine-readable fights 1988–2022 |
| `data/1988-2025_iypt_table_history_pfs_small.xlsx` | Official-style table (SPm, stage order) |

These are **historical tournament results**, not unpublished problem texts.

## Physics of the picture (statistics)

IYPT uses a 1–10 integer scale. For a column of judges the tournament statistic P replaces the min and max of the column by their mean, then averages the rest. G-P is each grade minus that P.

`scripts/analyze_g_minus_p.py` builds the empirical G-P distribution, a QQ plot against a normal, and a **1e6-run Monte Carlo** of how often k independent grades would look this flat.

`analyze_uniform_columns.py` / `analyze_uniform_per_battle.py` flag fights where a whole column is suspiciously constant.

`analyze_role_gap_map.py` maps Reporter / Opponent / Reviewer gaps.

`analyze_suspicious_report_gap.py` looks at Reporter–others discrepancies.

## Posters

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd scripts
python carpet_square.py          # square packing of every grade
python carpet_from_excel.py      # from the xlsx table
python analyze_g_minus_p.py      # G-P histogram, QQ, Monte Carlo
```

Put the data files next to the scripts or run from `scripts/` with paths pointing at `../data/` (already set in `analyze_g_minus_p.py`).

## License

MIT. Tournament data remain the IYPT community’s; this repo only redistributes a research copy used to draw the figures.
