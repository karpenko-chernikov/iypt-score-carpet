#!/usr/bin/env python3
"""Анализ столбцов с оценками в all_battles_with_ratings.html."""

import re
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

HTML_FILE = Path(__file__).parent / "all_battles_with_ratings.html"


@dataclass
class UniformColumn:
  battle: str
  round_title: str
  role: str
  team: str
  score: str
  judges: int


class RatingColumnParser(HTMLParser):
  def __init__(self):
    super().__init__()
    self.in_round_table = False
    self.in_tr = False
    self.in_cell = False
    self.in_h2 = False
    self.in_round_title = False
    self.is_header_row = False
    self.current_row: list[str] = []
    self.table_rows: list[list[str]] = []
    self.header_cells: list[str] = []
    self.rating_col_count = 0
    self.current_battle = ""
    self.current_round = ""
    self.total_columns = 0
    self.uniform_columns = 0
    self.uniform_details: list[UniformColumn] = []
    self.columns_per_table: Counter[int] = Counter()
    self._cell_text = ""
    self._text_buf = ""

  def handle_starttag(self, tag, attrs):
    attrs_dict = dict(attrs)
    if tag == "h2":
      self.in_h2 = True
      self._text_buf = ""
      return

    if tag == "div" and attrs_dict.get("class") == "round-title":
      self.in_round_title = True
      self._text_buf = ""
      return

    if tag == "table" and attrs_dict.get("class") == "round-table":
      self.in_round_table = True
      self.table_rows = []
      self.header_cells = []
      self.rating_col_count = 0
      return

    if not self.in_round_table:
      return

    if tag == "tr":
      self.in_tr = True
      self.current_row = []
      self.is_header_row = self.rating_col_count == 0 and not self.table_rows
    elif tag in ("th", "td") and self.in_tr:
      self.in_cell = True
      self._cell_text = ""

  def handle_endtag(self, tag):
    if tag == "h2" and self.in_h2:
      self.in_h2 = False
      self.current_battle = self._text_buf.strip()
      self._text_buf = ""
      return

    if tag == "div" and self.in_round_title:
      self.in_round_title = False
      self.current_round = self._text_buf.strip()
      self._text_buf = ""
      return

    if tag == "table" and self.in_round_table:
      self._process_table()
      self.in_round_table = False
      return

    if not self.in_round_table:
      return

    if tag in ("th", "td") and self.in_cell:
      self.in_cell = False
      self.current_row.append(self._cell_text.strip())
      self._cell_text = ""
    elif tag == "tr" and self.in_tr:
      self.in_tr = False
      if self.is_header_row:
        self.header_cells = self.current_row[1:]
        self.rating_col_count = len(self.header_cells)
      elif self.rating_col_count > 0:
        ratings = self.current_row[1 : 1 + self.rating_col_count]
        if len(ratings) == self.rating_col_count:
          self.table_rows.append(ratings)
      self.current_row = []

  def handle_data(self, data):
    if self.in_h2 or self.in_round_title:
      self._text_buf += data
    if self.in_cell:
      self._cell_text += data

  ROLE_NAMES = ("Докладчик", "Оппонент", "Рецензент")

  @classmethod
  def _parse_header(cls, header: str) -> tuple[str, str]:
    text = re.sub(r"\s+", " ", header).strip()
    for role in cls.ROLE_NAMES:
      if text.startswith(role):
        team = text[len(role) :].strip()
        team = team.split("←")[0].strip()
        return role, team
    return text, ""

  def _process_table(self):
    if not self.table_rows or self.rating_col_count == 0:
      return

    self.columns_per_table[self.rating_col_count] += self.rating_col_count

    for col_idx in range(self.rating_col_count):
      col_values = [row[col_idx] for row in self.table_rows]
      self.total_columns += 1
      if len(set(col_values)) == 1:
        self.uniform_columns += 1
        role, team = self._parse_header(self.header_cells[col_idx])
        self.uniform_details.append(
          UniformColumn(
            battle=self.current_battle,
            round_title=self.current_round,
            role=role,
            team=team,
            score=col_values[0],
            judges=len(col_values),
          )
        )


def count_battles_by_team_size(html_text: str) -> Counter[int]:
  return Counter(int(m) for m in re.findall(r"Команд:\s*(\d+)", html_text))


def analyze_columns(html_path: Path):
  html_text = html_path.read_text(encoding="utf-8")
  parser = RatingColumnParser()
  parser.feed(html_text)
  parser.close()

  total = parser.total_columns
  uniform = parser.uniform_columns
  fraction = uniform / total if total else 0.0
  battles_by_teams = count_battles_by_team_size(html_text)

  return (
    total,
    uniform,
    fraction,
    parser.columns_per_table,
    battles_by_teams,
    parser.uniform_details,
  )


def main():
  total, uniform, fraction, cols_per_table, battles_by_teams, details = analyze_columns(HTML_FILE)
  output_file = HTML_FILE.parent / "uniform_columns_report.txt"

  lines = [
    f"Файл: {HTML_FILE.name}",
    "",
    "Структура файла:",
  ]
  for team_count, battle_count in sorted(battles_by_teams.items()):
    lines.append(f"  боёв с {team_count} командами: {battle_count}")
  lines.append(f"  столбцов с оценками в таблицах: {dict(sorted(cols_per_table.items()))}")
  lines.append("")
  lines.append(f"1) Всего столбцов с оценками: {total}")
  lines.append(f"2) Столбцов, где все оценки одинаковые: {uniform}")
  lines.append(f"3) Доля одинаковых столбцов: {fraction:.4f} ({fraction * 100:.2f}%)")
  lines.append("")
  lines.append("Столбцы с одинаковыми оценками:")
  lines.append(f"{'#':>4}  {'Бой':<14} {'Раунд':<8} {'Роль':<12} {'Команда':<28} {'Оценка':>6}  {'Судей':>5}")
  lines.append("-" * 90)
  for i, col in enumerate(details, 1):
    lines.append(
      f"{i:>4}  {col.battle:<14} {col.round_title:<8} {col.role:<12} "
      f"{col.team:<28} {col.score:>6}  {col.judges:>5}"
    )

  report = "\n".join(lines)
  output_file.write_text(report, encoding="utf-8")

  print(report)
  print()
  print(f"Полный отчёт сохранён: {output_file.name}")


if __name__ == "__main__":
  main()
