#!/usr/bin/env python3
"""Статистика одинаковых столбцов оценок внутри каждого боя."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import matplotlib.pyplot as plt

HTML_FILE = Path(__file__).parent / "all_battles_with_ratings.html"
REPORT_FILE = HTML_FILE.parent / "uniform_per_battle_report.txt"
CHART_FILE = HTML_FILE.parent / "uniform_per_battle_chart.png"
MAX_UNIFORM_COLUMNS = 12


@dataclass
class UniformColumn:
  battle: str
  round_title: str
  role: str
  team: str
  score: str
  judges: int


class BattleRatingParser(HTMLParser):
  ROLE_NAMES = ("Докладчик", "Оппонент", "Рецензент")

  def __init__(self):
    super().__init__()
    self.in_round_table = False
    self.in_tr = False
    self.in_cell = False
    self.in_h2 = False
    self.in_battle_header = False
    self.in_round_title = False
    self.is_header_row = False
    self.current_row: list[str] = []
    self.table_rows: list[list[str]] = []
    self.header_cells: list[str] = []
    self.rating_col_count = 0
    self.current_battle = ""
    self.current_round = ""
    self._cell_text = ""
    self._text_buf = ""

    self.all_battles: list[str] = []
    self.battle_teams: dict[str, int] = {}
    self.battle_total_columns: Counter[str] = Counter()
    self.battle_uniform_count: Counter[str] = Counter()
    self.battle_uniform_details: dict[str, list[UniformColumn]] = defaultdict(list)

  def handle_starttag(self, tag, attrs):
    attrs_dict = dict(attrs)
    if tag == "div" and attrs_dict.get("class") == "battle":
      self.in_battle_header = True
      return

    if tag == "h2" and self.in_battle_header:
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
      if self.current_battle and (
        not self.all_battles or self.all_battles[-1] != self.current_battle
      ):
        self.all_battles.append(self.current_battle)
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

  @classmethod
  def _parse_header(cls, header: str) -> tuple[str, str]:
    text = re.sub(r"\s+", " ", header).strip()
    for role in cls.ROLE_NAMES:
      if text.startswith(role):
        team = text[len(role) :].strip().split("←")[0].strip()
        return role, team
    return text, ""

  def _process_table(self):
    if not self.table_rows or self.rating_col_count == 0 or not self.current_battle:
      return

    battle = self.current_battle
    for col_idx in range(self.rating_col_count):
      col_values = [row[col_idx] for row in self.table_rows]
      self.battle_total_columns[battle] += 1
      if len(set(col_values)) == 1:
        self.battle_uniform_count[battle] += 1
        role, team = self._parse_header(self.header_cells[col_idx])
        self.battle_uniform_details[battle].append(
          UniformColumn(
            battle=battle,
            round_title=self.current_round,
            role=role,
            team=team,
            score=col_values[0],
            judges=len(col_values),
          )
        )


def parse_battle_teams(html_text: str) -> dict[str, int]:
  teams: dict[str, int] = {}
  pattern = re.compile(
    r'<div class="battle">.*?<h2>([^<]+)</h2>\s*<span>[^<]*Команд:\s*(\d+)',
    re.DOTALL,
  )
  for battle, team_count in pattern.findall(html_text):
    teams[battle.strip()] = int(team_count)
  return teams


def parse_battles(html_path: Path) -> BattleRatingParser:
  html_text = html_path.read_text(encoding="utf-8")
  parser = BattleRatingParser()
  parser.feed(html_text)
  parser.close()
  parser.battle_teams = parse_battle_teams(html_text)
  return parser


def build_distribution(parser: BattleRatingParser) -> Counter[int]:
  dist = Counter()
  for battle in parser.all_battles:
    dist[parser.battle_uniform_count.get(battle, 0)] += 1
  return dist


def write_report(parser: BattleRatingParser, distribution: Counter[int]) -> str:
  lines = [
    "СТАТИСТИКА ОДИНАКОВЫХ СТОЛБЦОВ ОЦЕНОК ВНУТРИ БОЯ",
    "=" * 70,
    f"Источник: {HTML_FILE.name}",
    f"Всего боёв: {len(parser.all_battles)}",
    "",
    "Определение: столбец «одинаковый», если все судьи поставили одну оценку.",
    "Бой = несколько раундов; в каждом раунде до 3 столбцов (Докладчик, Оппонент, Рецензент).",
    "Максимум одинаковых столбцов в одном бою: 12 (4 раунда × 3 роли).",
    "",
    "=" * 70,
    "РАСПРЕДЕЛЕНИЕ: СКОЛЬКО РАЗ В БОЮ ВСТРЕЧАЛСЯ ОДИНАКОВЫЙ СТОЛБЕЦ",
    "=" * 70,
    "",
    f"{'Кол-во одинак. столбцов в бою':<30} {'Число боёв':>12} {'Доля боёв':>12}",
    "-" * 56,
  ]

  total_battles = len(parser.all_battles)
  for count in range(0, MAX_UNIFORM_COLUMNS + 1):
    battles_with_count = distribution.get(count, 0)
    share = battles_with_count / total_battles if total_battles else 0.0
    lines.append(f"{count:<30} {battles_with_count:>12} {share * 100:>11.2f}%")

  lines.extend(
    [
      "-" * 56,
      f"{'ИТОГО':<30} {total_battles:>12} {100.0:>11.2f}%",
      "",
      f"Боёв хотя бы с 1 одинаковым столбцом: {total_battles - distribution.get(0, 0)}",
      f"Всего одинаковых столбцов (сумма по боям): {sum(parser.battle_uniform_count.values())}",
      "",
      "=" * 70,
      "ДЕТАЛИ ПО БОЯМ С ХОТЯ БЫ ОДНИМ ОДИНАКОВЫМ СТОЛБЦОМ",
      "=" * 70,
    ]
  )

  battles_with_uniform = [
    battle for battle in parser.all_battles if parser.battle_uniform_count.get(battle, 0) > 0
  ]
  battles_with_uniform.sort(
    key=lambda b: (-parser.battle_uniform_count[b], b)
  )

  for battle in battles_with_uniform:
    uniform_count = parser.battle_uniform_count[battle]
    total_cols = parser.battle_total_columns[battle]
    teams = parser.battle_teams.get(battle, "?")
    lines.append("")
    lines.append(
      f"Бой: {battle} | команд: {teams} | раундов-столбцов: {total_cols} | "
      f"одинаковых столбцов: {uniform_count}"
    )
    lines.append("-" * 70)
    for i, col in enumerate(parser.battle_uniform_details[battle], 1):
      lines.append(
        f"  {i}. {col.round_title}, {col.role}, {col.team} — все судьи: {col.score} "
        f"({col.judges} судей)"
      )

  lines.extend(
    [
      "",
      "=" * 70,
      "БОИ БЕЗ ОДИНАКОВЫХ СТОЛБЦОВ",
      "=" * 70,
      f"Всего: {distribution.get(0, 0)} боёв",
      "",
    ]
  )

  battles_without = [b for b in parser.all_battles if parser.battle_uniform_count.get(b, 0) == 0]
  for i in range(0, len(battles_without), 8):
    chunk = battles_without[i : i + 8]
    lines.append("  " + ", ".join(chunk))

  return "\n".join(lines) + "\n"


def build_chart(distribution: Counter[int], total_battles: int) -> None:
  counts = list(range(0, MAX_UNIFORM_COLUMNS + 1))
  battles = [distribution.get(c, 0) for c in counts]

  fig, ax = plt.subplots(figsize=(12, 6))
  bars = ax.bar(counts, battles, color="#2196F3", edgecolor="#1565C0", linewidth=0.8)
  ax.set_xlabel("Число одинаковых столбцов в одном бою", fontsize=12)
  ax.set_ylabel("Число боёв", fontsize=12)
  ax.set_title(
    "Распределение боёв по количеству одинаковых столбцов оценок",
    fontsize=14,
    fontweight="bold",
  )
  ax.set_xticks(counts)
  ax.set_xlim(-0.5, MAX_UNIFORM_COLUMNS + 0.5)
  ax.grid(axis="y", alpha=0.3)

  for bar, value in zip(bars, battles):
    if value > 0:
      ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + max(battles) * 0.01,
        str(value),
        ha="center",
        va="bottom",
        fontsize=9,
      )

  nonzero = total_battles - distribution.get(0, 0)
  ax.text(
    0.98,
    0.97,
    f"Всего боёв: {total_battles}\nС ≥1 одинак. столбцом: {nonzero}",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=10,
    bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
  )

  plt.tight_layout()
  plt.savefig(CHART_FILE, dpi=150, bbox_inches="tight")
  plt.close()


def main():
  parser = parse_battles(HTML_FILE)
  distribution = build_distribution(parser)
  report = write_report(parser, distribution)
  REPORT_FILE.write_text(report, encoding="utf-8")
  build_chart(distribution, len(parser.all_battles))

  print(report)
  print(f"Отчёт сохранён: {REPORT_FILE.name}")
  print(f"График сохранён: {CHART_FILE.name}")


if __name__ == "__main__":
  main()
