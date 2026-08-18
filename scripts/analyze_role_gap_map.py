#!/usr/bin/env python3
"""
Для каждой команды в каждом бою:
  Δ_опп = P(оппонент) − P(доклад)
  Δ_рец = P(рецензент) − P(доклад)

На карте выделяются случаи, где обе разницы > 3.
"""

import re
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HTML_FILE = Path(__file__).parent / "all_battles_with_ratings.html"
REPORT_FILE = HTML_FILE.parent / "role_gap_report.txt"
CSV_FILE = HTML_FILE.parent / "role_gap_all.csv"
SCATTER_FILE = HTML_FILE.parent / "role_gap_map.png"
HIST_FILE = HTML_FILE.parent / "role_gap_histogram.png"
YEAR_FILE = HTML_FILE.parent / "role_gap_by_year.png"

THRESHOLD = 3.0
ROLE_NAMES = ("Докладчик", "Оппонент", "Рецензент")


@dataclass
class RolePerformance:
  battle: str
  round_title: str
  team: str
  role: str
  p: float


@dataclass
class TeamBattleSummary:
  battle: str
  team: str
  year: int
  p_doc: float
  p_opp: float
  p_rec: float
  doc_round: str
  opp_round: str
  rec_round: str

  @property
  def delta_opp(self) -> float:
    return self.p_opp - self.p_doc

  @property
  def delta_rec(self) -> float:
    return self.p_rec - self.p_doc

  @property
  def both_above_threshold(self) -> bool:
    return self.delta_opp > THRESHOLD and self.delta_rec > THRESHOLD


def tournament_mean(scores: list[float]) -> float | None:
  if len(scores) < 3:
    return None
  max_val = max(scores)
  min_val = min(scores)
  modified: list[float] = []
  max_removed = False
  min_removed = False
  for score in scores:
    if score == max_val and not max_removed:
      max_removed = True
    elif score == min_val and not min_removed:
      min_removed = True
    else:
      modified.append(score)
  modified.append((max_val + min_val) / 2.0)
  return sum(modified) / len(modified)


class HtmlBattleParser(HTMLParser):
  def __init__(self):
    super().__init__()
    self.in_battle = False
    self.in_h2 = False
    self.in_round_title = False
    self.in_round_table = False
    self.in_tr = False
    self.in_cell = False
    self.is_header_row = False
    self.current_battle = ""
    self.current_round = ""
    self.current_row: list[str] = []
    self.table_rows: list[list[str]] = []
    self.header_cells: list[str] = []
    self.rating_col_count = 0
    self._cell_text = ""
    self._text_buf = ""
    self.performances: list[RolePerformance] = []

  def handle_starttag(self, tag, attrs):
    attrs_dict = dict(attrs)
    if tag == "div" and attrs_dict.get("class") == "battle":
      self.in_battle = True
      return
    if tag == "h2" and self.in_battle:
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

  @staticmethod
  def _parse_header(header: str) -> tuple[str, str]:
    text = re.sub(r"\s+", " ", header).strip()
    for role in ROLE_NAMES:
      if text.startswith(role):
        team = text[len(role) :].strip().split("←")[0].strip()
        return role, team
    return text, ""

  def _process_table(self):
    if not self.table_rows or not self.current_battle:
      return

    for col_idx in range(self.rating_col_count):
      role, team = self._parse_header(self.header_cells[col_idx])
      scores: list[float] = []
      for value in (row[col_idx] for row in self.table_rows):
        if value in ("-", ""):
          continue
        try:
          scores.append(float(value))
        except ValueError:
          continue
      p = tournament_mean(scores)
      if p is None:
        continue
      self.performances.append(
        RolePerformance(
          battle=self.current_battle,
          round_title=self.current_round,
          team=team,
          role=role,
          p=p,
        )
      )


def build_team_summaries(performances: list[RolePerformance]) -> list[TeamBattleSummary]:
  partial: dict[tuple[str, str], dict] = {}

  for perf in performances:
    key = (perf.battle, perf.team)
    if key not in partial:
      partial[key] = {"year": int(perf.battle[:4])}
    bucket = partial[key]
    if perf.role == "Докладчик":
      bucket["p_doc"] = perf.p
      bucket["doc_round"] = perf.round_title
    elif perf.role == "Оппонент":
      bucket["p_opp"] = perf.p
      bucket["opp_round"] = perf.round_title
    elif perf.role == "Рецензент":
      bucket["p_rec"] = perf.p
      bucket["rec_round"] = perf.round_title

  summaries: list[TeamBattleSummary] = []
  for (battle, team), data in partial.items():
    if {"p_doc", "p_opp", "p_rec"} <= data.keys():
      summaries.append(
        TeamBattleSummary(
          battle=battle,
          team=team,
          year=data["year"],
          p_doc=data["p_doc"],
          p_opp=data["p_opp"],
          p_rec=data["p_rec"],
          doc_round=data["doc_round"],
          opp_round=data["opp_round"],
          rec_round=data["rec_round"],
        )
      )
  return summaries


def save_csv(summaries: list[TeamBattleSummary]) -> None:
  lines = [
    "battle,team,year,p_doc,p_opp,p_rec,delta_opp,delta_rec,both_gt_3",
  ]
  for s in summaries:
    lines.append(
      f"{s.battle},{s.team},{s.year},{s.p_doc:.4f},{s.p_opp:.4f},{s.p_rec:.4f},"
      f"{s.delta_opp:.4f},{s.delta_rec:.4f},{int(s.both_above_threshold)}"
    )
  CSV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(summaries: list[TeamBattleSummary]) -> str:
  highlighted = [s for s in summaries if s.both_above_threshold]
  highlighted.sort(key=lambda s: (-min(s.delta_opp, s.delta_rec), s.battle))

  lines = [
    "РАЗНИЦЫ P(опп)−P(доклад) И P(рец)−P(доклад) ПО КОМАНДАМ В БОЯХ",
    "=" * 80,
    f"Источник: {HTML_FILE.name}",
    f"P — турнирное среднее столбца (min/max заменяются их средним).",
    f"Выделение на карте: Δ_опп > {THRESHOLD:.0f} и Δ_рец > {THRESHOLD:.0f}",
    "",
    f"Команд с тремя ролями: {len(summaries)}",
    f"Случаев с обеими Δ > {THRESHOLD:.0f}: {len(highlighted)} "
    f"({100 * len(highlighted) / len(summaries):.2f}%)",
    "",
    f"Полная таблица: {CSV_FILE.name}",
    "",
    f"Случаи с обеими Δ > {THRESHOLD:.0f}:",
    "-" * 80,
  ]

  for i, s in enumerate(highlighted, 1):
    lines.extend(
      [
        f"{i}. {s.battle} | {s.team}",
        f"   P(доклад)={s.p_doc:.2f}  P(опп)={s.p_opp:.2f}  P(рец)={s.p_rec:.2f}",
        f"   Δ_опп={s.delta_opp:.2f}  Δ_рец={s.delta_rec:.2f}",
        "",
      ]
    )

  return "\n".join(lines) + "\n"


def plot_map(summaries: list[TeamBattleSummary]) -> None:
  highlighted = [s for s in summaries if s.both_above_threshold]
  others = [s for s in summaries if not s.both_above_threshold]

  fig, ax = plt.subplots(figsize=(10, 9))

  ax.scatter(
    [s.delta_opp for s in others],
    [s.delta_rec for s in others],
    s=16,
    alpha=0.35,
    c="#90CAF9",
    edgecolors="none",
    label="остальные",
  )

  if highlighted:
    ax.scatter(
      [s.delta_opp for s in highlighted],
      [s.delta_rec for s in highlighted],
      s=80,
      c="#E53935",
      edgecolors="black",
      linewidths=0.5,
      zorder=5,
      label=f"обе Δ > {THRESHOLD:.0f}",
    )
    for s in highlighted:
      ax.annotate(
        f"{s.battle}\n{s.team}",
        (s.delta_opp, s.delta_rec),
        fontsize=6,
        ha="left",
        va="bottom",
        xytext=(4, 4),
        textcoords="offset points",
      )

  ax.axvline(THRESHOLD, color="#FF9800", ls="--", lw=1.5)
  ax.axhline(THRESHOLD, color="#FF9800", ls="--", lw=1.5)
  ax.axvspan(THRESHOLD, max(s.delta_opp for s in summaries) + 0.5, alpha=0.07, color="#E53935")
  ax.axhspan(THRESHOLD, max(s.delta_rec for s in summaries) + 0.5, alpha=0.07, color="#E53935")

  ax.set_xlabel("P(оппонент) − P(доклад)", fontsize=12)
  ax.set_ylabel("P(рецензент) − P(доклад)", fontsize=12)
  ax.set_title("Карта разниц P по ролям", fontsize=13, fontweight="bold")
  ax.grid(alpha=0.3)
  ax.legend(loc="upper left")
  plt.tight_layout()
  plt.savefig(SCATTER_FILE, dpi=150, bbox_inches="tight")
  plt.close()


def plot_histogram(summaries: list[TeamBattleSummary]) -> None:
  min_delta = np.array([min(s.delta_opp, s.delta_rec) for s in summaries])
  fig, ax = plt.subplots(figsize=(10, 5))
  ax.hist(min_delta, bins=40, color="#42A5F5", edgecolor="white", alpha=0.85)
  ax.axvline(THRESHOLD, color="#E53935", ls="--", lw=2, label=f"порог = {THRESHOLD:.0f}")
  ax.set_xlabel("min(Δ_опп, Δ_рец)")
  ax.set_ylabel("Число команд")
  ax.set_title("Распределение меньшей из двух разниц")
  ax.legend()
  ax.grid(axis="y", alpha=0.3)
  plt.tight_layout()
  plt.savefig(HIST_FILE, dpi=150, bbox_inches="tight")
  plt.close()


def plot_by_year(summaries: list[TeamBattleSummary]) -> None:
  years = sorted({s.year for s in summaries})
  total_by_year = Counter(s.year for s in summaries)
  hi_by_year = Counter(s.year for s in summaries if s.both_above_threshold)

  x = np.arange(len(years))
  totals = [total_by_year[y] for y in years]
  highlighted = [hi_by_year[y] for y in years]

  fig, ax = plt.subplots(figsize=(14, 6))
  ax.bar(x - 0.2, totals, 0.4, label="всего", color="#90CAF9")
  ax.bar(x + 0.2, highlighted, 0.4, label=f"обе Δ > {THRESHOLD:.0f}", color="#E53935")
  ax.set_xticks(x)
  ax.set_xticklabels(years, rotation=45, ha="right")
  ax.set_ylabel("Число команд")
  ax.set_title("Случаи с обеими Δ > 3 по годам")
  ax.legend()
  ax.grid(axis="y", alpha=0.3)
  plt.tight_layout()
  plt.savefig(YEAR_FILE, dpi=150, bbox_inches="tight")
  plt.close()


def main():
  parser = HtmlBattleParser()
  parser.feed(HTML_FILE.read_text(encoding="utf-8"))
  parser.close()

  summaries = build_team_summaries(parser.performances)
  save_csv(summaries)
  report = write_report(summaries)
  REPORT_FILE.write_text(report, encoding="utf-8")

  plot_map(summaries)
  plot_histogram(summaries)
  plot_by_year(summaries)

  print(report)
  print(f"CSV: {CSV_FILE.name}")
  print(f"Карта: {SCATTER_FILE.name}")


if __name__ == "__main__":
  main()
