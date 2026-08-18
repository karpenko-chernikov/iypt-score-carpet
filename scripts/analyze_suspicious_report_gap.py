#!/usr/bin/env python3
"""
Анализ аномалий: P(доклад) на 3+ балла ниже P(опп) и P(рец) одновременно.

Условие подозрительности:
  (P_оппонент - P_доклад) > 3  И  (P_рецензент - P_доклад) > 3
"""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HTML_FILE = Path(__file__).parent / "all_battles_with_ratings.html"
REPORT_FILE = HTML_FILE.parent / "suspicious_report_gap_report.txt"
SCATTER_FILE = HTML_FILE.parent / "suspicious_report_gap_scatter.png"
DENSITY_FILE = HTML_FILE.parent / "suspicious_report_gap_density.png"
HIST_FILE = HTML_FILE.parent / "suspicious_report_gap_histogram.png"
YEAR_FILE = HTML_FILE.parent / "suspicious_report_gap_by_year.png"
TABLE_FILE = HTML_FILE.parent / "suspicious_report_gap_table.png"

THRESHOLD = 3.0
ROLE_NAMES = ("Докладчик", "Оппонент", "Рецензент")


@dataclass
class RolePerformance:
  battle: str
  round_title: str
  team: str
  role: str
  scores: list[float]
  p: float
  uniform: bool


@dataclass
class TeamBattleSummary:
  battle: str
  team: str
  year: int
  p_doc: float | None = None
  p_opp: float | None = None
  p_rec: float | None = None
  doc_round: str = ""
  opp_round: str = ""
  rec_round: str = ""
  doc_scores: list[float] = field(default_factory=list)
  doc_uniform: bool = False

  @property
  def delta_opp(self) -> float | None:
    if self.p_doc is None or self.p_opp is None:
      return None
    return self.p_opp - self.p_doc

  @property
  def delta_rec(self) -> float | None:
    if self.p_doc is None or self.p_rec is None:
      return None
    return self.p_rec - self.p_doc

  @property
  def is_suspicious(self) -> bool:
    return (
      self.delta_opp is not None
      and self.delta_rec is not None
      and self.delta_opp > THRESHOLD
      and self.delta_rec > THRESHOLD
    )

  @property
  def min_delta(self) -> float | None:
    if self.delta_opp is None or self.delta_rec is None:
      return None
    return min(self.delta_opp, self.delta_rec)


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
      raw = [row[col_idx] for row in self.table_rows]
      scores: list[float] = []
      for value in raw:
        if value in ("-", ""):
          continue
        try:
          scores.append(float(value))
        except ValueError:
          continue
      if len(scores) < 3:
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
          scores=scores,
          p=p,
          uniform=len(set(scores)) == 1,
        )
      )


def build_team_summaries(performances: list[RolePerformance]) -> list[TeamBattleSummary]:
  grouped: dict[tuple[str, str], TeamBattleSummary] = {}

  for perf in performances:
    key = (perf.battle, perf.team)
    if key not in grouped:
      year = int(perf.battle[:4])
      grouped[key] = TeamBattleSummary(battle=perf.battle, team=perf.team, year=year)

    summary = grouped[key]
    if perf.role == "Докладчик":
      summary.p_doc = perf.p
      summary.doc_round = perf.round_title
      summary.doc_scores = perf.scores
      summary.doc_uniform = perf.uniform
    elif perf.role == "Оппонент":
      summary.p_opp = perf.p
      summary.opp_round = perf.round_title
    elif perf.role == "Рецензент":
      summary.p_rec = perf.p
      summary.rec_round = perf.round_title

  return [
    s
    for s in grouped.values()
    if s.p_doc is not None and s.p_opp is not None and s.p_rec is not None
  ]


def write_report(summaries: list[TeamBattleSummary]) -> str:
  total = len(summaries)
  suspicious = [s for s in summaries if s.is_suspicious]
  suspicious.sort(key=lambda s: (-s.min_delta, s.battle))

  lines = [
    "АНАЛИЗ: P(доклад) сильно ниже P(опп) и P(рец)",
    "=" * 80,
    f"Источник: {HTML_FILE.name}",
    f"Условие: (P_опп - P_доклад) > {THRESHOLD:.0f}  И  (P_рец - P_доклад) > {THRESHOLD:.0f}",
    "",
    f"Команд с полным набором ролей (доклад+опп+рец): {total}",
    f"Подозрительных случаев: {len(suspicious)} ({100*len(suspicious)/total:.2f}%)",
    "",
    "Список подозрительных случаев:",
    "-" * 80,
  ]

  for i, s in enumerate(suspicious, 1):
    doc_scores_str = ", ".join(str(int(x) if x == int(x) else x) for x in s.doc_scores)
    uniform_note = " [ВСЕ ОДИНАКОВЫЕ!]" if s.doc_uniform else ""
    lines.extend(
      [
        f"{i}. {s.battle} | {s.team}",
        f"   P(доклад)={s.p_doc:.2f} ({s.doc_round}) оценки: {doc_scores_str}{uniform_note}",
        f"   P(опп)={s.p_opp:.2f} ({s.opp_round})  -> Δ={s.delta_opp:.2f}",
        f"   P(рец)={s.p_rec:.2f} ({s.rec_round})  -> Δ={s.delta_rec:.2f}",
        "",
      ]
    )

  uniform_suspicious = [s for s in suspicious if s.doc_uniform]
  lines.extend(
    [
      "-" * 80,
      f"Из них с одинаковыми оценками за доклад: {len(uniform_suspicious)}",
      "",
      "Топ-10 по min(Δ_опп, Δ_рец):",
    ]
  )
  for s in suspicious[:10]:
    lines.append(
      f"  {s.battle} {s.team}: P_doc={s.p_doc:.2f}, "
      f"Δ_opp={s.delta_opp:.2f}, Δ_рец={s.delta_rec:.2f}"
    )

  return "\n".join(lines) + "\n"


def plot_scatter(summaries: list[TeamBattleSummary]) -> None:
  x = np.array([s.delta_opp for s in summaries])
  y = np.array([s.delta_rec for s in summaries])
  suspicious = [s for s in summaries if s.is_suspicious]

  fig, ax = plt.subplots(figsize=(10, 9))
  ax.scatter(x, y, s=18, alpha=0.35, c="#90CAF9", edgecolors="none", label="обычные")

  if suspicious:
    sx = [s.delta_opp for s in suspicious]
    sy = [s.delta_rec for s in suspicious]
    ax.scatter(
      sx,
      sy,
      s=90,
      c="#E53935",
      edgecolors="black",
      linewidths=0.6,
      zorder=5,
      label=f"подозрительные (>{THRESHOLD:.0f})",
    )
    for s in suspicious:
      ax.annotate(
        f"{s.battle}\n{s.team}",
        (s.delta_opp, s.delta_rec),
        fontsize=6,
        ha="left",
        va="bottom",
        xytext=(4, 4),
        textcoords="offset points",
      )

  ax.axvline(THRESHOLD, color="#FF9800", ls="--", lw=1.5, label=f"x = {THRESHOLD:.0f}")
  ax.axhline(THRESHOLD, color="#FF9800", ls="--", lw=1.5, label=f"y = {THRESHOLD:.0f}")
  ax.axvspan(THRESHOLD, x.max() + 0.5, alpha=0.08, color="red")
  ax.axhspan(THRESHOLD, y.max() + 0.5, alpha=0.08, color="red")

  ax.set_xlabel("P(оппонент) − P(доклад)", fontsize=12)
  ax.set_ylabel("P(рецензент) − P(доклад)", fontsize=12)
  ax.set_title(
    "Сравнение P по ролям: подозрительная зона — правый верхний угол",
    fontsize=13,
    fontweight="bold",
  )
  ax.grid(alpha=0.3)
  ax.legend(loc="upper left")
  plt.tight_layout()
  plt.savefig(SCATTER_FILE, dpi=150, bbox_inches="tight")
  plt.close()


def plot_density(summaries: list[TeamBattleSummary]) -> None:
  x = np.array([s.delta_opp for s in summaries])
  y = np.array([s.delta_rec for s in summaries])

  fig, ax = plt.subplots(figsize=(10, 8))
  hb = ax.hexbin(x, y, gridsize=35, cmap="YlOrRd", mincnt=1, bins="log")
  ax.axvline(THRESHOLD, color="white", ls="--", lw=2)
  ax.axhline(THRESHOLD, color="white", ls="--", lw=2)

  for s in summaries:
    if s.is_suspicious:
      ax.plot(s.delta_opp, s.delta_rec, "o", ms=8, mfc="none", mec="#00E5FF", mew=2)

  cb = fig.colorbar(hb, ax=ax)
  cb.set_label("log(число команд)")
  ax.set_xlabel("P(оппонент) − P(доклад)")
  ax.set_ylabel("P(рецензент) − P(доклад)")
  ax.set_title("Плотность случаев (hexbin), подозрительные — голубые кружки")
  plt.tight_layout()
  plt.savefig(DENSITY_FILE, dpi=150, bbox_inches="tight")
  plt.close()


def plot_histogram(summaries: list[TeamBattleSummary]) -> None:
  min_delta = np.array([min(s.delta_opp, s.delta_rec) for s in summaries])
  fig, ax = plt.subplots(figsize=(10, 5))
  ax.hist(min_delta, bins=40, color="#42A5F5", edgecolor="white", alpha=0.85)
  ax.axvline(THRESHOLD, color="#E53935", ls="--", lw=2, label=f"порог = {THRESHOLD:.0f}")
  ax.set_xlabel("min(P_опп − P_доклад, P_рец − P_доклад)")
  ax.set_ylabel("Число команд в боях")
  ax.set_title("Распределение «наихудшего» отставания доклада")
  ax.legend()
  ax.grid(axis="y", alpha=0.3)
  plt.tight_layout()
  plt.savefig(HIST_FILE, dpi=150, bbox_inches="tight")
  plt.close()


def plot_by_year(summaries: list[TeamBattleSummary]) -> None:
  years = sorted({s.year for s in summaries})
  total_by_year = Counter(s.year for s in summaries)
  susp_by_year = Counter(s.year for s in summaries if s.is_suspicious)

  totals = [total_by_year[y] for y in years]
  susps = [susp_by_year[y] for y in years]
  rates = [100 * susp_by_year[y] / total_by_year[y] if total_by_year[y] else 0 for y in years]

  fig, ax1 = plt.subplots(figsize=(14, 6))
  x = np.arange(len(years))
  ax1.bar(x - 0.2, totals, 0.4, label="всего команд", color="#90CAF9")
  ax1.bar(x + 0.2, susps, 0.4, label="подозрительных", color="#E53935")
  ax1.set_xticks(x)
  ax1.set_xticklabels(years, rotation=45, ha="right")
  ax1.set_ylabel("Число случаев")
  ax1.legend(loc="upper left")

  ax2 = ax1.twinx()
  ax2.plot(x, rates, "ko-", lw=1.5, ms=4, label="доля подозрительных, %")
  ax2.set_ylabel("Доля, %")
  ax2.legend(loc="upper right")

  ax1.set_title("Подозрительные случаи по годам")
  plt.tight_layout()
  plt.savefig(YEAR_FILE, dpi=150, bbox_inches="tight")
  plt.close()


def plot_table(suspicious: list[TeamBattleSummary]) -> None:
  if not suspicious:
    return

  fig, ax = plt.subplots(figsize=(16, max(4, 0.35 * len(suspicious) + 1)))
  ax.axis("off")
  columns = ["Бой", "Команда", "P_докл", "P_опп", "P_рец", "Δ_опп", "Δ_рец", "Доклад"]
  rows = []
  for s in suspicious:
    doc = ", ".join(str(int(x) if x == int(x) else x) for x in s.doc_scores)
    if s.doc_uniform:
      doc += " *"
    rows.append(
      [
        s.battle,
        s.team,
        f"{s.p_doc:.2f}",
        f"{s.p_opp:.2f}",
        f"{s.p_rec:.2f}",
        f"{s.delta_opp:.2f}",
        f"{s.delta_rec:.2f}",
        doc,
      ]
    )

  table = ax.table(cellText=rows, colLabels=columns, loc="center", cellLoc="center")
  table.auto_set_font_size(False)
  table.set_fontsize(8)
  table.scale(1, 1.3)
  for (row, col), cell in table.get_celld().items():
    if row == 0:
      cell.set_facecolor("#37474F")
      cell.set_text_props(color="white", weight="bold")
    elif row > 0:
      cell.set_facecolor("#FFEBEE" if rows[row - 1][-1].endswith("*") else "#FFFFFF")

  ax.set_title("Подозрительные случаи (* = одинаковые оценки за доклад)", pad=20, fontweight="bold")
  plt.tight_layout()
  plt.savefig(TABLE_FILE, dpi=150, bbox_inches="tight")
  plt.close()


def main():
  parser = HtmlBattleParser()
  parser.feed(HTML_FILE.read_text(encoding="utf-8"))
  parser.close()

  summaries = build_team_summaries(parser.performances)
  suspicious = [s for s in summaries if s.is_suspicious]

  report = write_report(summaries)
  REPORT_FILE.write_text(report, encoding="utf-8")

  plot_scatter(summaries)
  plot_density(summaries)
  plot_histogram(summaries)
  plot_by_year(summaries)
  plot_table(suspicious)

  print(report)
  print(f"Отчёт: {REPORT_FILE.name}")
  print(f"Графики: {SCATTER_FILE.name}, {DENSITY_FILE.name}, {HIST_FILE.name}, {YEAR_FILE.name}")


if __name__ == "__main__":
  main()
