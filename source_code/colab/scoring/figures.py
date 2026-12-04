"""Figures of a benchmark run, drawn only from stored summaries (comparison.json); nothing is drawn without results.

benchmark_figures: score with its 95% bootstrap interval per method and suite (B3.1, B3.2, B4), score per question type
on each suite, and score against seconds per question (the quality and cost trade-off). baseline_figures: the same
score and trade-off views for the architectures of B6 on each suite.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dacntt.evaluation.benchmark_metrics import ABILITIES

PALETTE = ('#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860', '#DA8BC3', '#8C8C8C', '#CCB974',
           '#64B5CD')
TYPE_LABELS = {'single_evidence': 'Một đoạn', 'numbers': 'Con số', 'negative_rejection': 'Tài liệu không có',
               'policy_refusal': 'Từ chối chính sách', 'false_premise': 'Tiền đề sai', 'multi_evidence': 'Nhiều đoạn',
               'two_hop': 'Hai bước', 'cross_source': 'Hai nguồn', 'english_evidence': 'Nguồn tiếng Anh',
               'tables': 'Bảng'}
MIN_TYPE_QUESTIONS = 5


def _pyplot() -> Any:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _methods(summary: Mapping[str, Any], labels: Mapping[str, str]) -> list[tuple[str, str, dict[str, Any]]]:
    return [(v, labels.get(v, v), e['benchmark']) for v, e in summary['variants'].items() if e.get('benchmark')]


def score_bars(
    summaries: Mapping[str, Mapping[str, Any]],
    labels: Mapping[str, str],
    path: Path,
    title: str,
) -> Path | None:
    """Grouped bars: one group per suite, one bar per method, 95% interval as error bars."""
    plt = _pyplot()
    suites = [(name, _methods(s, labels)) for name, s in summaries.items() if s]
    methods = list(dict.fromkeys(v for _, found in suites for v, _, _ in found))
    if not methods:
        return None
    figure, axis = plt.subplots(figsize=(max(6, 1.6 * len(suites) * len(methods) / 2), 4.2))
    width = 0.8 / len(methods)
    for k, method in enumerate(methods):
        xs, ys, errors = [], [], [[], []]
        for i, (_, found) in enumerate(suites):
            entry = next((b for v, _, b in found if v == method), None)
            if entry is None or entry.get('score') is None:
                continue
            low, high = entry.get('score_ci') or (entry['score'], entry['score'])
            xs.append(i + (k - (len(methods) - 1) / 2) * width)
            ys.append(entry['score'])
            errors[0].append(entry['score'] - low)
            errors[1].append(high - entry['score'])
        axis.bar(xs, ys, width, yerr=errors, capsize=3, color=PALETTE[k % len(PALETTE)], label=labels.get(method, method))
    axis.set_xticks(range(len(suites)), [name for name, _ in suites])
    axis.set_ylim(0, 1)
    axis.set_ylabel('Điểm (0 đến 1)')
    axis.set_title(title)
    axis.legend(fontsize=8, ncol=2)
    axis.grid(axis='y', alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def type_bars(
    summary: Mapping[str, Any],
    labels: Mapping[str, str],
    path: Path,
    title: str,
) -> Path | None:
    """Score per question type for each method; types with fewer than MIN_TYPE_QUESTIONS questions are left out."""
    plt = _pyplot()
    found = _methods(summary, labels)
    types = [t for t in ABILITIES if any((b.get('abilities') or {}).get(t, {}).get('questions', 0) >= MIN_TYPE_QUESTIONS
                                         for _, _, b in found)]
    if not found or not types:
        return None
    figure, axis = plt.subplots(figsize=(max(6, 0.9 * len(types) * len(found) / 2), 4.2))
    width = 0.8 / len(found)
    for k, (_, label, entry) in enumerate(found):
        values = [(entry.get('abilities') or {}).get(t, {}).get('score') for t in types]
        xs = [i + (k - (len(found) - 1) / 2) * width for i, v in enumerate(values) if v is not None]
        axis.bar(xs, [v for v in values if v is not None], width, color=PALETTE[k % len(PALETTE)], label=label)
    axis.set_xticks(range(len(types)), [TYPE_LABELS.get(t, t) for t in types], rotation=20, ha='right')
    axis.set_ylim(0, 1)
    axis.set_ylabel('Điểm trung bình')
    axis.set_title(title)
    axis.legend(fontsize=8)
    axis.grid(axis='y', alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


COSTS = {'seconds': ('mean_seconds', 'Thời gian trung bình mỗi câu (giây)'),
         'tokens': ('mean_output_tokens', 'Token ra trung bình mỗi câu')}


def cost_scatter(
    summary: Mapping[str, Any],
    labels: Mapping[str, str],
    path: Path,
    title: str,
    cost: str = 'seconds',
) -> Path | None:
    """Score against a mean cost per question (seconds or output tokens), one point per method."""
    plt = _pyplot()
    key, axis_label = COSTS[cost]
    points = [(labels.get(v, v), e[key], e['benchmark']['score']) for v, e in summary['variants'].items()
              if e.get('benchmark') and e.get(key) is not None and e['benchmark'].get('score') is not None]
    if not points:
        return None
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    for k, (label, seconds, score) in enumerate(points):
        axis.scatter(seconds, score, s=60, color=PALETTE[k % len(PALETTE)], label=label, zorder=3)
    axis.set_xlabel(axis_label)
    axis.set_ylabel('Điểm (0 đến 1)')
    axis.set_ylim(0, 1)
    axis.set_title(title)
    axis.legend(fontsize=8)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def benchmark_figures(
    steps: Mapping[str, Any],
    folder: str | Path,
    labels: Mapping[str, str],
    titles: Mapping[str, str],
) -> list[Path]:
    """Figures of the benchmark notebook from evaluate.load_steps; `titles` names the suites of main, cm, multi and
    reason."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    measured = [step for step in ('main', 'cm', 'multi', 'reason') if steps.get(step) and step in titles]
    suites = {titles[step]: steps[step] for step in measured}
    written = [score_bars(suites, labels, folder / 'diem_theo_bo.png', 'Điểm theo bộ câu hỏi, khoảng tin cậy 95%')]
    for step in measured:
        if steps.get(step):
            written.append(type_bars(steps[step], labels, folder / f'diem_theo_loai_cau_{step}.png',
                                     f'Điểm theo loại câu, {titles[step]}'))
            written.append(cost_scatter(steps[step], labels, folder / f'diem_va_thoi_gian_{step}.png',
                                        f'Điểm và thời gian mỗi câu, {titles[step]}'))
            written.append(cost_scatter(steps[step], labels, folder / f'diem_va_token_{step}.png',
                                        f'Điểm và token ra mỗi câu, {titles[step]}', cost='tokens'))
    return [p for p in written if p]


def baseline_figures(
    summaries: Mapping[str, Mapping[str, Any]],
    folder: str | Path,
    labels: Mapping[str, str],
) -> list[Path]:
    """Figures of B6: `summaries` maps a suite title to its comparison.json."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = [score_bars(summaries, labels, folder / 'b6_diem_theo_bo.png',
                          'Điểm của các kiến trúc RAG, khoảng tin cậy 95%')]
    for k, (name, summary) in enumerate(summaries.items()):
        written.append(cost_scatter(summary, labels, folder / f'b6_diem_va_thoi_gian_{k + 1}.png',
                                    f'Điểm và thời gian mỗi câu, {name}'))
        written.append(cost_scatter(summary, labels, folder / f'b6_diem_va_token_{k + 1}.png',
                                    f'Điểm và token ra mỗi câu, {name}', cost='tokens'))
    return [p for p in written if p]
