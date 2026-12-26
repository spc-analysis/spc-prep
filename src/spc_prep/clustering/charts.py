"""Контрольные карты по результатам кластеризации панели.

Модуль отвечает на второй прикладной вопрос, который остаётся после выбора
числа кластеров: **какие карты строить и по каким предприятиям**.

Кластеризация даёт группы схожих предприятий, но из неё не следует, что по
группе нужно строить одну карту. Групповая карта средних (X-bar) предполагает,
что колебания внутри подгруппы — это случайный разброс одного процесса. Для
панели предприятий подгруппа «все предприятия кластера за год» состоит из
разных процессов, поэтому карта размахов (R) проверяет не стабильность
процесса, а однородность группы: если предприятия кластера различаются по
уровню, R-карта выходит из-под контроля почти на каждом году, и границы
X-bar, посчитанные по :math:`\\bar R`, оказываются раздутыми.

Отсюда две величины, которые считает модуль:

- **индивидуальная карта X–MR** — по одному предприятию, пределы из
  скользящих размахов; это карта процесса одного предприятия;
- **групповая карта X-bar–R** — по кластеру, подгруппа = предприятия
  кластера в одном году; это карта среднего уровня группы.

Сравнение опирается не на «красоту» картинки, а на два числа: выходит ли
R-карта за границы (если да, групповые пределы не описывают стабильный
процесс) и насколько уже групповые пределы индивидуальных (если почти не уже,
группировка для карт бесполезна).

Карты строятся через :mod:`parametric_charts` — тот же код, что в остальных
отчётах проекта, поэтому коэффициенты и проверка правил не дублируются.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import Dataset
from .doc import figure_paths

#: Подписи показателей в подписях осей.
METRIC_LABELS: dict[str, str] = {"roe": "ROE", "kfu": "КФУ"}


def metric_label(metric: str) -> str:
    """Подпись показателя для осей и текста."""
    return METRIC_LABELS.get(metric, metric.upper())


def _coefficient_sizes() -> tuple[int, int] | None:
    """Диапазон ``n``, для которого есть табличные коэффициенты."""
    try:
        from spc_core.coefficients import available_sizes

        sizes = available_sizes()
    except Exception:  # pragma: no cover - защита от смены API пакета
        return None
    return int(sizes[0]), int(sizes[-1])


def _individual_limits(values: np.ndarray) -> dict | None:
    """Пределы карты X–MR для одного ряда.

    Возвращает ``None``, если наблюдений меньше двух: карта скользящих
    размахов на одном значении не определена.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return None
    try:
        from parametric_charts.charts import IndividualsChart
    except Exception:  # pragma: no cover - зависимость не установлена
        return None
    chart = IndividualsChart(pd.DataFrame({"x": values}))
    limits = chart.calculate_limits()
    return {
        "limits": limits,
        "x_signals": [int(item["subgroup"]) for item in chart.get_violations()],
        "mr_signals": [int(item["subgroup"]) for item in chart.get_mr_violations()],
        "moving_ranges": chart.moving_ranges_frame["statistic"].to_numpy(dtype=float),
        "values": values,
    }


def entity_charts(dataset: Dataset, labels: np.ndarray,
                  metric: str | None = None) -> list[dict]:
    """Карта X–MR по каждому предприятию: пределы и найденные сигналы.

    ``subgroup`` в сигналах — позиция наблюдения, поэтому годы возвращаются
    отдельным полем: позиция и год совпадают только при полном ряде без
    пропусков.
    """
    metric = metric or dataset.metrics[0]
    block = dataset.blocks[metric]
    years = [int(year) for year in block.columns]
    labels = np.asarray(labels)
    rows: list[dict] = []
    for index, entity in enumerate(dataset.entities):
        series = block.loc[entity]
        valid_years = [year for year, value in zip(years, series.tolist())
                       if np.isfinite(value)]
        computed = _individual_limits(series.to_numpy(dtype=float))
        size = int(np.isfinite(series.to_numpy(dtype=float)).sum())
        if computed is None:
            rows.append({
                "entity": str(entity),
                "cluster": int(labels[index]),
                "n": size,
                "status": "недостаточно наблюдений",
                "x_signals": [],
                "mr_signals": [],
                "width": None,
            })
            continue
        limits = computed["limits"]
        x_years = [valid_years[position - 1] for position in computed["x_signals"]
                   if 0 < position <= len(valid_years)]
        mr_years = [valid_years[position - 1] for position in computed["mr_signals"]
                    if 0 < position <= len(valid_years)]
        rows.append({
            "entity": str(entity),
            "cluster": int(labels[index]),
            "n": size,
            "mean": round(float(np.mean(computed["values"])), 6),
            "cl": round(float(limits["CL"]), 6),
            "ucl": round(float(limits["UCL"]), 6),
            "lcl": round(float(limits["LCL"]), 6),
            "sigma": round(float(limits["sigma_hat"]), 6),
            "width": round(float(limits["UCL"] - limits["LCL"]), 6),
            "x_signals": x_years,
            "mr_signals": mr_years,
            "status": ("сигналы" if x_years or mr_years else "стабилен"),
        })
    return rows


def cluster_charts(dataset: Dataset, labels: np.ndarray,
                   metric: str | None = None) -> list[dict]:
    """Групповая карта X-bar–R по кластеру: подгруппа = год.

    Подгруппа — предприятия кластера в одном году, поэтому ``n`` равно
    размеру кластера. Если ``n`` выходит за таблицу коэффициентов, карта не
    считается: подставлять приближение молча нельзя, это изменило бы границы.
    """
    metric = metric or dataset.metrics[0]
    block = dataset.blocks[metric]
    years = [int(year) for year in block.columns]
    labels = np.asarray(labels)
    sizes = _coefficient_sizes()
    out: list[dict] = []
    for cluster in sorted(int(value) for value in set(labels.tolist()) - {-1}):
        entities = [str(entity) for entity, label in zip(dataset.entities, labels)
                    if int(label) == cluster]
        n = len(entities)
        if n < 2:
            out.append({"cluster": cluster, "size": n, "status": "кластер из одного объекта"})
            continue
        if sizes is not None and not sizes[0] <= n <= sizes[1]:
            out.append({"cluster": cluster, "size": n,
                        "status": f"n = {n} вне таблицы коэффициентов"})
            continue
        frame = pd.DataFrame(block.loc[entities].to_numpy(dtype=float).T,
                             index=years, columns=entities)
        try:
            from parametric_charts.charts import RChart, XBarChart
        except Exception:  # pragma: no cover
            return out
        xbar = XBarChart(frame, sample_size=n)
        x_limits = xbar.calculate_limits()
        r_chart = RChart(frame, sample_size=n)
        r_limits = r_chart.calculate_limits()

        def years_of(violations: list[dict]) -> list[int]:
            return [years[item["subgroup"] - 1] for item in violations
                    if 0 < item["subgroup"] <= len(years)]

        ranges = (frame.max(axis=1) - frame.min(axis=1)).to_numpy(dtype=float)
        from spc_core.coefficients import coefficient

        d2 = float(coefficient(n, "d2"))
        out.append({
            "cluster": cluster,
            "size": n,
            "entities": entities,
            "status": "рассчитана",
            "x_cl": round(float(x_limits["CL"]), 6),
            "x_ucl": round(float(x_limits["UCL"]), 6),
            "x_lcl": round(float(x_limits["LCL"]), 6),
            "x_width": round(float(x_limits["UCL"] - x_limits["LCL"]), 6),
            "x_signals": years_of(xbar.get_violations()),
            "r_cl": round(float(r_limits["CL"]), 6),
            "r_ucl": round(float(r_limits["UCL"]), 6),
            "r_lcl": round(float(r_limits["LCL"]), 6),
            "r_signals": years_of(r_chart.get_violations()),
            "r_mean": round(float(ranges.mean()), 6),
            "sigma_within": round(float(ranges.mean() / d2), 6),
            "mean_series": [round(float(value), 6) for value in frame.mean(axis=1)],
            "range_series": [round(float(value), 6) for value in ranges],
        })
    return out


def chart_advice(dataset: Dataset, labels: np.ndarray,
                 metric: str | None = None) -> dict:
    """Сопоставление индивидуальных и групповых карт: что строить.

    Решение принимается по двум проверкам, а не по числу кластеров:

    1. **R-карта кластера.** Если размах внутри группы выходит за границы,
       группа неоднородна по уровню, и пределы X-bar, посчитанные по
       :math:`\\bar R`, не описывают стабильный процесс. Групповая карта в
       таком виде непригодна.
    2. **Ширина пределов.** Если групповые пределы почти не уже
       индивидуальных, группировка не даёт выигрыша в чувствительности: те же
       сигналы видны и на картах отдельных предприятий.

    Возвращается словарь с числами и итоговым решением ``entity`` (строить
    индивидуальные карты) или ``cluster`` (групповые допустимы).
    """
    metric = metric or dataset.metrics[0]
    entities = entity_charts(dataset, labels, metric)
    clusters = cluster_charts(dataset, labels, metric)
    usable = [row for row in entities if row.get("width") is not None]
    widths = [row["width"] for row in usable]
    computed = [row for row in clusters if row.get("status") == "рассчитана"]

    ratio_by_cluster = {}
    unstable = []
    for row in computed:
        reference = float(np.median(widths)) if widths else None
        ratio = (row["x_width"] / reference) if reference else None
        ratio_by_cluster[str(row["cluster"])] = (round(ratio, 4)
                                                 if ratio is not None else None)
        if row["r_signals"]:
            unstable.append(row["cluster"])

    reason = "entity"
    if not unstable and computed and all(
            (ratio_by_cluster.get(str(row["cluster"])) or 1.0) <= 0.9
            for row in computed):
        reason = "cluster"

    return {
        "metric": metric,
        "decision": reason,
        "unstable_clusters": unstable,
        "width_ratio": ratio_by_cluster,
        "median_entity_width": (round(float(np.median(widths)), 6) if widths else None),
        "n_entities": len(usable),
        "n_with_signals": sum(1 for row in usable if row["status"] == "сигналы"),
        "n_with_x_signals": sum(1 for row in usable if row["x_signals"]),
        "n_with_mr_signals": sum(1 for row in usable if row["mr_signals"]),
        "n_clean": sum(1 for row in usable if row["status"] == "стабилен"),
        "signal_share": (round(sum(1 for row in usable if row["status"] == "сигналы")
                               / len(usable), 4) if usable else None),
    }


def pick_examples(entities: list[dict], per_cluster: int = 2) -> list[str]:
    """Выбрать предприятия для рисунка: самый «шумный» и самый чистый в группе.

    Такой выбор не подбирает удачную картинку: на рисунке оказываются оба
    полюса — предприятие, где карта даёт сигналы, и предприятие, где она
    стабильна.
    """
    picks: list[str] = []
    clusters = sorted({row["cluster"] for row in entities
                       if row.get("width") is not None})
    for cluster in clusters:
        rows = [row for row in entities
                if row["cluster"] == cluster and row.get("width") is not None]

        def signals(row: dict) -> int:
            return len(row["x_signals"]) + len(row["mr_signals"])

        ordered = sorted(rows, key=lambda row: (-signals(row), -row["width"]))
        chosen: list[str] = []
        if ordered:
            chosen.append(ordered[0]["entity"])
        clean = [row for row in ordered if signals(row) == 0]
        if clean:
            chosen.append(clean[0]["entity"])
        for row in ordered:
            if len(chosen) >= per_cluster:
                break
            if row["entity"] not in chosen:
                chosen.append(row["entity"])
        picks.extend(chosen[:per_cluster])
    return picks


# --------------------------------------------------------------------------- #
#  Графики
# --------------------------------------------------------------------------- #

def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from spc_core.style import apply_minimal_latex_style

    apply_minimal_latex_style(usetex=False)
    return plt


def _save(fig, stem: Path) -> tuple[Path, Path]:
    pdf, png = figure_paths(stem)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    for target in (pdf, png):
        fig.savefig(target, dpi=300, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return pdf, png


def _finish_axes(ax, series: list, bounds: list, years: list[int]) -> None:
    """Общие настройки панели карты: границы по данным **и** пределам.

    ``axhline`` не участвует в autoscale, поэтому без явной установки
    предела линия UCL может оказаться за краем панели — читатель увидит
    точки «вне границ», которых не видно. Заодно прореживаются подписи лет:
    10 подряд идущих годов на узкой панели сливаются.
    """
    values = [np.asarray(item, dtype=float) for item in series]
    values += [np.full(1, float(bound)) for bound in bounds
               if bound is not None and np.isfinite(bound)]
    flat = np.concatenate(values) if values else np.array([0.0])
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return
    low, high = float(flat.min()), float(flat.max())
    pad = (high - low) * 0.08 or 0.5
    ax.set_ylim(low - pad, high + pad)
    ax.set_xlim(min(years), max(years))
    ticks = years[::max(1, len(years) // 4)]
    if years and (not ticks or ticks[-1] != years[-1]):
        ticks = list(ticks) + [years[-1]]
    ax.set_xticks(ticks)
    ax.tick_params(labelsize=6)


def render_entity_charts(dataset: Dataset, labels: np.ndarray, picks: list[str],
                         stem: Path, title: str,
                         metric: str | None = None) -> tuple[Path, Path]:
    """Рисунок X–MR для выбранных предприятий: строка на предприятие.

    Слева карта индивидуальных значений, справа — скользящих размахов.
    Сигналы отмечены, пределы подписаны в легенде только числами: при
    четырёх предприятиях полные подписи перекрывают точки.
    """
    plt = _style()
    from spc_core.style import ACCENT, ALERT, INK

    metric = metric or dataset.metrics[0]
    block = dataset.blocks[metric]
    years = [int(year) for year in block.columns]
    rows = max(1, len(picks))
    fig, axes = plt.subplots(rows, 2, figsize=(9.4, 1.95 * rows), squeeze=False,
                             gridspec_kw={"width_ratios": [1.9, 1.0]})
    labels = np.asarray(labels)
    for index, entity in enumerate(picks):
        ax_x, ax_mr = axes[index][0], axes[index][1]
        series = block.loc[entity]
        computed = _individual_limits(series.to_numpy(dtype=float))
        if computed is None:
            ax_x.text(0.5, 0.5, "нет данных", ha="center", va="center")
            ax_x.set_axis_off()
            ax_mr.set_axis_off()
            continue
        limits = computed["limits"]
        values = series.to_numpy(dtype=float)
        finite = np.isfinite(values)
        ax_x.plot(np.asarray(years)[finite], values[finite], "-o", ms=3.0, lw=1.0,
                  color=ACCENT, zorder=3)
        for bound, style in ((limits["CL"], "-"), (limits["UCL"], "--"),
                             (limits["LCL"], "--")):
            ax_x.axhline(bound, color=INK if style == "-" else ALERT,
                         lw=0.8 if style == "-" else 0.7, ls=style, zorder=1)
        signal_positions = [position for position in computed["x_signals"]]
        if signal_positions:
            xs = [years[position - 1] for position in signal_positions
                  if 0 < position <= len(years)]
            ys = [values[position - 1] for position in signal_positions
                  if 0 < position <= len(values)]
            ax_x.scatter(xs, ys, s=34, color=ALERT, zorder=5, marker="o",
                         facecolors="none", linewidths=1.1)
        ax_x.set_title(f"{entity} (кластер {int(labels[dataset.entities.index(entity)])}): "
                       f"X, CL = {limits['CL']:.2f}", fontsize=7.5, loc="left")
        ax_x.set_ylabel(metric_label(metric), fontsize=7)
        _finish_axes(ax_x, [values],
                     [limits["CL"], limits["UCL"], limits["LCL"]], years)

        moving = computed["moving_ranges"]
        ax_mr.plot(years[1:], moving, "-o", ms=3.0, lw=1.0, color=ACCENT, zorder=3)
        ax_mr.axhline(limits["MR_CL"], color=INK, lw=0.8, zorder=1)
        ax_mr.axhline(limits["MR_UCL"], color=ALERT, lw=0.7, ls="--", zorder=1)
        ax_mr.axhline(limits["MR_LCL"], color=ALERT, lw=0.7, ls="--", zorder=1)
        if computed["mr_signals"]:
            xs = [years[position - 1] for position in computed["mr_signals"]
                  if 0 < position <= len(years)]
            ys = [moving[position - 2] for position in computed["mr_signals"]
                  if 1 < position <= len(moving) + 1]
            ax_mr.scatter(xs, ys, s=34, color=ALERT, zorder=5, marker="o",
                          facecolors="none", linewidths=1.1)
        ax_mr.set_title(f"MR, CL = {limits['MR_CL']:.2f}", fontsize=7.5, loc="left")
        ax_mr.set_ylabel("MR", fontsize=7)
        _finish_axes(ax_mr, [moving],
                     [limits["MR_CL"], limits["MR_UCL"], limits["MR_LCL"]], years[1:])
        if index == rows - 1:
            ax_x.set_xlabel("год", fontsize=7)
            ax_mr.set_xlabel("год", fontsize=7)
        for ax in (ax_x, ax_mr):
            for spine in ax.spines.values():
                spine.set_color(INK)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, stem)


def render_cluster_charts(dataset: Dataset, labels: np.ndarray, stem: Path,
                          title: str, metric: str | None = None
                          ) -> tuple[Path, Path]:
    """Групповые карты X-bar и R по кластерам: строка на кластер."""
    plt = _style()
    from spc_core.style import ACCENT, ALERT, INK

    metric = metric or dataset.metrics[0]
    rows_data = [row for row in cluster_charts(dataset, labels, metric)
                 if row.get("status") == "рассчитана"]
    if not rows_data:
        fig, ax = plt.subplots(figsize=(4.0, 2.0))
        ax.text(0.5, 0.5, "групповые карты не рассчитаны", ha="center", va="center")
        ax.set_axis_off()
        return _save(fig, stem)

    years = [int(year) for year in dataset.blocks[metric].columns]
    rows = len(rows_data)
    fig, axes = plt.subplots(rows, 2, figsize=(9.4, 2.2 * rows), squeeze=False,
                             gridspec_kw={"width_ratios": [1.9, 1.0]})
    for index, row in enumerate(rows_data):
        ax_x, ax_r = axes[index][0], axes[index][1]
        ax_x.plot(years, row["mean_series"], "-o", ms=3.0, lw=1.0, color=ACCENT, zorder=3)
        for bound, style in ((row["x_cl"], "-"), (row["x_ucl"], "--"),
                             (row["x_lcl"], "--")):
            ax_x.axhline(bound, color=INK if style == "-" else ALERT,
                         lw=0.8 if style == "-" else 0.7, ls=style, zorder=1)
        if row["x_signals"]:
            positions = [years.index(year) for year in row["x_signals"]]
            ax_x.scatter([years[i] for i in positions],
                         [row["mean_series"][i] for i in positions],
                         s=34, color=ALERT, zorder=5, marker="o",
                         facecolors="none", linewidths=1.1)
        ax_x.set_title(f"кластер {row['cluster']} (n = {row['size']}): X-bar, "
                       f"CL = {row['x_cl']:.2f}", fontsize=7.5, loc="left")
        ax_x.set_ylabel(f"{metric_label(metric)}, %", fontsize=7)
        _finish_axes(ax_x, [row["mean_series"]],
                     [row["x_cl"], row["x_ucl"], row["x_lcl"]], years)

        ax_r.plot(years, row["range_series"], "-o", ms=3.0, lw=1.0, color=ACCENT, zorder=3)
        ax_r.axhline(row["r_cl"], color=INK, lw=0.8, zorder=1)
        ax_r.axhline(row["r_ucl"], color=ALERT, lw=0.7, ls="--", zorder=1)
        ax_r.axhline(row["r_lcl"], color=ALERT, lw=0.7, ls="--", zorder=1)
        if row["r_signals"]:
            ax_r.scatter(row["r_signals"],
                         [row["range_series"][years.index(year)]
                          for year in row["r_signals"]],
                         s=34, color=ALERT, zorder=5, marker="o",
                         facecolors="none", linewidths=1.1)
        ax_r.set_title(f"R, CL = {row['r_cl']:.2f}", fontsize=7.5, loc="left")
        ax_r.set_ylabel("R", fontsize=7)
        _finish_axes(ax_r, [row["range_series"]],
                     [row["r_cl"], row["r_ucl"], row["r_lcl"]], years)
        if index == rows - 1:
            ax_x.set_xlabel("год", fontsize=7)
            ax_r.set_xlabel("год", fontsize=7)
        for ax in (ax_x, ax_r):
            for spine in ax.spines.values():
                spine.set_color(INK)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, stem)
