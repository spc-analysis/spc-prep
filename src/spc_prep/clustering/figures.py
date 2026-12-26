"""Графики эксперимента: согласие методов, выбор ``k``, дендрограмма, силуэт.

Все изображения сохраняются в ``docs/figures/`` парой ``.pdf`` + ``.png``:
PDF вставляется в отчёт LaTeX, PNG — для просмотра в браузере и git-diff.
Стиль берётся из :mod:`spc_core.style`, чтобы графики не выбивались из
остальных карт проекта.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .doc import figure_paths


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


def agreement_heatmap(keys: list[str], matrix: np.ndarray, stem: Path,
                      title: str) -> tuple[Path, Path]:
    """Тепловая карта ARI между конфигурациями."""
    plt = _style()
    from spc_core.style import ACCENT, INK

    n = len(keys)
    fig, ax = plt.subplots(figsize=(max(4.2, 0.22 * n + 2.4), max(3.4, 0.22 * n + 1.8)))
    image = ax.imshow(matrix, vmin=-0.2, vmax=1.0, cmap="RdBu_r", interpolation="nearest")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(keys, rotation=90, fontsize=5.2)
    ax.set_yticklabels(keys, fontsize=5.2)
    ax.set_title(title, fontsize=8)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    colorbar.ax.tick_params(labelsize=6)
    colorbar.set_label("ARI", fontsize=7)
    for spine in ax.spines.values():
        spine.set_color(INK)
    fig.tight_layout()
    return _save(fig, stem)


def k_selection_curves(table, stem: Path, title: str) -> tuple[Path, Path]:
    """Силуэт по ``k`` для методов на одной шкале представления ``series``."""
    plt = _style()
    from spc_core.style import ALERT, INK, PALETTE

    subset = table[(table["view"] == "series") & (table["scale"] == "zscore")]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for index, (method, group) in enumerate(subset.groupby("method")):
        group = group.sort_values("k_requested")
        if group["k_requested"].isna().all():
            continue
        xs = group["k_requested"].to_numpy(dtype=float)
        ys = group["silhouette"].to_numpy(dtype=float)
        mask = np.isfinite(ys)
        if mask.sum() < 2:
            continue
        color = PALETTE[index % len(PALETTE)]
        ax.plot(xs[mask], ys[mask], marker="o", ms=3, lw=1.0, color=color,
                label=method)
    ax.axhline(0, color=INK, lw=0.5, ls=":")
    ax.set_xlabel("число кластеров $k$")
    ax.set_ylabel("средний силуэт")
    ax.set_title(title, fontsize=9)
    ax.legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    return _save(fig, stem)


def silhouette_plot(labels: np.ndarray, D: np.ndarray, stem: Path,
                    title: str) -> tuple[Path, Path]:
    """Силуэтная диаграмма по кластерам."""
    plt = _style()
    from spc_core.style import ALERT, INK, PALETTE, CENTER

    from spc_prep.explore import silhouette_per_point

    scores = silhouette_per_point(D, labels)
    order = np.argsort(-scores)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    y, ticks, ticklabels = 0.0, [], []
    for cluster in np.unique(labels[order]):
        mask = labels[order] == cluster
        values = scores[order][mask]
        ax.barh(np.arange(y, y + mask.sum()), values, height=0.85,
                color=PALETTE[int(cluster) % len(PALETTE)], edgecolor=INK, lw=0.3)
        ticks.append(y + (mask.sum() - 1) / 2)
        ticklabels.append(f"кластер {int(cluster)}")
        y += mask.sum() + 0.8
    ax.axvline(0, color=CENTER, lw=0.6)
    ax.axvline(float(scores.mean()), color=ALERT, lw=0.9, ls="--",
               label=f"средний {scores.mean():.3f}".replace(".", ","))
    ax.set_yticks(ticks)
    ax.set_yticklabels(ticklabels, fontsize=7)
    ax.set_xlabel("силуэт $s(t)$")
    ax.set_title(title, fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    return _save(fig, stem)


def dendrogram(D: np.ndarray, labels: np.ndarray, stem: Path, title: str,
               method: str = "average") -> tuple[Path, Path]:
    """Дендрограмма с подписями объектов, окрашенная по кластерам."""
    plt = _style()
    from scipy.cluster.hierarchy import dendrogram, linkage

    Z = linkage(D[np.triu_indices_from(D, 1)], method=method)
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    dendrogram(Z, ax=ax, labels=labels, leaf_font_size=5.0, color_threshold=0)
    ax.set_ylabel("расстояние")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return _save(fig, stem)


def solution_dendrogram(matrix: np.ndarray, leaves: list[str], labels: np.ndarray,
                        k: int, stem: Path, title: str,
                        method: str = "ward",
                        distance: bool = False
                        ) -> tuple[Path, Path, np.ndarray, float]:
    """Дендрограмма представления с линией разреза на ``k`` кластеров.

    Рисунок отвечает на вопрос, который не виден в таблицах: **насколько
    естественно данные делятся на выбранное число групп**. Если разрез
    попадает в длинное вертикальное «плечо», группы отделены; если в плотную
    лесенку слияний, число групп навязано и соседние уровни почти
    равноправны.

    Листья окрашены по выбранному разбиению, а не по собственным кластерам
    дендрограммы: так видно, совпадает ли иерархическая структура с тем
    разбиением, которое попало в отчёт. Возвращаются также метки, полученные
    разрезом, и высота разреза — по ним считается ARI с выбранным решением.
    """
    plt = _style()
    from scipy.cluster.hierarchy import dendrogram
    from spc_core.style import ALERT, INK, PALETTE

    from .methods import hierarchical_cut

    cut_labels, cut, Z = hierarchical_cut(matrix, k, method=method,
                                          distance=distance)

    fig, ax = plt.subplots(figsize=(9.0, 4.1))

    n_leaves = len(leaves)

    def leaves_under(node: int) -> set[int]:
        if node < n_leaves:
            return {node}
        row = node - n_leaves
        return leaves_under(int(Z[row, 0])) | leaves_under(int(Z[row, 1]))

    def link_color(node: int) -> str:
        """Цвет ветви по узлу дерева: цвет кластера, если он однороден.

        SciPy передаёт в ``link_color_func`` **номер узла**, а не строку
        матрицы слияний: узлы ``0 … n−1`` — листья, дальше идут слияния
        ``n … 2n−2``. Поэтому строка матрицы — это ``node − n``.
        """
        members = leaves_under(node)
        clusters = {int(labels[index]) for index in members}
        if len(clusters) == 1:
            return PALETTE[clusters.pop() % len(PALETTE)]
        return "#9aa4ad"

    dendrogram(Z, ax=ax, labels=leaves, leaf_font_size=4.2, leaf_rotation=90,
               color_threshold=0, link_color_func=link_color)
    ax.axhline(cut, color=ALERT, lw=0.9, ls="--", zorder=1)
    ax.text(0.01, cut, f" разрез на $k={k}$", color=ALERT, fontsize=6.5,
            va="bottom", ha="left",
            transform=ax.get_yaxis_transform())
    labels = np.asarray(labels)
    cluster_of = {leaf: int(labels[index]) for index, leaf in enumerate(leaves)}
    for tick in ax.get_xticklabels():
        cluster = cluster_of.get(tick.get_text())
        if cluster is not None:
            tick.set_color(PALETTE[cluster % len(PALETTE)])
            tick.set_fontweight("bold")
    ax.set_ylabel("расстояние слияния")
    ax.set_title(title, fontsize=9)
    for spine in ax.spines.values():
        spine.set_color(INK)
    fig.tight_layout()
    pdf, png = _save(fig, stem)
    return pdf, png, cut_labels, cut


def cluster_profiles(dataset, labels, stem: Path, title: str,
                     metrics: tuple[str, ...]) -> tuple[Path, Path]:
    """Средний ряд по годам для каждого кластера и показателя.

    Рисунок отвечает на прикладной вопрос: похожи ли ряды внутри кластера
    настолько, чтобы строить по ним одну групповую карту. Толстая линия —
    медиана кластера, тонкие — отдельные предприятия: если тонкие линии
    расходятся широко, групповая карта смешает разные процессы.
    """
    plt = _style()
    from spc_core.style import INK, PALETTE

    labels = np.asarray(labels)
    clusters = sorted(int(c) for c in set(labels.tolist()) - {-1})
    if not clusters:
        fig, ax = plt.subplots(figsize=(4.0, 2.4))
        ax.text(0.5, 0.5, "кластеры не найдены", ha="center", va="center")
        ax.set_axis_off()
        return _save(fig, stem)

    years = [int(year) for year in dataset.years]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(6.2, 2.4 * len(metrics)),
                             sharex=True, squeeze=False)
    clipped = 0
    for row_index, metric in enumerate(metrics):
        ax = axes[row_index][0]
        block = dataset.blocks[metric]
        values = block.to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        # Ось ограничивается робастным диапазоном: два-три выброса на всю
        # панель сжимают остальные сорок рядов в горизонтальную линию, и
        # рисунок перестаёт отвечать на вопрос об однородности групп.
        if finite.size:
            # Робастная шкала: медиана ± 4 MAD. Квантили 1–99 % на тяжёлых
            # хвостах остаются широкими, потому что сами квантили тянутся за
            # выбросами; MAD от них не зависит.
            center = float(np.median(finite))
            mad = float(np.median(np.abs(finite - center))) * 1.4826
            if mad > 1e-12:
                low, high = center - 4.0 * mad, center + 4.0 * mad
            else:
                low, high = float(finite.min()), float(finite.max())
            pad = 0.08 * (high - low) if high > low else 1.0
            ax.set_ylim(low - pad, high + pad)
            clipped = int(np.sum((finite < low) | (finite > high)))
        for cluster in clusters:
            mask = labels == cluster
            color = PALETTE[cluster % len(PALETTE)]
            for series in values[mask]:
                ax.plot(years, series, color=color, lw=0.6, alpha=0.4)
            with np.errstate(all="ignore"):
                median = np.nanmedian(values[mask], axis=0)
            ax.plot(years, median, color=color, lw=1.8,
                    label=f"кластер {cluster} (n = {int(mask.sum())})")
        label = {"roe": "ROE", "kfu": "КФУ"}.get(metric, metric.upper())
        ax.set_ylabel(label)
        ax.set_title(title, fontsize=9)
        ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper left")
        for spine in ax.spines.values():
            spine.set_color(INK)
    if clipped:
        fig.text(0.01, 0.005,
                 f"ось ограничена медианой ± 4 MAD; за пределами — {clipped} "
                 f"наблюдений",
                 fontsize=6, ha="left", va="bottom")
    axes[-1][0].set_xlabel("год")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return _save(fig, stem)


def sweep_tradeoff(summary, stability, stem: Path, title: str) -> tuple[Path, Path]:
    """Компромисс «число кластеров — размер группы — устойчивость — согласие».

    Три панели по ``k``: средний минимальный кластер (пригодность к картам),
    медианная bootstrap-устойчивость (воспроизводимость) и средний ARI между
    методами (согласие). Вертикальные линии — пороги 5 предприятий и 0,60.
    """
    plt = _style()
    from spc_core.style import ACCENT, ALERT, INK, PALETTE

    summary = summary.sort_values("k")
    ks = summary["k"].to_numpy(dtype=int)
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.0))

    ax = axes[0]
    ax.plot(ks, summary["mean_min_cluster"], marker="o", ms=4, lw=1.2, color=ACCENT)
    ax.axhline(5, color=ALERT, lw=0.8, ls="--")
    ax.set_xlabel("число кластеров $k$")
    ax.set_ylabel("средний минимальный кластер")
    ax.set_title("(а) размер группы", fontsize=9)

    ax = axes[1]
    column = "median_stability" if "median_stability" in summary else "mean_stability"
    ax.plot(ks, summary[column], marker="o", ms=4, lw=1.2, color=ACCENT,
            label="медиана по методам")
    ax.axhline(0.60, color=ALERT, lw=0.8, ls="--", label="порог 0,60")
    ax.fill_between(ks, summary["min_stability"], summary[column],
                    color=ACCENT, alpha=0.12)
    ax.set_xlabel("число кластеров $k$")
    ax.set_ylabel("bootstrap ARI")
    ax.set_title("(б) устойчивость", fontsize=9)
    ax.legend(frameon=False, fontsize=5.5, loc="lower right")

    ax = axes[2]
    ax.plot(ks, summary["mean_agreement"], marker="s", ms=4, lw=1.2, color=INK)
    ax.set_xlabel("число кластеров $k$")
    # Подпись короткая: длинная («средний ARI между методами») при трёх
    # панелях наезжает на соседнюю ось.
    ax.set_ylabel("средний ARI")
    ax.set_title("(в) согласие методов", fontsize=9)
    ax.set_ylim(-0.05, 1.0)

    for ax in axes:
        for spine in ax.spines.values():
            spine.set_color(INK)
        ax.grid(True, lw=0.3, alpha=0.4)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(w_pad=2.5)
    return _save(fig, stem)


def sweep_stability(stability, stem: Path, title: str) -> tuple[Path, Path]:
    """Bootstrap-устойчивость по методам, сгруппированная по ``k``."""
    plt = _style()
    from spc_core.style import ACCENT, ALERT, INK, PALETTE

    if stability.empty:
        fig, ax = plt.subplots(figsize=(4.0, 2.0))
        ax.text(0.5, 0.5, "устойчивость не рассчитана", ha="center", va="center")
        ax.set_axis_off()
        return _save(fig, stem)

    methods = list(dict.fromkeys(stability["method"]))
    ks = sorted(stability["k"].unique())
    width = 0.8 / max(1, len(methods))
    fig, ax = plt.subplots(figsize=(max(6.0, 1.1 * len(ks) + 3.2), 3.2))
    for index, method in enumerate(methods):
        subset = stability[stability["method"] == method].sort_values("k")
        positions = np.array([ks.index(k) for k in subset["k"]], dtype=float)
        offsets = positions - 0.4 + width * (index + 0.5)
        ax.bar(offsets, subset["ari_mean"], width=width,
               color=PALETTE[index % len(PALETTE)], edgecolor=INK, lw=0.3,
               label=method)
        ax.errorbar(offsets, subset["ari_mean"],
                    yerr=[subset["ari_mean"] - subset["ari_q05"],
                          subset["ari_q95"] - subset["ari_mean"]],
                    fmt="none", ecolor=INK, elinewidth=0.5, capsize=1.2)
    ax.axhline(0.60, color=ALERT, lw=0.8, ls="--", label="порог 0,60")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f"$k={k}$" for k in ks])
    ax.set_ylabel("bootstrap ARI (среднее, 5–95 %)")
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=9)
    # Легенда выносится под оси: при девяти методах она занимала половину
    # поля и закрывала столбцы.
    ax.legend(frameon=False, fontsize=6, ncol=min(5, len(methods) + 1),
              loc="upper center", bbox_to_anchor=(0.5, -0.12))
    for spine in ax.spines.values():
        spine.set_color(INK)
    fig.tight_layout()
    return _save(fig, stem)


def sweep_membership(softness, stem: Path, title: str) -> tuple[Path, Path]:
    """Средняя максимальная принадлежность нечёткого разбиения по ``k``.

    Значение около 1 — группы жёсткие; около ``1/k`` — границы размыты.
    Пунктиром показан уровень «ничьей» ``1/k``.
    """
    plt = _style()
    from spc_core.style import ACCENT, ALERT, INK

    softness = softness.sort_values("k")
    ks = softness["k"].to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.plot(ks, softness["mean_membership"], marker="o", ms=4, lw=1.3, color=ACCENT,
            label="средняя $\\max_j u_{ij}$")
    ax.plot(ks, 1.0 / ks, marker="", lw=0.9, ls="--", color=ALERT,
            label="уровень «ничьей» $1/k$")
    ax.fill_between(ks, 1.0 / ks, softness["mean_membership"],
                    color=ACCENT, alpha=0.12)
    ax.set_xlabel("число кластеров $k$")
    ax.set_ylabel("принадлежность")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(int(k)) for k in ks])
    ax.set_title(title, fontsize=9)
    ax.legend(frameon=False, fontsize=6)
    for spine in ax.spines.values():
        spine.set_color(INK)
    fig.tight_layout()
    return _save(fig, stem)


def stability_bars(stability: dict, stem: Path, title: str) -> tuple[Path, Path]:
    """Столбцы средней устойчивости (ARI и Jaccard) по конфигурациям."""
    plt = _style()
    from spc_core.style import ACCENT, ALERT, INK

    items = [(cid, entry) for cid, entry in stability.items()
             if entry.get("ari_mean") is not None]
    if not items:
        fig, ax = plt.subplots(figsize=(4.0, 2.0))
        ax.text(0.5, 0.5, "устойчивость не рассчитана", ha="center", va="center")
        ax.set_axis_off()
        return _save(fig, stem)
    fig, ax = plt.subplots(figsize=(max(4.6, 0.55 * len(items) + 2), 3.0))
    positions = np.arange(len(items))
    ari = [entry["ari_mean"] for _, entry in items]
    jac = [entry["jaccard_mean"] or 0.0 for _, entry in items]
    ax.bar(positions - 0.2, ari, width=0.4, color=ACCENT, label="ARI (среднее)")
    ax.bar(positions + 0.2, jac, width=0.4, color=ALERT, label="Jaccard (среднее)")
    ax.set_xticks(positions)
    ax.set_xticklabels([cid.replace("|", "\n") for cid, _ in items], fontsize=5.4)
    ax.set_ylim(0, 1.05)
    ax.axhline(0.8, color=INK, lw=0.6, ls=":", label="порог 0,8")
    ax.set_ylabel("доля согласия")
    ax.set_title(title, fontsize=9)
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    return _save(fig, stem)


def profile_scatter(X: np.ndarray, labels: np.ndarray, names: list[str],
                    stem: Path, title: str) -> tuple[Path, Path]:
    """Проекция на первые две главные компоненты с метками кластеров."""
    plt = _style()
    from spc_core.style import INK, PALETTE

    from spc_prep.explore import pca

    if X.shape[1] < 2 or X.shape[0] < 3:
        fig, ax = plt.subplots(figsize=(4.0, 2.4))
        ax.text(0.5, 0.5, "проекция недоступна", ha="center", va="center")
        ax.set_axis_off()
        return _save(fig, stem)
    standardized = (X - X.mean(0)) / np.where(X.std(0, ddof=1) > 0, X.std(0, ddof=1), 1.0)
    _evals, _ratio, scores, _loadings = pca(standardized)
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    for cluster in np.unique(labels):
        mask = labels == cluster
        color = INK if cluster == -1 else PALETTE[int(cluster) % len(PALETTE)]
        ax.scatter(scores[mask, 0], scores[mask, 1], s=22, color=color,
                   edgecolor="white", lw=0.3,
                   label="шум" if cluster == -1 else f"кластер {int(cluster)}")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title, fontsize=9)
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    return _save(fig, stem)
