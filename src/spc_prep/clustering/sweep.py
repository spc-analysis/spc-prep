"""Перебор числа кластеров ``k`` для одной задачи кластеризации.

Модуль отвечает на прикладной вопрос: при каком числе кластеров данные ещё
дают группы, пригодные для построения контрольных карт. В отличие от
:mod:`spc_prep.clustering.runner`, здесь ``k`` не выбирается внутри метода по
одному силуэту, а **задаётся** (``k = 2 … k_max``) и сравнивается между
собой по трём независимым свойствам:

- **пригодность к картам** — все кластеры не меньше ``min_cluster`` объектов,
  крупнейший не больше ``max_share`` выборки, шум не больше половины;
- **устойчивость** — средний ARI bootstrap-подвыборок (80 % предприятий);
- **согласие методов** — средний ARI между лучшими решениями разных методов
  при одном и том же ``k``.

Почему это разделение важно: силуэт и Calinski–Harabasz монотонно падают с
ростом ``k`` на слабо разделённых данных, а «максимум числа кластеров»
награждает дробление на мелкие группы. Оба критерия по отдельности дают
смещённый ответ, поэтому решение принимается по совокупности.

Пример
------
>>> from spc_prep.clustering.config import DATASETS
>>> from spc_prep.clustering.sweep import run_k_sweep
>>> result = run_k_sweep(DATASETS[6], k_max=5, bootstrap=50)
>>> result["summary"][0]["k"]
2
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (
    K_METHODS,
    MAX_CLUSTER_SHARE,
    METHOD_TITLES,
    N_INIT,
    SCALES,
    SEED,
    VIEW_TITLES,
    DatasetSpec,
)
from .datasets import Dataset, load_dataset
from .distances import euclidean
from .methods import fit_method, method_supports_view
from .metrics import bootstrap_stability, internal_metrics
from .metrics import agreement as agreement_metrics
from .transforms import build_view

#: Минимальный размер кластера, при котором группа пригодна для групповой
#: карты. Пять предприятий × 10 лет — 50 точек на карту; при меньшем числе
#: пределы управления опираются на единицы рядов.
MIN_CHART_CLUSTER = 5

#: Максимальная доля шума, при которой разбиение вообще рассматривается.
MAX_NOISE_SHARE = 0.5

#: Плотностные методы не принимают ``k``: для них перебор не определён, они
#: только диагностируются отдельно.
DENSITY_METHODS: tuple[str, ...] = ("dbscan", "hdbscan")


@dataclass(frozen=True)
class SweepSettings:
    """Параметры перебора."""

    k_max: int = 5
    bootstrap: int = 200
    seed: int = SEED
    n_init: int = N_INIT
    min_cluster: int = MIN_CHART_CLUSTER
    max_share: float = MAX_CLUSTER_SHARE
    share: float = 0.8


def sweep_pairs() -> list[tuple[str, str]]:
    """Пары «представление × шкала» для объектных представлений.

    ``shape`` не зависит от шкалы (корреляционное расстояние инвариантно к
    сдвигу и растяжению ряда), поэтому входит одной парой с ``none``.
    Представление ``entity_year`` исключено: его объект — наблюдение, а не
    предприятие, и число объектов другое (``n × T``).
    """
    pairs: list[tuple[str, str]] = []
    for view in ("series", "compact"):
        pairs.extend((view, scale) for scale in SCALES)
    pairs.append(("shape", "none"))
    return pairs


def _view_cache(dataset: Dataset) -> dict[tuple[str, str], tuple[np.ndarray | None, np.ndarray]]:
    """Построить ``(X, D)`` для каждой пары один раз.

    Построение представления дороже самого разбиения (сводные признаки,
    стандартизация, матрица расстояний), поэтому оно кэшируется.
    """
    cache: dict[tuple[str, str], tuple[np.ndarray | None, np.ndarray]] = {}
    for view, scale in sweep_pairs():
        data = build_view(dataset, view, scale)
        X = data.X if data.distance is None else None
        D = data.distance if data.distance is not None else euclidean(data.X)
        cache[(view, scale)] = (X, D)
    return cache


def _size_word(size: int) -> str:
    """Форма слова после «из»: 1 объекта, 2 объектов."""
    return "объекта" if size % 10 == 1 and size % 100 != 11 else "объектов"


def _eligible(sizes: list[int], n_valid: int, noise_share: float,
              settings: SweepSettings) -> tuple[bool, str]:
    """Пригодно ли разбиение для групповых карт и почему нет."""
    if len(sizes) < 2:
        return False, "меньше двух кластеров"
    if sizes[0] < settings.min_cluster:
        return False, f"кластер из {sizes[0]} {_size_word(sizes[0])}"
    if max(sizes) / max(n_valid, 1) > settings.max_share:
        return False, "доминирующий кластер"
    if noise_share > MAX_NOISE_SHARE:
        return False, "шум больше половины"
    return True, ""


def run_k_sweep(spec: DatasetSpec, *, k_max: int = 5, bootstrap: int = 200,
                seed: int = SEED, settings: SweepSettings | None = None) -> dict:
    """Полный перебор ``k = 2 … k_max`` по одной задаче.

    Returns
    -------
    dict
        ``grid`` — все конфигурации (список словарей);
        ``best`` — лучшее пригодное решение каждого метода при каждом ``k``;
        ``stability`` — bootstrap-устойчивость этих решений;
        ``agreement`` — матрица ARI между ними внутри каждого ``k``;
        ``summary`` — сводка по ``k``;
        ``softness`` — жёсткость нечёткого разбиения по ``k``;
        ``nestedness`` — ARI между решениями одного метода при разных ``k``;
        ``density`` — что дают плотностные методы (для них ``k`` не задаётся);
        ``meta`` — параметры прогона.
    """
    settings = settings or SweepSettings(k_max=k_max, bootstrap=bootstrap, seed=seed)
    started = time.time()
    dataset = load_dataset(spec)
    cache = _view_cache(dataset)
    k_grid = tuple(range(2, settings.k_max + 1))

    grid: list[dict] = []
    partitions: dict[tuple[int, str], np.ndarray] = {}

    for view, scale in sweep_pairs():
        X, D = cache[(view, scale)]
        if X is not None and X.shape[1] == 0:
            continue
        for method in K_METHODS:
            if not method_supports_view(method, view):
                continue
            for k in k_grid:
                labels = fit_method(method, X, D, k, seed=settings.seed,
                                    n_init=settings.n_init)
                info = internal_metrics(X, D, labels)
                valid = labels != -1
                n_valid = int(valid.sum())
                sizes = sorted(int((labels == c).sum())
                               for c in set(labels.tolist()) - {-1})
                ok, reason = _eligible(sizes, n_valid, info["noise_share"] or 0.0,
                                       settings)
                if info["silhouette"] is None:
                    ok, reason = False, "критерии не определены"
                grid.append({
                    "view": view,
                    "scale": scale,
                    "method": method,
                    "k": k,
                    "k_found": info["n_clusters"],
                    "sizes": sizes,
                    "min_cluster": info["min_cluster"],
                    "largest_share": round(max(sizes) / max(n_valid, 1), 6) if sizes else 0.0,
                    "noise_share": info["noise_share"],
                    "silhouette": info["silhouette"],
                    "calinski_harabasz": info["calinski_harabasz"],
                    "davies_bouldin": info["davies_bouldin"],
                    "dunn": info["dunn"],
                    "eligible": ok,
                    "reason": reason,
                })
                if ok:
                    # Ключ включает представление и шкалу: иначе метки
                    # перезаписывались бы последней конфигурацией метода, и
                    # устойчивость с согласием считались бы не по тем
                    # разбиениям, которые попали в таблицу «лучших».
                    partitions[(view, scale, method, k)] = np.asarray(labels)

    frame = pd.DataFrame(grid)

    # --- лучшее пригодное решение каждого метода при каждом k ---
    best: list[dict] = []
    for (k, method), group in frame[frame["eligible"]].groupby(["k", "method"]):
        row = group.sort_values("silhouette", ascending=False).iloc[0]
        best.append({**row.to_dict(), "config": f"{row['view']}|{row['scale']}|{method}|k{k}"})
    best_frame = pd.DataFrame(best).sort_values(["k", "method"]).reset_index(drop=True)

    # --- устойчивость ---
    stability: list[dict] = []
    reps = min(settings.bootstrap, 200)
    for _, row in best_frame.iterrows():
        k = int(row["k"])
        method = row["method"]
        X, D = cache[(row["view"], row["scale"])]
        base = partitions[(row["view"], row["scale"], method, k)]

        def fit(indices, X=X, D=D, method=method, k=k):
            X_sub = X[indices] if X is not None else None
            return fit_method(method, X_sub, D[np.ix_(indices, indices)], k,
                              seed=settings.seed, n_init=settings.n_init)

        stats = bootstrap_stability(fit, len(base), base, reps,
                                    settings.seed + 1, share=settings.share)
        stability.append({
            "k": k,
            "method": method,
            "view": row["view"],
            "scale": row["scale"],
            "reps": stats["reps"],
            **{key: stats[key] for key in
               ("ari_mean", "ari_q05", "ari_q50", "ari_q95", "jaccard_mean")},
        })
    stability_frame = pd.DataFrame(stability)

    # --- согласие методов внутри k ---
    # Сравниваются те же разбиения, что попали в таблицу «лучших»: по одному
    # на метод при данном k. Иначе метод с несколькими пригодными
    # представлениями давал бы несколько разных ответов, и «согласие»
    # смешивалось бы с выбором представления.
    agreement: list[dict] = []
    for k in k_grid:
        sub = best_frame[best_frame["k"] == k]
        by_method = {row["method"]: row for _, row in sub.iterrows()}
        methods = [m for m in METHODS_ORDER if m in by_method]
        if len(methods) < 2:
            continue

        def labels_of(method, by_method=by_method, k=k):
            row = by_method[method]
            return partitions[(row["view"], row["scale"], method, k)]

        matrix = np.ones((len(methods), len(methods)))
        for i, first in enumerate(methods):
            for j, second in enumerate(methods):
                if i < j:
                    value = agreement_metrics(labels_of(first),
                                              labels_of(second))["ari"]
                    matrix[i, j] = matrix[j, i] = float(value)
        off = matrix[np.triu_indices(len(methods), 1)]
        agreement.append({
            "k": k,
            "methods": methods,
            "matrix": matrix.round(6).tolist(),
            "mean_ari": round(float(off.mean()), 6),
            "min_ari": round(float(off.min()), 6),
            "max_ari": round(float(off.max()), 6),
            "pairs": int(off.size),
        })

    # --- сводка по k ---
    summary: list[dict] = []
    for k in k_grid:
        sub = best_frame[best_frame["k"] == k]
        stab = stability_frame[stability_frame["k"] == k]
        agree = next((row for row in agreement if row["k"] == k), None)
        summary.append({
            "k": k,
            "n_methods": int(sub.shape[0]),
            "n_eligible_configs": int(frame[(frame["k"] == k) & frame["eligible"]].shape[0]),
            "n_configs": int(frame[frame["k"] == k].shape[0]),
            "best_silhouette": round(float(sub["silhouette"].max()), 6) if not sub.empty else None,
            "mean_silhouette": round(float(sub["silhouette"].mean()), 6) if not sub.empty else None,
            "mean_min_cluster": round(float(sub["min_cluster"].mean()), 3) if not sub.empty else None,
            "mean_stability": round(float(stab["ari_mean"].mean()), 6) if not stab.empty else None,
            "median_stability": round(float(stab["ari_mean"].median()), 6) if not stab.empty else None,
            "min_stability": round(float(stab["ari_mean"].min()), 6) if not stab.empty else None,
            "mean_agreement": agree["mean_ari"] if agree else None,
            "min_agreement": agree["min_ari"] if agree else None,
            "n_methods_agreeing": len(agree["methods"]) if agree else 0,
        })

    # --- жёсткость нечёткого разбиения и вложенность решений ---
    # --- смещение критериев выбора числа кластеров ---
    criterion_bias = _criterion_bias(frame, k_grid)
    softness = _fuzzy_softness(dataset, cache, k_grid, settings)
    nestedness = _nestedness(best_frame, partitions, k_grid, settings)
    density = _density_diagnostics(dataset, cache, settings)
    chosen = choose_solution(summary, stability_frame, agreement, settings)
    sensitivity = _rule_sensitivity(summary, stability_frame, settings)
    chosen_labels = (partitions[(chosen["view"], chosen["scale"], chosen["method"], chosen["k"])]
                     if chosen else None)
    composition = _composition(dataset, chosen_labels) if chosen else []
    explained = _explained_variance(dataset, chosen_labels) if chosen else {}
    charts = _chart_plan(dataset, chosen_labels) if chosen else {}
    if chosen and charts:
        charts["hierarchy"] = _hierarchy_check(chosen, chosen_labels, cache, k_grid)
    extremes = _extremes(dataset)

    return {
        "dataset": spec.key,
        "title": spec.title,
        "summary_data": _summary(dataset),
        "grid": grid,
        "best": best_frame.to_dict("records"),
        "stability": stability_frame.to_dict("records"),
        "agreement": agreement,
        "summary": summary,
        "softness": softness,
        "nestedness": nestedness,
        "density": density,
        "criterion_bias": criterion_bias,
        "chosen": chosen,
        "sensitivity": sensitivity,
        "composition": composition,
        "explained": explained,
        "charts": charts,
        "extremes": extremes,
        "partitions": {
            f"{view}|{scale}|k{k}|{method}": labels.tolist()
            for (view, scale, method, k), labels in sorted(partitions.items())
        },
        "meta": {
            "k_max": settings.k_max,
            "bootstrap": reps,
            "share": settings.share,
            "seed": settings.seed,
            "n_init": settings.n_init,
            "min_cluster": settings.min_cluster,
            "max_share": settings.max_share,
            "pairs": [f"{view}|{scale}" for view, scale in sweep_pairs()],
            "elapsed_seconds": round(time.time() - started, 2),
        },
    }


#: Порядок методов в таблицах и матрицах: от центроидных к дистанционным.
METHODS_ORDER: tuple[str, ...] = (
    "kmeans", "pam", "ward", "gmm", "spectral", "fuzzy",
    "average", "complete", "single",
)


def _summary(dataset: Dataset) -> dict:
    """Краткое описание выборки."""
    return {
        "n_entities": dataset.n,
        "n_years": len(dataset.years),
        "years": [int(y) for y in dataset.years],
        "metrics": list(dataset.metrics),
        "missing_cells": dataset.missing_cells,
        "missing_share": round(dataset.missing_share, 6),
        "entities": list(dataset.entities),
    }


def _fuzzy_softness(dataset: Dataset, cache, k_grid: tuple[int, ...],
                    settings: SweepSettings) -> list[dict]:
    """Насколько жёстки группы нечёткого c-means при каждом ``k``.

    Средняя максимальная принадлежность ``max_j u_ij``: значение около 1 —
    предприятие почти целиком в одном кластере, около ``1/k`` — границы
    размыты. Доля точек с ``max_j u_ij < 0.7`` показывает, у скольких
    предприятий принадлежность неоднозначна.
    """
    from .methods import fuzzy_cmeans

    X, _D = cache[("compact", "quantile")]
    rows = []
    for k in k_grid:
        _labels, U = fuzzy_cmeans(X, k, seed=settings.seed, n_init=min(10, settings.n_init),
                                  max_iter=150, tol=1e-4)
        top = U.max(axis=1)
        rows.append({
            "k": k,
            "mean_membership": round(float(top.mean()), 6),
            "median_membership": round(float(np.median(top)), 6),
            "share_below_0_7": round(float((top < 0.7).mean()), 6),
        })
    return rows


def _nestedness(best_frame: pd.DataFrame, partitions: dict[tuple[str, str, str, int], np.ndarray],
                k_grid: tuple[int, ...], settings: SweepSettings) -> list[dict]:
    """ARI между решениями одного метода при разных ``k``.

    Если решения при ``k`` и ``k + 1`` близки, большее число кластеров —
    уточнение меньшего, а не другая структура. Считается для нечёткого
    c-means: это единственный метод, который сохранял устойчивость на всём
    диапазоне. Берутся те же решения, что в таблице «лучших».
    """
    method = "fuzzy"
    rows = []
    chosen: dict[int, tuple[str, str]] = {}
    for _, row in best_frame[best_frame["method"] == method].iterrows():
        chosen[int(row["k"])] = (row["view"], row["scale"])
    available = [k for k in k_grid if k in chosen]
    for i, first in enumerate(available):
        for second in available[i + 1:]:
            view_a, scale_a = chosen[first]
            view_b, scale_b = chosen[second]
            value = agreement_metrics(
                partitions[(view_a, scale_a, method, first)],
                partitions[(view_b, scale_b, method, second)])["ari"]
            rows.append({"method": method, "k_a": first, "k_b": second,
                         "ari": round(float(value), 6)})
    return rows


def _density_diagnostics(dataset: Dataset, cache, settings: SweepSettings) -> list[dict]:
    """Что дают DBSCAN и HDBSCAN: ``k`` у них не задаётся.

    Параметры фиксированы в реализации (``eps`` по 90-му квантилю соседских
    расстояний, ``min_samples = min(5, n // 5)``). На малых выборках это
    сводится к «один кластер плюс выбросы» или «всё шум», поэтому результат
    приводится отдельно, а не как участник перебора.
    """
    rows = []
    for view, scale in (("series", "zscore"), ("compact", "zscore"),
                        ("compact", "quantile")):
        X, D = cache[(view, scale)]
        for method in DENSITY_METHODS:
            labels = fit_method(method, X, D, 2, seed=settings.seed,
                                n_init=settings.n_init)
            clusters = [int((labels == c).sum()) for c in set(labels.tolist()) - {-1}]
            rows.append({
                "view": view,
                "scale": scale,
                "method": method,
                "n_clusters": len(clusters),
                "sizes": sorted(clusters),
                "noise": int((labels == -1).sum()),
                "n_objects": int(len(labels)),
            })
    return rows


#: Порог устойчивости, при котором разбиение считается воспроизводимым.
#: Соответствует нижней границе «существенного» согласия по шкале
#: Landis–Koch (1977): 0,61–0,80.
STABILITY_THRESHOLD = 0.60


def choose_solution(summary: list[dict], stability: pd.DataFrame,
                    agreement: list[dict], settings: SweepSettings) -> dict | None:
    """Выбрать итоговое ``k`` и метод по зафиксированному правилу.

    Правило задано до прогона и не подбирается под результат:

    1. рассматриваются только ``k``, при которых пригодные разбиения дали
       хотя бы два метода;
    2. требуется медианная bootstrap-устойчивость по методам не ниже
       :data:`STABILITY_THRESHOLD` (0,60 — нижняя граница «существенного»
       согласия по Landis–Koch) и средний минимальный кластер не меньше
       ``settings.min_cluster``;
    3. из прошедших берётся **наибольшее** ``k``: чем больше групп, тем
       полезнее карты, если данные это выдерживают;
    4. метод для выбранного ``k`` — с наибольшей устойчивостью.

    Если ни одно ``k`` не проходит, возвращается ``None``: значит, групп,
    пригодных для карт и воспроизводимых одновременно, данные не дают.
    """
    stab = stability.copy()
    candidates = []
    for row in summary:
        k = int(row["k"])
        sub = stab[stab["k"] == k]
        if row["n_methods"] < 2 or sub.empty:
            continue
        median_stability = float(sub["ari_mean"].median())
        if median_stability < STABILITY_THRESHOLD:
            continue
        if (row["mean_min_cluster"] or 0) < settings.min_cluster:
            continue
        best_row = sub.sort_values("ari_mean", ascending=False).iloc[0]
        candidates.append({
            "k": k,
            "method": best_row["method"],
            "view": best_row["view"],
            "scale": best_row["scale"],
            "stability": float(best_row["ari_mean"]),
            "median_stability": round(median_stability, 6),
            "min_cluster": row["mean_min_cluster"],
            "silhouette": None,
            "mean_agreement": row["mean_agreement"],
            "n_methods": row["n_methods"],
            "key": f"{best_row['view']}|{best_row['scale']}|k{k}|{best_row['method']}",
        })
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item["k"], item["stability"]))


def _rule_sensitivity(summary: list[dict], stability: pd.DataFrame,
                      settings: SweepSettings) -> list[dict]:
    """Как итоговое ``k`` зависит от порога устойчивости.

    Правило выбора опирается на порог, и честный отчёт должен показать, где
    ответ меняется. Для каждого порога из сетки 0,50…0,90 берётся наибольшее
    ``k``, проходящее условие пригодности к картам, — так же, как в
    :func:`choose_solution`. Если ``k`` меняется только при порогах выше
    фактической медианной устойчивости, результат устойчив к выбору порога;
    если рядом, вывод надо формулировать осторожно.
    """
    thresholds = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
    rows = []
    for threshold in thresholds:
        passed = []
        for row in summary:
            k = int(row["k"])
            sub = stability[stability["k"] == k]
            if row["n_methods"] < 2 or sub.empty:
                continue
            if float(sub["ari_mean"].median()) < threshold:
                continue
            if (row["mean_min_cluster"] or 0) < settings.min_cluster:
                continue
            passed.append(k)
        rows.append({
            "threshold": threshold,
            "chosen_k": max(passed) if passed else None,
            "passed_k": passed,
        })
    return rows


def _composition(dataset: Dataset, labels: np.ndarray) -> list[dict]:
    """Состав выбранного разбиения и его пригодность к групповой карте.

    Помимо размера и медиан по кластеру считается **доля разброса,
    объяснённая разбиением** (``eta²``): отношение межкластерного разброса к
    общему по каждому показателю. Для карт это ключевая величина. Если
    ``eta²`` мал, кластеры различаются средним уровнем, но внутри каждого
    остаётся почти весь разброс — и общие пределы управления будут такими же
    широкими, как по всей выборке, то есть группировка ничего не даёт.

    Дополнительно считается ``within_share`` — доля наблюдений, попавших в
    интервал медиана ± 2 MAD своего кластера: прикладная мера однородности.
    """
    labels = np.asarray(labels)
    out = []
    for cluster in sorted(int(c) for c in set(labels.tolist()) - {-1}):
        idx = np.flatnonzero(labels == cluster)
        item: dict = {
            "cluster": cluster,
            "size": int(idx.size),
            "members": [dataset.entities[i] for i in idx],
        }
        for metric in dataset.metrics:
            block = dataset.blocks[metric].to_numpy(dtype=float)[idx]
            with np.errstate(all="ignore"):
                item[f"{metric}_median"] = round(float(np.nanmedian(block)), 6)
                item[f"{metric}_q25"] = round(float(np.nanquantile(block, 0.25)), 6)
                item[f"{metric}_q75"] = round(float(np.nanquantile(block, 0.75)), 6)
                item[f"{metric}_std"] = round(float(np.nanstd(block, ddof=1)), 6)
                center = float(np.nanmedian(block))
                mad = float(np.nanmedian(np.abs(block - center))) * 1.4826
                if mad > 1e-12:
                    inside = np.abs(block - center) <= 2.0 * mad
                    item[f"{metric}_within_share"] = round(float(np.nanmean(inside)), 4)
                else:
                    item[f"{metric}_within_share"] = None
            item[f"{metric}_missing"] = int(np.isnan(block).sum())
        out.append(item)
    return out


def _explained_variance(dataset: Dataset, labels: np.ndarray) -> dict[str, dict]:
    """Доля разброса показателя, объяснённая разбиением (``eta²``).

    ``eta² = SS_between / SS_total`` — та же величина, что в однофакторном
    дисперсионном анализе. Считается на двух уровнях, и это принципиально:

    - **по ячейкам** (все наблюдения панели) — то, что определяет ширину
      пределов управления групповой карты;
    - **по медианам предприятий** — то, что определяет содержательность
      типологии.

    Разница между ними — основной диагностический сигнал. Кластеризация по
    сводным признакам разделяет предприятия по уровню, поэтому на уровне
    медиан ``eta²`` может быть заметной, а на уровне ячеек — почти нулевой:
    внутри каждого предприятия разброс по годам больше, чем разница между
    предприятиями, и групповые карты от такой группировки не выигрывают.

    Приводится и «скорректированная» версия ``omega²``, которая не растёт
    механически с числом групп и годится для сравнения разбиений с разным k.
    """
    labels = np.asarray(labels)
    groups = sorted(int(c) for c in set(labels.tolist()) - {-1})
    out: dict[str, dict] = {}
    for metric in dataset.metrics:
        block = dataset.blocks[metric]
        cells = block.to_numpy(dtype=float)
        medians = block.median(axis=1).to_numpy(dtype=float)

        def eta2(values: np.ndarray, keep: np.ndarray | None = None
                 ) -> tuple[float | None, int, int]:
            mask = np.isfinite(values)
            if keep is not None:
                mask = mask & keep
            grand = float(np.nanmean(values[mask]))
            total = float(np.nansum((values[mask] - grand) ** 2))
            if total <= 1e-12:
                return None, 0, 0
            between = 0.0
            count = 0
            for cluster in groups:
                row_mask = labels == cluster
                cell_mask = row_mask[:, None] & mask if values.ndim == 2 else row_mask & mask
                n_cells = int(cell_mask.sum())
                if n_cells == 0:
                    continue
                center = float(np.nanmean(values[cell_mask]))
                between += n_cells * (center - grand) ** 2
                count += n_cells
            return between / total, len(groups) - 1, count - len(groups)

        cell_eta2, df_between, df_within = eta2(cells)
        median_eta2, _df_b, _df_w = eta2(medians)

        # Чувствительность к выбросам: та же доля, но без ячеек за пределами
        # медианы ± 4 MAD. Если разбиение объясняет разброс только за счёт
        # нескольких крайних точек, trimmed-версия это покажет.
        finite = cells[np.isfinite(cells)]
        center = float(np.median(finite)) if finite.size else 0.0
        mad = float(np.median(np.abs(finite - center))) * 1.4826 if finite.size else 0.0
        if mad > 1e-12:
            keep = np.abs(cells - center) <= 4.0 * mad
        else:
            keep = np.ones_like(cells, dtype=bool)
        trimmed_eta2, _df_b2, _df_w2 = eta2(cells, keep)

        def omega(value: float | None, ss_between_df: int, df_w: int,
                  total: float | None = None) -> float | None:
            if value is None or df_w <= 0:
                return None
            ss_between = value
            ss_within = 1.0 - value
            adjusted = ((ss_between - ss_between_df * ss_within / df_w)
                        / (ss_between + ss_within + ss_within / df_w))
            return round(float(adjusted), 6)

        out[metric] = {
            "eta2": round(float(cell_eta2), 6) if cell_eta2 is not None else None,
            "omega2": omega(cell_eta2, df_between, df_within),
            "eta2_entity": round(float(median_eta2), 6) if median_eta2 is not None else None,
            "eta2_trimmed": (round(float(trimmed_eta2), 6)
                             if trimmed_eta2 is not None else None),
            "trimmed_away": int(np.isfinite(cells).sum() - keep.sum()),
            "df_between": df_between,
            "df_within": df_within,
        }
    return out


def _hierarchy_check(chosen: dict, labels: np.ndarray,
                     cache: dict, k_grid: list[int]) -> dict:
    """Совпадает ли иерархия того же представления с выбранным разбиением.

    Проверка нужна как независимое свидетельство: K-Means и Ward — разные
    алгоритмы, и если разрез дендрограммы на том же k даёт то же разбиение,
    число групп подтверждено двумя методами с разной логикой. Матрица
    берётся из того же кэша, что и перебор, поэтому представление и шкала
    совпадают с выбранным решением.
    """
    from sklearn.metrics import adjusted_rand_score

    from .methods import hierarchical_cut

    X, D = cache[(chosen["view"], chosen["scale"])]
    distance = X is None
    matrix = D if distance else X
    # Ward определён для евклидова расстояния; для корреляционного
    # используется среднее звено — стандартная замена.
    method = "average" if distance else "ward"
    out: dict = {"method": method, "distance": distance, "by_k": []}
    for k in k_grid:
        cut_labels, cut, _Z = hierarchical_cut(matrix, k, method=method,
                                               distance=distance)
        sizes = sorted(int(value) for value in np.bincount(cut_labels).tolist()
                       if value > 0)
        entry = {
            "k": int(k),
            "cut": round(float(cut), 6),
            "sizes": sizes,
            "ari": round(float(adjusted_rand_score(labels, cut_labels)), 6),
        }
        out["by_k"].append(entry)
        if int(k) == int(chosen["k"]):
            out.update(entry)
            out["agrees"] = bool(entry["ari"] >= 0.90)
            heights = np.sort(_Z[:, 2])
            lower = len(heights) - int(k)
            if 0 <= lower < len(heights) - 1:
                out["lower_merge"] = round(float(heights[lower]), 6)
                out["upper_merge"] = round(float(heights[lower + 1]), 6)
                out["gap_ratio"] = round(float(heights[lower + 1]
                                              / max(heights[lower], 1e-12)), 4)
    return out


def _chart_plan(dataset: Dataset, labels: np.ndarray) -> dict:
    """План карт по выбранному разбиению: какие предприятия и какие карты.

    Разделение обязанностей: :mod:`spc_prep.clustering.charts` считает пределы
    и сигналы, здесь результат только складывается в отчётную структуру.
    Пустое значение ``decision`` означает, что пригодных карт нет.
    """
    from .charts import chart_advice, cluster_charts, entity_charts, pick_examples

    entities = entity_charts(dataset, labels)
    advice = chart_advice(dataset, labels)
    return {
        "decision": advice["decision"],
        "advice": advice,
        "entities": entities,
        "clusters": cluster_charts(dataset, labels),
        "picks": pick_examples(entities),
    }


def _extremes(dataset: Dataset) -> list[dict]:
    """Предприятия с крайними значениями: проверка, не определяется ли
    разбиение одним выбросом.

    Возвращает по каждому показателю три предприятия с наибольшей и три с
    наименьшей медианой ряда, максимальное по модулю наблюдение и три
    наиболее резких отклонения от собственного уровня предприятия
    (робастное z-отклонение). Это диагностика, а не отбор: из данных ничего
    не удаляется.
    """
    out = []
    for metric in dataset.metrics:
        block = dataset.blocks[metric]
        medians = block.median(axis=1)
        ordered = medians.sort_values()
        top = ordered.tail(3)[::-1]
        bottom = ordered.head(3)
        peak_entity = None
        peak_value = None
        for entity in dataset.entities:
            series = block.loc[entity]
            if series.empty:
                continue
            value = float(np.nanmax(np.abs(series))) if series.notna().any() else 0.0
            if peak_value is None or value > peak_value:
                peak_value = value
                peak_entity = entity
        out.append({
            "metric": metric,
            "highest": [[entity, round(float(value), 6)] for entity, value in top.items()],
            "lowest": [[entity, round(float(value), 6)] for entity, value in bottom.items()],
            "peak_entity": peak_entity,
            "peak_abs_value": round(float(peak_value), 6) if peak_value else None,
            "spikes": _spikes(block),
        })
    return out


def _spikes(block: pd.DataFrame, limit: int = 3) -> list[dict]:
    """Наиболее резкие отклонения значения от уровня своего предприятия.

    Отклонение считается по схеме leave-one-out: для года ``t`` медиана и
    MAD берутся по **остальным** годам предприятия, а не по всему ряду.
    Это важно, когда экстремальных лет несколько подряд: у CONST-32 три
    года из десяти (2019–2021) выходят за пределы остальных, и если считать
    масштаб по всему ряду, эти же точки раздувают MAD и перестают считаться
    выбросами. При leave-one-out каждая точка оценивается относительно
    невозмущённого уровня.

    Возвращаются наблюдения с отклонением больше трёх, отсортированные по
    убыванию; дополнительно — сколько лет предприятия попало в число
    отклонений, чтобы видеть не одну точку, а серию.
    """
    rows: list[dict] = []
    for entity in block.index:
        series = block.loc[entity].astype(float)
        valid = series.dropna()
        if valid.size < 4:
            continue
        flagged = 0
        for year, value in valid.items():
            others = valid.drop(labels=[year])
            center = float(others.median())
            mad = float((others - center).abs().median()) * 1.4826
            if mad <= 1e-12:
                continue
            score = abs(float(value) - center) / mad
            if score > 3.0:
                flagged += 1
                rows.append({
                    "entity": str(entity),
                    "year": int(year),
                    "value": round(float(value), 6),
                    "center": round(center, 6),
                    "score": round(score, 3),
                    "entity_years_flagged": 0,
                })
        if flagged:
            for row in rows:
                if row["entity"] == str(entity):
                    row["entity_years_flagged"] = flagged
    rows.sort(key=lambda item: -item["score"])
    return rows[:limit]


def _criterion_bias(frame: pd.DataFrame, k_grid: tuple[int, ...]) -> dict:
    """Как ведут себя силуэт и Калински–Харабас при росте ``k``.

    Разделение на «все конфигурации» и «пригодные» принципиально, и без него
    легко сделать неверный вывод. По всем 312 конфигурациям средний
    Калински–Харабас **растёт** с ``k``: вырожденные разбиения на десятки
    одиночных кластеров дают огромное отношение межкластерного разброса к
    внутрикластерному. После отсева по пригодности к картам картина
    меняется на противоположную — критерий падает с ``k``.

    Поэтому утверждение «критерий смещён к k = 2» верно только для пригодных
    разбиений, а на полном множестве конфигураций критерий смещён к
    максимальному ``k``. В отчёте приводятся оба ряда.
    """
    all_means = {
        "silhouette": frame.groupby("k")["silhouette"].mean().to_dict(),
        "calinski_harabasz": frame.groupby("k")["calinski_harabasz"].mean().to_dict(),
    }
    eligible = frame[frame["eligible"]]
    eligible_means = {
        "silhouette": eligible.groupby("k")["silhouette"].mean().to_dict(),
        "calinski_harabasz": eligible.groupby("k")["calinski_harabasz"].mean().to_dict(),
    }
    best_k: dict[str, dict[str, int]] = {}
    for criterion in ("silhouette", "calinski_harabasz"):
        counts: dict[str, int] = {}
        for _method, group in eligible.groupby("method"):
            sub = group.dropna(subset=[criterion])
            if sub.empty:
                continue
            k_best = int(sub.loc[sub[criterion].idxmax(), "k"])
            counts[str(k_best)] = counts.get(str(k_best), 0) + 1
        best_k[criterion] = dict(sorted(counts.items()))
    rows = []
    for k in k_grid:
        rows.append({
            "k": int(k),
            "n_configs": int((frame["k"] == k).sum()),
            "n_eligible": int(((frame["k"] == k) & frame["eligible"]).sum()),
            "silhouette_all": _round(all_means["silhouette"].get(k)),
            "silhouette_eligible": _round(eligible_means["silhouette"].get(k)),
            "calinski_all": _round(all_means["calinski_harabasz"].get(k)),
            "calinski_eligible": _round(eligible_means["calinski_harabasz"].get(k)),
        })
    return {"rows": rows, "best_k_by_method": best_k}


def _round(value) -> float | None:
    """Округлить до шести знаков, сохранив ``NaN`` как ``None``."""
    if value is None:
        return None
    number = float(value)
    return round(number, 6) if np.isfinite(number) else None


def frames(result: dict) -> dict[str, pd.DataFrame]:
    """Таблицы результата в виде ``DataFrame`` для CSV и отчёта."""
    grid = pd.DataFrame(result["grid"])
    best = pd.DataFrame(result["best"])
    stability = pd.DataFrame(result["stability"])
    summary = pd.DataFrame(result["summary"])
    softness = pd.DataFrame(result["softness"])
    nestedness = pd.DataFrame(result["nestedness"])
    density = pd.DataFrame(result["density"])
    charts = result.get("charts") or {}
    chart_entities = pd.DataFrame(charts.get("entities") or [])
    chart_clusters = pd.DataFrame(charts.get("clusters") or [])
    return {
        "grid": grid,
        "best": best,
        "stability": stability,
        "summary": summary,
        "softness": softness,
        "nestedness": nestedness,
        "density": density,
        "chart_entities": chart_entities,
        "chart_clusters": chart_clusters,
    }


def method_title(method: str) -> str:
    return METHOD_TITLES.get(method, method)


def view_title(view: str) -> str:
    return VIEW_TITLES.get(view, view)
