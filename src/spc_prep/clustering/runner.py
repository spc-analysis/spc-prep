"""Движок эксперимента: перебор конфигураций, устойчивость, консенсус.

Модуль не печатает и не рисует: он возвращает словари, пригодные для JSON и
таблиц. Это позволяет перезапускать расчёт без пересборки отчётов и держать
CLI тонким.

Схема одного датасета
---------------------
1. Для каждой пары «представление × шкала» строится матрица признаков.
2. Для каждого поддерживаемого метода перебирается ``k``; лучшее ``k``
   выбирается по силуэту (для плотностных методов ``k`` не задаётся).
3. Конфигурации с вырожденным разбиением (один кластер, весь шум) помечаются
   и исключаются из матрицы согласия.
4. Для лучших конфигураций считается bootstrap-устойчивость.
5. Строится матрица согласия, консенсусное разбиение, состав кластеров.
6. Выполняются проверки симметричности.
"""

from __future__ import annotations

import hashlib
from itertools import product

import numpy as np
import pandas as pd

from . import metrics as M
from .config import (
    BALANCED_CLUSTER_SIZE,
    BOOTSTRAP,
    CHART_MIN_ENTITIES,
    DATASETS,
    K_METHODS,
    MAX_CLUSTER_SHARE,
    METHODS,
    MIN_CLUSTER_SIZE,
    N_INIT,
    SCALES,
    SEED,
    VIEWS,
    DatasetSpec,
    entity_year_k_range,
    k_range,
)
from .datasets import Dataset, dataset_summary, load_dataset
from .distances import distance_diagnostics, euclidean
from .methods import fit_method, method_supports_view
from .transforms import ViewData, build_view

#: Минимальная доля крупнейшего кластера, при которой разбиение считается
#: вырожденным (всё в одном кластере — это отсутствие кластерной структуры).
MAX_DOMINANT_SHARE = 0.9

#: Сколько лучших конфигураций проверять на устойчивость.
STABILITY_TOP = 3

#: Методы, для которых ``k`` не задаётся.
FREE_K_METHODS = frozenset({"dbscan", "hdbscan"})


def config_id(view: str, scale: str, method: str, k: int | None) -> str:
    """Короткий идентификатор конфигурации для таблиц и меток."""
    suffix = f"k{k}" if k is not None else "free"
    return f"{view}|{scale}|{method}|{suffix}"


def is_degenerate(labels: np.ndarray) -> tuple[bool, str]:
    """Вырожденное ли разбиение и почему."""
    labels = np.asarray(labels)
    valid = labels[labels != -1]
    if valid.size == 0:
        return True, "весь набор — шум"
    counts = np.bincount(valid)
    clusters = int((counts > 0).sum())
    if clusters < 2:
        return True, "один кластер"
    dominant = counts.max() / valid.size
    if dominant > MAX_DOMINANT_SHARE:
        return True, f"доминирующий кластер {dominant:.2%}"
    if (labels == -1).mean() > 0.5:
        return True, f"шум {np.mean(labels == -1):.2%}"
    return False, ""


def _bootstrap_fit(view: ViewData, method: str, k: int | None, seed: int):
    """Функция ``fit(indices)`` для bootstrap-устойчивости."""
    X = view.X
    D_full = view.distance if view.distance is not None else euclidean(X)

    def fit(indices: np.ndarray) -> np.ndarray:
        if view.distance is not None:
            D = D_full[np.ix_(indices, indices)]
            X_sub = None
        else:
            X_sub = X[indices]
            D = euclidean(X_sub)
        return fit_method(method, X_sub, D, k or 2, seed=seed, n_init=N_INIT)

    return fit


def run_dataset(spec: DatasetSpec, *, bootstrap: int = BOOTSTRAP,
                fast: bool = False) -> dict:
    """Полный расчёт по одному датасету.

    Parameters
    ----------
    spec:
        Описание задачи.
    bootstrap:
        Число bootstrap-повторов; ``0`` отключает устойчивость.
    fast:
        Сокращённый режим для отладки: меньше повторов и методов.
    """
    dataset = load_dataset(spec)
    n = dataset.n
    k_grid = k_range(n)
    summary = dataset_summary(dataset)

    rows: list[dict] = []
    partitions: dict[str, np.ndarray] = {}
    views: dict[str, ViewData] = {}
    best_per_method: dict[tuple[str, str, str], dict] = {}

    methods = METHODS if not fast else ("kmeans", "pam", "ward", "hdbscan", "gmm")
    scales = SCALES if not fast else ("zscore", "robust")
    views_list = VIEWS if not fast else ("series", "compact")

    # ``shape`` не зависит от шкалы: корреляционное расстояние инвариантно к
    # сдвигу и растяжению ряда. Одна конфигурация вместо четырёх.
    configs = [
        (view, "none") if view == "shape" else (view, scale)
        for view in views_list
        for scale in (("none",) if view == "shape" else scales)
    ]

    for view, scale in configs:
        view_data = build_view(dataset, view, scale)
        views[f"{view}|{scale}"] = view_data

        for method in methods:
            if not method_supports_view(method, view):
                continue
            X = view_data.X if view_data.distance is None else None
            D = view_data.distance if view_data.distance is not None else euclidean(
                view_data.X)
            if X is not None and X.shape[1] == 0:
                continue
            candidates = k_grid if method in K_METHODS else (None,)
            if view == "entity_year":
                candidates = (
                    entity_year_k_range(n) if method in K_METHODS else (None,)
                )
            for k in candidates:
                labels = fit_method(method, X, D, k or 2, seed=SEED, n_init=N_INIT)
                degen, reason = is_degenerate(labels)
                internal = M.internal_metrics(
                    view_data.X if view_data.distance is None else None, D, labels)
                cid = config_id(view, scale, method, k)
                row = {
                    "dataset": spec.key,
                    "config": cid,
                    "view": view,
                    "scale": scale,
                    "method": method,
                    "k_requested": k,
                    "k_found": internal["n_clusters"],
                    "degenerate": degen,
                    "degenerate_reason": reason,
                    **{key: internal[key] for key in
                       ("n_clusters", "n_noise", "noise_share", "min_cluster",
                        "silhouette", "calinski_harabasz", "davies_bouldin", "dunn")},
                }
                rows.append(row)
                # Разбиение участвует в рейтинге, только если оно пригодно для
                # построения карт: без кластера, поглотившего почти всю выборку,
                # и с шумом не выше половины. Одиночное предприятие в кластере
                # допустимо — для него строится индивидуальная карта, — но
                # «ровное» разбиение без одиночек предпочтительнее при прочих
                # равных: силуэт награждает выделение одного далёкого объекта.
                n_valid = int((labels != -1).sum())
                largest_share = (
                    max((int((labels == c).sum()) for c in set(labels.tolist()) - {-1}),
                        default=0) / max(n_valid, 1)
                )
                min_size = int(internal["min_cluster"])
                # Уровень пригодности к групповым картам:
                # 2 — все кластеры от BALANCED_CLUSTER_SIZE объектов;
                # 1 — есть кластер из двух объектов (20 точек на панели);
                # 0 — есть одиночка (только индивидуальная карта).
                tier = (2 if min_size >= BALANCED_CLUSTER_SIZE
                        else 1 if min_size >= 2 else 0)
                eligible = (
                    not degen
                    and min_size >= 1
                    and largest_share <= MAX_CLUSTER_SHARE
                    and (internal["noise_share"] or 0.0) <= 0.5
                )
                row["ranking_eligible"] = eligible
                row["balance_tier"] = tier if eligible else -1
                row["balanced"] = bool(eligible and tier >= 1)
                row["largest_cluster_share"] = round(float(largest_share), 6)
                row["chart_ready"] = bool(
                    eligible and min_size >= CHART_MIN_ENTITIES
                )
                row["min_cluster_required"] = CHART_MIN_ENTITIES
                if not degen:
                    partitions[cid] = labels
                if eligible:
                    key = (view, scale, method)
                    silhouette = (row["silhouette"]
                                  if row["silhouette"] is not None else -np.inf)
                    # Пригодность к картам важнее дробного силуэта: цель —
                    # группы сопоставимых предприятий, а не максимум метрики.
                    score = (tier, silhouette)
                    if key not in best_per_method or score > best_per_method[key]["score"]:
                        best_per_method[key] = {"score": score, "row": row, "cid": cid}

    table = pd.DataFrame(rows)
    k_choice = k_consensus(table)

    # --- выбор лучших конфигураций и bootstrap ---
    ranked = sorted(
        (entry for entry in best_per_method.values()
         if np.isfinite(entry["score"][1])),
        key=lambda e: e["score"],
        reverse=True,
    )
    stability: dict[str, dict] = {}
    if bootstrap:
        # Для view «предприятие-год» bootstrap по строкам ломает структуру
        # панели (год одного предприятия попадает в подвыборку без остальных
        # лет), поэтому устойчивость считается только для объектных view.
        for entry in ranked[:STABILITY_TOP]:
            row = entry["row"]
            if row["view"] == "entity_year":
                continue
            view_data = views[f"{row['view']}|{row['scale']}"]
            labels = partitions[entry["cid"]]
            fits = _bootstrap_fit(view_data, row["method"], row["k_requested"], SEED)
            reps = bootstrap if not fast else min(30, bootstrap)
            stability[entry["cid"]] = M.bootstrap_stability(
                fits, len(labels), labels, reps, SEED + 1)
            stability[entry["cid"]]["method"] = row["method"]
            stability[entry["cid"]]["view"] = row["view"]
            stability[entry["cid"]]["scale"] = row["scale"]
            stability[entry["cid"]]["k"] = row["k_found"]

    # Если все лучшие конфигурации оказались из «предприятие-год», берём
    # лучшую объектную отдельно: иначе раздел устойчивости пуст без причины.
    if bootstrap and not stability:
        object_ranked = [entry for entry in ranked if entry["row"]["view"] != "entity_year"]
        for entry in object_ranked[:STABILITY_TOP]:
            row = entry["row"]
            view_data = views[f"{row['view']}|{row['scale']}"]
            labels = partitions[entry["cid"]]
            fits = _bootstrap_fit(view_data, row["method"], row["k_requested"], SEED)
            stability[entry["cid"]] = M.bootstrap_stability(
                fits, len(labels), labels, min(30, bootstrap) if fast else bootstrap,
                SEED + 1)
            stability[entry["cid"]]["method"] = row["method"]
            stability[entry["cid"]]["view"] = row["view"]
            stability[entry["cid"]]["scale"] = row["scale"]
            stability[entry["cid"]]["k"] = row["k_found"]

    # --- согласие и консенсус: отдельно по пространствам объектов ---
    # Разбиения строк «предприятие-год» имеют другую длину (n·T), поэтому их
    # нельзя сравнивать с разбиениями предприятий: ARI между векторами разной
    # длины не определён. Анализ идёт в двух пространствах.
    space_entities = [entry for entry in ranked if entry["row"]["view"] != "entity_year"]
    space_rows = [entry for entry in ranked if entry["row"]["view"] == "entity_year"]

    entity_analysis = _analyze_space(dataset, space_entities, partitions,
                                     labels_of=dataset.entities, cap=24)
    row_analysis = _analyze_space(dataset, space_rows, partitions,
                                  labels_of=_entity_year_labels(dataset), cap=16)

    # --- симметрия ---
    probe_key = "series|zscore"
    if probe_key not in views:
        probe_key = next(iter(views))
    D_probe = views[probe_key].distance
    if D_probe is None:
        D_probe = euclidean(views[probe_key].X)
    probe_partitions = dict(list(entity_analysis["chosen"].items())[:3])
    if len(probe_partitions) < 2:
        probe_partitions = dict(list(row_analysis["chosen"].items())[:3])
    symmetry = M.symmetry_checks(probe_partitions, D=D_probe,
                                 X=views[probe_key].X, seed=SEED,
                                 distance_kind="correlation")

    # --- состав кластеров лучшего разбиения предприятий ---
    composition = {}
    if space_entities:
        best = space_entities[0]
        composition = cluster_composition(dataset, partitions[best["cid"]], best["row"])

    # --- кластеризуемость и связь с выбросами ---
    probe = views[probe_key]
    clusterable = M.clusterability(probe.X, seed=SEED) if probe.X.size else {}
    outlier_flags = None
    if not spec.is_joint:
        flags = []
        for entity in dataset.entities:
            series = dataset.blocks[spec.metrics[0]].loc[entity]
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            flags.append(bool(((series < lo) | (series > hi)).any()))
        outlier_flags = np.asarray(flags)
    outlier_diag = None
    if space_entities:
        outlier_diag = M.outlier_linkage(partitions[space_entities[0]["cid"]], outlier_flags)

    if chart_entry := _choose_chart_entry(space_entities, partitions,
                                          (k_choice or {}).get("best_k")):
        chart_plan = build_chart_plan(dataset, partitions[chart_entry["cid"]],
                                      chart_entry["row"])
    else:
        chart_plan = None

    return {
        "summary": summary,
        "symmetry": symmetry,
        "distance": distance_diagnostics(D_probe),
        "clusterability": clusterable,
        "outlier_linkage": outlier_diag,
        "k_choice": k_choice,
        "chart_plan": chart_plan,
        "table": rows,
        "best": [entry["row"] for entry in space_entities[:10]],
        "best_entity_year": [entry["row"] for entry in space_rows[:10]],
        "stability": stability,
        "agreement_keys": entity_analysis["keys"],
        "agreement": entity_analysis["matrix"].tolist(),
        "agreement_same_k": entity_analysis["same_k"],
        "agreement_duplicates": entity_analysis["duplicates"],
        "consensus": entity_analysis["consensus"],
        "composition": composition,
        "entity_year": {
            "agreement_keys": row_analysis["keys"],
            "agreement": row_analysis["matrix"].tolist(),
            "agreement_same_k": row_analysis["same_k"],
            "agreement_duplicates": row_analysis["duplicates"],
            "consensus": row_analysis["consensus"],
        },
        "partitions": {cid: labels.tolist()
                       for cid, labels in entity_analysis["chosen"].items()},
    }


def _entity_year_labels(dataset: Dataset) -> list[str]:
    """Подписи строк «предприятие-год» в том же порядке, что в ``transforms``."""
    return [f"{entity}/{year}" for entity in dataset.entities for year in dataset.years]


def _canonical_labels(labels: np.ndarray) -> tuple[int, ...]:
    """Канонический вид разбиения: метки заменены номерами по первому появлению.

    Нужен, чтобы найти дубликаты: два метода, давшие одинаковое разбиение с
    точностью до имён кластеров, — это один голос, а не два. Без этого
    дубликаты добавляют вес одной и той же структуре и завышают согласие.
    """
    mapping: dict[int, int] = {}
    out = []
    for value in np.asarray(labels):
        key = int(value)
        if key not in mapping:
            mapping[key] = len(mapping)
        out.append(mapping[key])
    return tuple(out)


def _analyze_space(dataset: Dataset, entries: list[dict],
                   partitions: dict[str, np.ndarray], labels_of: list[str],
                   cap: int) -> dict:
    """Матрица согласия и консенсус для одного пространства объектов.

    Разные представления дают разбиения разной длины (предприятия против
    строк «предприятие-год»), поэтому ансамбль строится только внутри
    пространства: иначе ARI не определён.

    Две вещи, без которых матрица согласия вводит в заблуждение:

    - **дубликаты.** Если пять методов дали одно и то же разбиение, это один
      голос, а не пять. Одинаковые разбиения сворачиваются, в отчёте остаётся
      число свёрнутых;
    - **разные ``k``.** ARI между разбиениями с ``k = 2`` и ``k = 6`` низок по
      построению, и это не разногласие методов. Поэтому отдельно считается
      согласие только внутри групп с одинаковым ``k``.
    """
    chosen_all = {entry["cid"]: partitions[entry["cid"]] for entry in entries}

    # Сворачиваем дубликаты: первый по порядку (лучший по силуэту) остаётся.
    chosen: dict[str, np.ndarray] = {}
    seen: dict[tuple[int, ...], str] = {}
    duplicates: dict[str, str] = {}
    for cid, labels in chosen_all.items():
        key = _canonical_labels(labels)
        if key in seen:
            duplicates[cid] = seen[key]
            continue
        seen[key] = cid
        chosen[cid] = labels
    if len(chosen) > cap:
        chosen = dict(list(chosen.items())[:cap])

    if not chosen:
        return {"chosen": {}, "keys": [], "matrix": np.zeros((0, 0)),
                "consensus": {}, "duplicates": duplicates, "same_k": {}}

    keys, matrix = M.agreement_matrix(chosen, "ari")
    if len(chosen) < 2:
        return {"chosen": chosen, "keys": keys, "matrix": matrix,
                "consensus": {}, "duplicates": duplicates, "same_k": {}}

    C = M.coassociation(list(chosen.values()))
    k_consensus = int(np.median([len(np.unique(v[v != -1])) for v in chosen.values()]))
    k_consensus = max(2, min(k_consensus, len(labels_of) - 1))
    cons_labels = M.consensus_labels(C, k_consensus, seed=SEED)
    agreement_with = {
        cid: M.agreement(cons_labels, labels)["ari"] for cid, labels in chosen.items()
    }
    consensus = {
        "k": k_consensus,
        "pac": round(M.pac(C), 6),
        "mean_ari_with_members": round(float(np.mean(list(agreement_with.values()))), 6),
        "min_ari_with_members": round(float(np.min(list(agreement_with.values()))), 6),
        "labels": {label: int(c) for label, c in zip(labels_of, cons_labels)},
        "agreement_with": agreement_with,
    }
    same_k = _agreement_by_k(keys, matrix)
    return {"chosen": chosen, "keys": keys, "matrix": matrix,
            "consensus": consensus, "duplicates": duplicates, "same_k": same_k}


def _agreement_by_k(keys: list[str], matrix: np.ndarray) -> dict:
    """Согласие внутри групп с одинаковым ``k``.

    Низкий общий ARI частично объясняется тем, что методы выбрали разное
    число кластеров: разбиения с ``k = 2`` и ``k = 6`` не могут совпадать.
    Здесь для каждого ``k`` считается средний ARI только по парам с этим же
    ``k`` — так видно, расходятся ли методы по существу или только по числу
    групп.
    """
    ks = [key.split("|")[3] for key in keys]
    out: dict[str, dict] = {}
    for k in sorted(set(ks)):
        idx = [i for i, value in enumerate(ks) if value == k]
        if len(idx) < 2:
            out[k] = {"pairs": 0, "mean": None, "min": None, "max": None,
                      "members": len(idx)}
            continue
        values = [float(matrix[i, j]) for a, i in enumerate(idx) for j in idx[a + 1:]]
        out[k] = {
            "pairs": len(values),
            "mean": round(float(np.mean(values)), 6),
            "min": round(float(np.min(values)), 6),
            "max": round(float(np.max(values)), 6),
            "members": len(idx),
        }
    return out


def k_consensus(table: pd.DataFrame, min_k: int = 2,
                min_cluster: int = MIN_CLUSTER_SIZE) -> dict:
    """Выбор ``k`` по согласию четырёх критериев, а не по одному силуэту.

    Силуэт и Calinski–Harabasz монотонно убывают с ростом ``k`` на слабо
    разделённых данных: каждый новый кластер уменьшает среднее расстояние
    внутри и почти не меняет межкластерное. Поэтому решение по силуэту
    систематически сдвинуто к ``k = 2``. Здесь для каждой тройки
    «метод × представление × шкала» строится ранжирование ``k`` по четырём
    критериям (силуэт ↑, CH ↑, Davies–Bouldin ↓, Dunn ↑) и берётся ``k`` с
    лучшим средним рангом. Голоса по тройкам показывают, есть ли вообще
    согласие о числе кластеров.

    Фильтр здесь мягче, чем при выборе итогового разбиения: требуется лишь
    невырожденность и ``min_cluster`` объектов в кластере. Порог «10 %
    на кластер» для голосования не годится — он механически отсекает
    большие ``k`` (при ``n = 29`` и ``k = 8`` доля кластера падает ниже
    10 %), и голосование осталось бы без кандидатов.

    Returns
    -------
    dict
        ``votes`` — сколько троек выбрали каждое ``k``;
        ``best_k`` — мода голосов;
        ``mean_rank`` — средний ранг каждого ``k`` по всем тройкам;
        ``criteria_wins`` — сколько раз каждое ``k`` выигрывало по каждому
        критерию отдельно (показывает источник разногласия).
    """
    if table.empty:
        return {"votes": {}, "best_k": None, "mean_rank": {}, "criteria_wins": {},
                "pairs": 0}

    usable = table[(~table["degenerate"].astype(bool))
                   & (table["min_cluster"] >= min_cluster)
                   & (table["noise_share"].fillna(0.0) <= 0.5)]
    if usable.empty:
        return {"votes": {}, "best_k": None, "mean_rank": {}, "criteria_wins": {},
                "pairs": 0}

    votes: dict[int, int] = {}
    criteria_wins: dict[str, dict[int, int]] = {
        "silhouette": {}, "calinski_harabasz": {}, "davies_bouldin": {}, "dunn": {}
    }
    rank_sums: dict[int, list[float]] = {}
    pairs = 0

    for _, group in usable.groupby(["view", "scale", "method"]):
        ks = sorted(int(k) for k in group["k_found"].unique() if int(k) >= min_k)
        if len(ks) < 2:
            continue
        pairs += 1
        ranks: dict[int, list[float]] = {k: [] for k in ks}
        for column, higher_better in (
            ("silhouette", True), ("calinski_harabasz", True),
            ("davies_bouldin", False), ("dunn", True),
        ):
            values = group.dropna(subset=[column])
            if values.empty:
                continue
            best_k = int(values.loc[values[column].idxmax() if higher_better
                                    else values[column].idxmin(), "k_found"])
            criteria_wins[column][best_k] = criteria_wins[column].get(best_k, 0) + 1
            ordered = values[[column, "k_found"]].copy()
            ordered["rank"] = ordered[column].rank(
                ascending=not higher_better, method="average")
            for _, row in ordered.iterrows():
                k = int(row["k_found"])
                if k in ranks:
                    ranks[k].append(float(row["rank"]))
        means = {k: float(np.mean(v)) for k, v in ranks.items() if v}
        if not means:
            continue
        chosen = min(means, key=lambda k: (means[k], k))
        votes[chosen] = votes.get(chosen, 0) + 1
        for k, value in means.items():
            rank_sums.setdefault(k, []).append(value)

    best_k = max(votes, key=lambda k: votes[k]) if votes else None
    return {
        "votes": dict(sorted(votes.items())),
        "best_k": best_k,
        "mean_rank": {k: round(float(np.mean(v)), 3)
                      for k, v in sorted(rank_sums.items())},
        "criteria_wins": {name: dict(sorted(win.items()))
                          for name, win in criteria_wins.items()},
        "pairs": pairs,
    }


def _choose_chart_entry(entries: list[dict], partitions: dict[str, np.ndarray],
                        preferred_k: int | None = None) -> dict | None:
    """Разбиение для построения карт: по числу кластеров, а не по силуэту.

    Силуэт и Calinski–Harabasz на слабо разделённых данных монотонно падают
    с ростом ``k``, поэтому максимум силуэта всегда сдвинут к двум группам, а
    «максимум числа кластеров» — к мелким группам. Для карт нужен третий
    критерий: разбиение с числом кластеров, которое поддержали сами
    критерии выбора ``k`` (``k_choice``), и с самыми крупными группами среди
    вариантов этого ``k``.

    Порядок предпочтений:

    1. ``k_found`` совпадает с ``preferred_k``;
    2. выше уровень пригодности (``balance_tier``: без одиночек → без пар → есть одиночка);
    3. меньше крупнейший кластер (ближе к равномерному);
    4. выше силуэт.
    """
    candidates = [entry for entry in entries if entry["row"].get("chart_ready")]
    if not candidates:
        candidates = [entry for entry in entries if entry["row"].get("ranking_eligible")]
    if not candidates:
        return None

    def sort_key(entry: dict) -> tuple:
        row = entry["row"]
        matches = 1 if (preferred_k and int(row["k_found"]) == int(preferred_k)) else 0
        return (
            matches,
            int(row.get("balance_tier", -1)),
            -float(row.get("largest_cluster_share") or 1.0),
            float(row["silhouette"] or -np.inf),
        )

    return max(candidates, key=sort_key)


def build_chart_plan(dataset: Dataset, labels: np.ndarray, row: dict) -> dict:
    """План контрольных карт по выбранному разбиению.

    Для каждого кластера считается, сколько рядов (предприятий) в нём и
    сколько наблюдений доступно, и решается, какая карта уместна:

    - ``group`` — групповая карта по кластеру (несколько предприятий, одна
      карта на показатель);
    - ``individual`` — индивидуальная карта предприятия (кластер из одного
      объекта: объединять не с кем);
    - ``small`` — групповая карта, но объектов меньше ``CHART_MIN_ENTITIES``;
      её пределы управления опираются на малое число рядов и помечаются как
      предварительные.

    Пропуски в картах не заполняются: точка просто отсутствует, иначе карта
    показывала бы медиану, а не наблюдение.
    """
    labels = np.asarray(labels)
    plans = []
    for cluster in sorted(int(c) for c in set(labels.tolist()) - {-1}):
        idx = np.flatnonzero(labels == cluster)
        members = [dataset.entities[i] for i in idx]
        rows_per_metric = {}
        for metric in dataset.metrics:
            block = dataset.blocks[metric].to_numpy(dtype=float)[idx]
            available = int(np.isfinite(block).sum())
            rows_per_metric[metric] = {
                "entities": len(members),
                "available_points": available,
                "missing_points": int(block.size - available),
            }
        if len(members) == 1:
            kind = "individual"
        elif len(members) < CHART_MIN_ENTITIES:
            kind = "small"
        else:
            kind = "group"
        plans.append({
            "cluster": cluster,
            "size": len(members),
            "kind": kind,
            "members": members,
            "metrics": rows_per_metric,
        })

    noise = [dataset.entities[i] for i in np.flatnonzero(labels == -1)]
    group_sizes = [item["size"] for item in plans]
    return {
        "config": row["config"],
        "k": int(row["k_found"]),
        "balanced": bool(row.get("balanced")),
        "clusters": plans,
        "noise": noise,
        "group_maps": sum(1 for item in plans if item["kind"] == "group"),
        "individual_maps": sum(1 for item in plans if item["kind"] == "individual"),
        "small_maps": sum(1 for item in plans if item["kind"] == "small"),
        "min_size": min(group_sizes) if group_sizes else 0,
        "max_size": max(group_sizes) if group_sizes else 0,
    }


def cluster_composition(dataset: Dataset, labels: np.ndarray, row: dict) -> dict:
    """Состав лучшего разбиения: размеры, профиль, участники.

    Профиль — медиана уровня и разброса по каждому показателю, доля пропусков.
    Для joint-задачи дополнительно указывается достоверность связи ROE/КФУ.
    """
    labels = np.asarray(labels)
    out: dict = {"config": row["config"], "k": int(row["k_found"]), "clusters": []}
    for cluster in sorted(set(int(c) for c in labels if c != -1)):
        idx = np.flatnonzero(labels == cluster)
        members = [dataset.entities[i] for i in idx]
        profile: dict = {"cluster": cluster, "size": int(idx.size), "members": members}
        for metric in dataset.metrics:
            block = dataset.blocks[metric].to_numpy(dtype=float)[idx]
            profile[f"{metric}_median"] = round(float(np.nanmedian(block)), 6)
            profile[f"{metric}_mean"] = round(float(np.nanmean(block)), 6)
            profile[f"{metric}_missing_share"] = round(float(np.isnan(block).mean()), 6)
        out["clusters"].append(profile)
    noise = int((labels == -1).sum())
    if noise:
        out["noise"] = [dataset.entities[i] for i in np.flatnonzero(labels == -1)]
    out["join_confidence"] = dataset.join_confidence
    return out


def run_all(*, bootstrap: int = BOOTSTRAP, fast: bool = False,
            only: tuple[str, ...] | None = None) -> dict:
    """Прогон по всем задачам; возвращает сводный словарь."""
    results = {}
    for spec in DATASETS:
        if only and spec.key not in only:
            continue
        results[spec.key] = run_dataset(spec, bootstrap=bootstrap, fast=fast)
    return results


def results_fingerprint(results: dict) -> str:
    """SHA-256 от отсортированных идентификаторов датасетов и конфигураций."""
    payload = []
    for key in sorted(results):
        table = results[key]["table"]
        payload.append((key, sorted(row["config"] for row in table)))
    digest = hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()
    return digest
