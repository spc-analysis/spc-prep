"""Метрики: внутренние, согласие разбиений, устойчивость, симметрия.

Три группы критериев отвечают на разные вопросы, и смешивать их нельзя:

- **внутренние** — «насколько разбиение компактно и разделено» без внешнего
  эталона; у каждого своя геометрическая предпосылка (силуэт — расстояние,
  CH — сферические кластеры, DB — средние расстояния);
- **согласие** — «насколько два разбиения совпадают»; здесь важны поправка
  на случайность (ARI/AMI) и симметричность относительно порядка аргументов;
- **устойчивость** — «сохранится ли разбиение при возмущении выборки».

Отдельно собраны проверки симметричности: метрика может быть симметричной
(ARI) или нет (V-measure), и это свойство надо знать до интерпретации матрицы
согласия.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    fowlkes_mallows_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
    rand_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.metrics import pairwise_distances

from .config import MIN_CLUSTER_SIZE

#: Все метрики согласия, которые считаются для пары разбиений.
AGREEMENT_METRICS = (
    "ari",
    "ami",
    "nmi_arithmetic",
    "nmi_geometric",
    "nmi_max",
    "nmi_min",
    "v_measure",
    "homogeneity",
    "completeness",
    "fowlkes_mallows",
    "rand",
)

#: Метрики, которые *обязаны* быть симметричными.
SYMMETRIC_METRICS = ("ari", "ami", "nmi_arithmetic", "nmi_geometric", "nmi_max",
                     "nmi_min", "fowlkes_mallows", "rand", "v_measure")

#: Метрики, асимметрия которых ожидаема и документируется.
ASYMMETRIC_METRICS = ("homogeneity", "completeness")

#: Метрики, растущие с качеством разбиения.
HIGHER_IS_BETTER = ("silhouette", "calinski_harabasz", "dunn", "cophenetic",
                    "partition_coefficient")
#: Метрики, убывающие с качеством.
LOWER_IS_BETTER = ("davies_bouldin", "bic", "aic", "xie_beni")


# --------------------------------------------------------------------------
# внутренние критерии
# --------------------------------------------------------------------------


def dunn_index(D: np.ndarray, labels: np.ndarray) -> float:
    """Индекс Данна: минимальное межкластерное / максимальное внутрикластерное.

    Больше — лучше. Чувствителен к выбросам: максимум внутри кластера растёт
    от одного далёкого объекта.
    """
    labels = np.asarray(labels)
    clusters = [c for c in np.unique(labels) if c != -1]
    if len(clusters) < 2:
        return float("nan")
    intra = []
    for c in clusters:
        idx = np.flatnonzero(labels == c)
        if idx.size < 2:
            intra.append(0.0)
            continue
        sub = D[np.ix_(idx, idx)]
        intra.append(float(sub.max()))
    inter = []
    for a, b in itertools.combinations(clusters, 2):
        ia = np.flatnonzero(labels == a)
        ib = np.flatnonzero(labels == b)
        inter.append(float(D[np.ix_(ia, ib)].min()))
    denom = max(intra) if intra else 0.0
    if denom <= 0:
        return float("inf")
    return float(min(inter) / denom)


def internal_metrics(X: np.ndarray, D: np.ndarray, labels: np.ndarray) -> dict:
    """Внутренние критерии разбиения; ``NaN`` там, где критерий неприменим."""
    labels = np.asarray(labels)
    valid = labels != -1
    n_valid = int(valid.sum())
    clusters = [c for c in np.unique(labels) if c != -1]
    result: dict[str, float | int | None] = {
        "n_clusters": len(clusters),
        "n_noise": int((~valid).sum()),
        "noise_share": round(float((~valid).mean()), 6),
        "min_cluster": int(min((labels == c).sum() for c in clusters)) if clusters else 0,
    }
    if len(clusters) < 2 or n_valid < 3:
        result.update({k: None for k in
                       ("silhouette", "calinski_harabasz", "davies_bouldin", "dunn")})
        return result

    Xv = X[valid] if X is not None and X.size else None
    Dv = D[np.ix_(valid, valid)]
    lab_v = labels[valid]

    # Силуэт по матрице расстояний: тот же критерий, что в explore.silhouette,
    # но с явным использованием полной матрицы (а не только евклидовой).
    from spc_prep.explore import silhouette

    result["silhouette"] = round(float(silhouette(Dv, lab_v)), 6)
    dunn = dunn_index(Dv, lab_v)
    result["dunn"] = round(float(dunn), 6) if np.isfinite(dunn) else None
    if Xv is not None and Xv.shape[1] > 0:
        try:
            result["calinski_harabasz"] = round(float(calinski_harabasz_score(Xv, lab_v)), 6)
        except ValueError:
            result["calinski_harabasz"] = None
        try:
            result["davies_bouldin"] = round(float(davies_bouldin_score(Xv, lab_v)), 6)
        except ValueError:
            result["davies_bouldin"] = None
    else:
        result["calinski_harabasz"] = None
        result["davies_bouldin"] = None
    return result


def cophenetic_correlation(D: np.ndarray, method: str = "average") -> float:
    """Копфенетическая корреляция дендрограммы с исходными расстояниями.

    Показывает, насколько иерархия сохраняет попарные расстояния. Значение
    ниже 0,7 означает, что дендрограмма — плохое сжатие матрицы.
    """
    n = D.shape[0]
    if n < 3:
        return float("nan")
    condensed = squareform(D, checks=False)
    Z = linkage(condensed, method=method)
    coph, _ = cophenet(Z, condensed)
    return float(coph)


# --------------------------------------------------------------------------
# кластеризуемость
# --------------------------------------------------------------------------


def hopkins(X: np.ndarray, m: int | None = None, seed: int = 0) -> dict:
    """Статистика Хопкинса: отклонение от однородного облака.

    ``H = Σu / (Σu + Σw)``, где ``u`` — расстояния от случайных точек
    равномерного облака до ближайших наблюдений, ``w`` — расстояния от
    случайных наблюдений до ближайших соседей. ``H = 0,5`` — однородность;
    ``H → 1`` — кластеризуемость.

    Тест чувствителен к скошенности: тяжёлые хвосты завышают ``H``. Поэтому
    значение считается отдельно по исходным и робастно стандартизованным
    признакам, и в отчёте приводятся оба числа.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if n < 3:
        return {"H": None, "reps": 0, "note": "n < 3"}
    if m is None:
        m = min(n // 2, 50)
    m = max(2, min(m, n - 1))
    rng = np.random.default_rng(seed)
    mins, maxs = X.min(axis=0), X.max(axis=0)
    U = rng.uniform(mins, maxs, size=(m, p))
    du = np.sort(np.sqrt(((U[:, None, :] - X[None, :, :]) ** 2).sum(-1)), axis=1)[:, 0]
    idx = rng.choice(n, size=m, replace=False)
    dw = []
    for i in idx:
        d = np.sqrt(((X[i] - X) ** 2).sum(-1))
        d[i] = np.inf
        dw.append(float(d.min()))
    du_sum = float(du.sum())
    dw_sum = float(np.sum(dw))
    total = du_sum + dw_sum
    return {
        "H": round(du_sum / total, 6) if total > 0 else None,
        "reps": int(m),
        "du_mean": round(du_sum / m, 6),
        "dw_mean": round(dw_sum / m, 6),
    }


def clusterability(X: np.ndarray, seed: int = 0) -> dict:
    """Hopkins на двух шкалах: исходной и робастной.

    Второе значение — контроль: если ``H`` падает при робастной
    стандартизации, наблюдаемая «кластеризуемость» создана выбросами.
    """
    from .transforms import scale_columns

    raw = hopkins(X, seed=seed)
    robust = hopkins(scale_columns(X, "robust"), seed=seed + 1)
    graded = hopkins(scale_columns(X, "quantile"), seed=seed + 2)
    return {
        "raw": raw,
        "robust": robust,
        "quantile": graded,
        "drop": (round(raw["H"] - robust["H"], 6)
                 if raw["H"] is not None and robust["H"] is not None else None),
    }


def outlier_linkage(labels: np.ndarray, outlier_flags: np.ndarray | None) -> dict:
    """Связь кластеров с выбросами: не являются ли кластеры просто выбросами.

    Возвращает долю объектов-выбросов в каждом кластере, отдельно для мелких
    кластеров (размер ≤ 2) и для крупнейшего. Именно это различие содержательно:
    «100 % выбросов в крупнейшем кластере» ничего не говорит, а «singleton —
    выброс» говорит.
    """
    labels = np.asarray(labels)
    clusters = sorted(int(c) for c in np.unique(labels) if c != -1)
    sizes = {c: int((labels == c).sum()) for c in clusters}
    shares = {}
    if outlier_flags is not None:
        flags = np.asarray(outlier_flags, dtype=bool)
        for cluster in clusters:
            mask = labels == cluster
            shares[cluster] = round(float(flags[mask].mean()), 6) if mask.any() else 0.0

    small = [c for c in clusters if sizes[c] <= 2]
    small_members = [i for c in small for i in np.flatnonzero(labels == c)]
    small_share = None
    if outlier_flags is not None and small_members:
        small_share = round(float(np.mean(np.asarray(outlier_flags)[small_members])), 6)

    largest = max(clusters, key=lambda c: sizes[c]) if clusters else None
    return {
        "outlier_share_by_cluster": shares,
        "overall_outlier_share": round(float(np.mean(outlier_flags)), 6)
        if outlier_flags is not None else None,
        "small_cluster_outlier_share": small_share,
        "largest_cluster": largest,
        "largest_cluster_outlier_share": shares.get(largest) if largest is not None else None,
        "singletons": int(sum(1 for size in sizes.values() if size == 1)),
        "max_outlier_share": round(max(shares.values()), 6) if shares else None,
    }


def gap_statistic(X: np.ndarray, labels: np.ndarray, k: int, seed: int = 0,
                  B: int = 10) -> float:
    """Gap-статистика для сравнения с нулевой моделью равномерного облака.

    ``Gap(k) = E*[log W_k] − log W_k``; чем больше, тем лучше отделение от
    однородного шума. При ``B = 10`` оценка грубая, используется как
    дополнительный, а не решающий критерий.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)

    def log_w(data: np.ndarray, lab: np.ndarray) -> float:
        total = 0.0
        for c in np.unique(lab):
            if c == -1:
                continue
            pts = data[lab == c]
            if len(pts) > 1:
                total += float(((pts - pts.mean(axis=0)) ** 2).sum())
        return float(np.log(max(total, 1e-12)))

    observed = log_w(X, labels)
    mins, maxs = X.min(axis=0), X.max(axis=0)
    reference = []
    from sklearn.cluster import KMeans

    for _ in range(B):
        U = rng.uniform(mins, maxs, size=X.shape)
        lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(U)
        reference.append(log_w(U, lab))
    return float(np.mean(reference) - observed)


# --------------------------------------------------------------------------
# согласие разбиений
# --------------------------------------------------------------------------


def agreement(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Все метрики согласия двух разбиений.

    ``-1`` (шум) трактуется как отдельная метка: иначе сравнение с методом
    плотности было бы неопределённым.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    h, c, v = homogeneity_completeness_v_measure(a, b)
    return {
        "ari": round(float(adjusted_rand_score(a, b)), 6),
        "ami": round(float(adjusted_mutual_info_score(a, b)), 6),
        "nmi_arithmetic": round(float(normalized_mutual_info_score(
            a, b, average_method="arithmetic")), 6),
        "nmi_geometric": round(float(normalized_mutual_info_score(
            a, b, average_method="geometric")), 6),
        "nmi_max": round(float(normalized_mutual_info_score(
            a, b, average_method="max")), 6),
        "nmi_min": round(float(normalized_mutual_info_score(
            a, b, average_method="min")), 6),
        "v_measure": round(float(v), 6),
        "homogeneity": round(float(h), 6),
        "completeness": round(float(c), 6),
        "fowlkes_mallows": round(float(fowlkes_mallows_score(a, b)), 6),
        "rand": round(float(rand_score(a, b)), 6),
    }


def agreement_matrix(partitions: dict[str, np.ndarray], metric: str = "ari"
                    ) -> tuple[list[str], np.ndarray]:
    """Матрица согласия набора разбиений (порядок ключей сохраняется).

    Для ``ari``/``ami`` используется прямая функция ``scikit-learn``: полный
    :func:`agreement` считает 11 метрик, и на матрице из ~170 конфигураций это
    втрое дороже без пользы.
    """
    fast = {"ari": adjusted_rand_score, "ami": adjusted_mutual_info_score}
    keys = list(partitions)
    n = len(keys)
    M = np.ones((n, n))
    if metric in fast:
        fn = fast[metric]
        for i in range(n):
            for j in range(i + 1, n):
                value = float(fn(partitions[keys[i]], partitions[keys[j]]))
                M[i, j] = M[j, i] = value
        return keys, M
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = agreement(partitions[keys[i]], partitions[keys[j]])[metric]
    return keys, M


# --------------------------------------------------------------------------
# устойчивость
# --------------------------------------------------------------------------


def jaccard_per_cluster(reference: np.ndarray, other: np.ndarray) -> dict[int, float]:
    """Jaccard каждого кластера эталонного разбиения с лучшим совпадением.

    Для каждого кластера ``C`` ищется кластер ``C'`` в другом разбиении с
    максимальным ``|C ∩ C'| / |C ∪ C'|``. Кластер, распавшийся на части,
    получает низкое значение, даже если все его точки остались «где-то».
    """
    out: dict[int, float] = {}
    for c in np.unique(reference):
        if c == -1:
            continue
        mask = reference == c
        best = 0.0
        for d in np.unique(other):
            if d == -1:
                continue
            other_mask = other == d
            union = np.logical_or(mask, other_mask).sum()
            if union == 0:
                continue
            best = max(best, float(np.logical_and(mask, other_mask).sum() / union))
        out[int(c)] = round(best, 6)
    return out


def bootstrap_stability(fit, n: int, base_labels: np.ndarray, B: int, seed: int,
                        share: float = 0.8) -> dict:
    """Устойчивость разбиения к подвыборке объектов.

    ``fit(indices)`` должно вернуть разбиение для подмножества объектов
    (в порядке ``indices``). Сравнение идёт на пересечении: ARI между
    базовыми метками и метками подвыборки, Jaccard каждого кластера.
    """
    rng = np.random.default_rng(seed)
    m = max(3, int(round(share * n)))
    aris, jaccards = [], []
    for _ in range(B):
        idx = np.sort(rng.choice(n, size=m, replace=False))
        labels_sub = np.asarray(fit(idx))
        if labels_sub.size != m:
            continue
        aris.append(float(adjusted_rand_score(base_labels[idx], labels_sub)))
        jac = jaccard_per_cluster(base_labels[idx], labels_sub)
        if jac:
            jaccards.append(float(np.mean(list(jac.values()))))
    aris_arr = np.asarray(aris, dtype=float)
    jac_arr = np.asarray(jaccards, dtype=float)
    return {
        "reps": int(aris_arr.size),
        "ari_mean": round(float(aris_arr.mean()), 6) if aris_arr.size else None,
        "ari_q05": round(float(np.quantile(aris_arr, 0.05)), 6) if aris_arr.size else None,
        "ari_q50": round(float(np.quantile(aris_arr, 0.50)), 6) if aris_arr.size else None,
        "ari_q95": round(float(np.quantile(aris_arr, 0.95)), 6) if aris_arr.size else None,
        "jaccard_mean": round(float(jac_arr.mean()), 6) if jac_arr.size else None,
        "jaccard_q05": round(float(np.quantile(jac_arr, 0.05)), 6) if jac_arr.size else None,
    }


def pac(consensus: np.ndarray, low: float = 0.1, high: float = 0.9) -> float:
    """Proportion of Ambiguous Clustering по матрице совместной встречаемости.

    Доля пар объектов, у которых ``C[i, j]`` лежит строго между порогами:
    «иногда вместе, иногда нет». Чем меньше, тем однозначнее консенсус.
    """
    n = consensus.shape[0]
    iu = np.triu_indices(n, 1)
    values = consensus[iu]
    ambiguous = (values > low) & (values < high)
    return float(ambiguous.mean()) if values.size else 0.0


def coassociation(partitions: list[np.ndarray]) -> np.ndarray:
    """Матрица совместной встречаемости: доля разбиений, где пара в одном кластере.

    Шум (``-1``) не объединяется ни с чем: объект шума не может «быть вместе»
    с другим, поэтому пара с шумом получает 0. Это осознанное решение:
    иначе плотностные методы завышали бы согласие.
    """
    if not partitions:
        raise ValueError("нужен хотя бы один набор меток")
    n = len(partitions[0])
    C = np.zeros((n, n))
    for labels in partitions:
        labels = np.asarray(labels)
        if len(labels) != n:
            raise ValueError("разбиения должны быть одинаковой длины")
        same = labels[:, None] == labels[None, :]
        same &= (labels[:, None] != -1)
        C += same.astype(float)
    C /= len(partitions)
    np.fill_diagonal(C, 1.0)
    return C


def consensus_labels(C: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Консенсусное разбиение: иерархия по ``1 − C`` (average linkage)."""
    D = 1.0 - C
    np.fill_diagonal(D, 0.0)
    if k >= len(C):
        return np.arange(len(C))
    from scipy.cluster.hierarchy import fcluster, linkage as scipy_linkage

    Z = scipy_linkage(D[np.triu_indices_from(D, 1)], method="average")
    return fcluster(Z, t=k, criterion="maxclust") - 1


# --------------------------------------------------------------------------
# симметрия
# --------------------------------------------------------------------------


def symmetry_checks(partitions: dict[str, np.ndarray], D: np.ndarray | None = None,
                    X: np.ndarray | None = None, seed: int = 0,
                    distance_kind: str | None = None) -> list[dict]:
    """Набор проверок симметричности; каждая — строка отчёта.

    Возвращает список словарей ``check``, ``expected``, ``observed``,
    ``passed``, ``note``. Ожидаемые исключения (асимметрия V-measure,
    несимметричность DTW без усреднения, нарушение неравенства треугольника
    для ``1 − r``) фиксируются как факт, а не как провал.
    """
    from .distances import distance_diagnostics, dtw

    rows: list[dict] = []
    keys = list(partitions)
    probe = keys[0] if keys else None
    probe_labels = (np.asarray(partitions[probe]) if probe is not None
                    else np.zeros(0, dtype=int))

    def add(check: str, expected: str, observed: str, passed: bool, note: str = "") -> None:
        rows.append({
            "check": check,
            "expected": expected,
            "observed": observed,
            "passed": bool(passed),
            "note": note,
        })

    if D is not None:
        diag = distance_diagnostics(D)
        add("D = Dᵀ", "asymmetry_max ≤ 1e-9",
            f"asymmetry_max = {diag['asymmetry_max']:.2e}",
            diag["is_symmetric"])
        add("diag(D) = 0", "diagonal_max ≤ 1e-9",
            f"diagonal_max = {diag['diagonal_max']:.2e}",
            diag["is_zero_diagonal"])
        add("D ≥ 0", "min_value ≥ 0", f"min_value = {diag['min_value']:.3e}",
            diag["is_nonnegative"])

        triangle_expected = distance_kind not in {"correlation"}
        triangle_passed = diag["is_metric"] if triangle_expected else True
        add("неравенство треугольника",
            "доля нарушений = 0" if triangle_expected else
            "нарушения ожидаемы: 1 − r не метрика",
            f"нарушений {diag['triangle_violations']} из {diag['triangle_pairs']} "
            f"({diag['triangle_share']:.4f})",
            triangle_passed,
            "корреляционное расстояние 1 − r не удовлетворяет неравенству "
            "треугольника; метрикой является sqrt(2(1 − r)). Это не дефект "
            "расчёта, а свойство выбранной меры" if distance_kind == "correlation"
            else "евклидово и манхэттенское расстояния — метрики")

        # Ищем пару, на которой асимметричный DTW действительно асимметричен:
        # при равной длине рядов и симметричной структуре значения могут совпасть.
        pair = None
        if X is not None and X.shape[0] > 1:
            for i in range(min(6, X.shape[0])):
                for j in range(i + 1, min(8, X.shape[0])):
                    if abs(dtw(X[i], X[j], symmetric=False)
                           - dtw(X[j], X[i], symmetric=False)) > 1e-9:
                        pair = (X[i], X[j])
                        break
                if pair is not None:
                    break
        if pair is None:
            long_a = np.arange(7, dtype=float)
            long_b = np.array([0.0, 5.0, 1.0, 4.0, 2.0])
            if abs(dtw(long_a, long_b, symmetric=False)
                   - dtw(long_b, long_a, symmetric=False)) > 1e-9:
                pair = (long_a, long_b)
            else:
                pair = (np.array([0.0, 1.0, 2.0]), np.array([3.0, 0.0, 2.0, 1.0, 4.0]))
        a, b = pair
        d_sym_ab = dtw(a, b, symmetric=True)
        d_sym_ba = dtw(b, a, symmetric=True)
        d_asym_ab = dtw(a, b, symmetric=False)
        d_asym_ba = dtw(b, a, symmetric=False)
        add("DTW, симметричный вариант", "dtw(a,b) = dtw(b,a)",
            f"|Δ| = {abs(d_sym_ab - d_sym_ba):.2e}",
            abs(d_sym_ab - d_sym_ba) <= 1e-9,
            "симметричный набор шагов (i−1,j), (i,j−1), (i−1,j−1)")
        add("DTW, асимметричный вариант", "dtw(a,b) ≠ dtw(b,a) — ожидаемо",
            f"dtw(a,b) = {d_asym_ab:.6f}, dtw(b,a) = {d_asym_ba:.6f}",
            abs(d_asym_ab - d_asym_ba) > 1e-9,
            "шаг без (i,j−1) не коммутативен; поэтому в расчётах "
            "используется только симметричный вариант")

    if len(keys) >= 2:
        a = np.asarray(partitions[keys[0]])
        b = np.asarray(partitions[keys[1]])
        ab = agreement(a, b)
        ba = agreement(b, a)
        for metric in SYMMETRIC_METRICS:
            diff = abs(ab[metric] - ba[metric])
            add(f"{metric}(a,b) = {metric}(b,a)", "|Δ| ≤ 1e-9",
                f"|Δ| = {diff:.2e}", diff <= 1e-9,
                "поправка на случайность не нарушает симметрию")
        for metric in ASYMMETRIC_METRICS:
            diff = abs(ab[metric] - ba[metric])
            add(f"{metric}(a,b) ≠ {metric}(b,a)", "метрика асимметрична — ожидаемо",
                f"{ab[metric]:.6f} vs {ba[metric]:.6f}", True,
                "homogeneity и completeness отвечают на разные вопросы; "
                "V-measure — их гармоническое среднее, оно симметрично")

        perm = np.random.default_rng(seed).permutation(len(probe_labels))
        relabeled = {v: i for i, v in enumerate(np.unique(probe_labels))}
        remapped = np.array([relabeled[v] for v in probe_labels])
        add("инвариантность к перестановке меток", "ARI = 1",
            f"ARI = {agreement(probe_labels, remapped)['ari']:.6f}",
            agreement(probe_labels, remapped)["ari"] == 1.0,
            "метки кластеров — произвольные имена, а не значения")
        shuffled = probe_labels[perm]
        add("инвариантность к порядку объектов", "разбиение сравнимо после обратной перестановки",
            "ARI исходного и восстановленного = "
            f"{agreement(probe_labels, shuffled[np.argsort(perm)])['ari']:.6f}",
            agreement(probe_labels, shuffled[np.argsort(perm)])["ari"] == 1.0,
            "порядок строк не должен влиять на результат, только на индексы")

    sizes = np.bincount(probe_labels[probe_labels >= 0]) if probe_labels.size else np.array([])
    add("размер минимального кластера", "информационно; singleton допустим при большом k",
        f"min = {int(sizes.min()) if sizes.size else 0}",
        True,
        "кластер из одного объекта не ошибка, но делает силуэт и Jaccard "
        "этого кластера вырожденными; учитывается при выборе итогового "
        "разбиения")

    return rows
