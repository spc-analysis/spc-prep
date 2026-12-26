"""Разведочный анализ: кластеризация лет по набору показателей.

Библиотечная часть эксперимента ``experiments/year-clustering``: процедуры
отбора фазы I (базы для оценки ``mu`` и ``sigma``) и валидация разбиения,
без CLI и отчётов.

Ограничение задачи — **целостность вектора года**: все значения одного года
образуют один объект, значения между строками не перемещаются.

Гипотеза A — PCA + иерархическая кластеризация Ward:

1. стандартизация столбцов;
2. PCA с сохранением ≥ ``VAR_TARGET`` дисперсии;
3. Ward.D2 в пространстве главных компонент;
4. ``K`` ∈ ``K_RANGE`` по максимуму силуэта; контроль — критерий Кайзера.

Гипотеза B — отбор признаков без подгонки + K-Means / Ward. Отбор идёт до
кластеризации по трём правилам, ни одно из которых не использует результат
кластеризации:

1. вариабельность: ``CV = s/|x̄| ≥ CV_MIN`` и доля нулей ≤ ``ZERO_MAX``;
2. мультиколлинеарность: при ``|r| > CORR_MAX`` внутри группы коррелированных
   столбцов остаётся «центральный» представитель — с наибольшей суммой ``|r|``
   к остальным столбцам группы;
3. ограничение размерности: не более ``MAX_FEATURES`` столбцов при ``n``
   наблюдениях (при ``p/n > 1`` расстояния концентрируются).

Валидация разбиения
-------------------
- перестановочный тест — независимая перестановка значений внутри столбцов;
- нулевая модель с сохраняемой ковариационной структурой;
- нулевая модель с нулевыми внедиагональными элементами;
- устойчивость к шуму и бутстрапу (``ARI``);
- чувствительность к сетке порогов ``CV_MIN``/``CORR_MAX``;
- leave-one-out.

Источник: ``experiments/year-clustering`` (журнал и отчёт — там же).
"""

from __future__ import annotations

import itertools

import numpy as np

VAR_TARGET = 0.85  # A: накопленная доля дисперсии PCA
CV_MIN = 0.10  # B, правило 1: минимальный коэффициент вариации
ZERO_MAX = 0.90  # B, правило 1: максимальная доля нулей
CORR_MAX = 0.85  # B, правило 2: порог |r| для группы коллинеарности
MAX_FEATURES = 8  # B, правило 3: k ≤ 8 при n = 10
K_RANGE = (2, 3, 4)  # кандидаты K (силуэт определён при K < n)
NOISE_SIGMA = 0.10  # устойчивость: σ шума = 0,10 · s столбца
ARI_OK = 0.80  # порог согласия разбиений

__all__ = [
    "ARI_OK",
    "CORR_MAX",
    "CV_MIN",
    "K_RANGE",
    "MAX_FEATURES",
    "NOISE_SIGMA",
    "VAR_TARGET",
    "ZERO_MAX",
    "adjusted_rand",
    "best_k",
    "cut",
    "dist_matrix",
    "kmeans",
    "leave_one_out",
    "null_covariance_test",
    "null_diagonal_test",
    "pca",
    "permutation_test",
    "run_A",
    "run_B",
    "select_columns",
    "sensitivity_sweep",
    "silhouette",
    "silhouette_per_point",
    "stability_test",
    "strip_all",
    "validate_sweep_best",
    "verdict",
    "ward_labels",
    "ward_merges",
    "zscore",
]

def dist_matrix(X: np.ndarray) -> np.ndarray:
    """Матрица евклидовых расстояний между строками X."""
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    return np.sqrt(np.maximum(d2, 0.0))


def silhouette_per_point(D: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Поточечный силуэт: s(t) = (b − a) / max{a, b}.

    a — среднее расстояние от t до остальных точек своего кластера,
    b — минимальное среднее расстояние до точек другого кластера.
    """
    labs = np.unique(labels)
    n = len(labels)
    s = np.zeros(n)
    if labs.size < 2 or labs.size >= n:
        return s
    for i in range(n):
        own = labels == labels[i]
        own[i] = False
        if not own.any():
            continue
        a = D[i, own].mean()
        b = min(D[i, labels == k].mean() for k in labs if k != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return s


def silhouette(D: np.ndarray, labels: np.ndarray) -> float:
    """Средний силуэт (Rousseeuw, 1987)."""
    s = silhouette_per_point(D, labels)
    return float(s.mean()) if len(s) else float("nan")


def ward_merges(D: np.ndarray) -> list[dict]:
    """Агломеративный Ward по матрице расстояний.

    Квадраты расстояний обновляются по формуле Ланса—Уильямса
        d²(ij,l) = (n_i+n_j)/w · d²(i,l) + n_l/w · d²(j,l) − n_l/w · d²(i,j),
        w = n_i + n_j + n_l,
    высота слияния — h = sqrt(d²), то есть евклидово расстояние между центрами.
    """
    n = D.shape[0]
    d2 = D**2
    members = {i: [i] for i in range(n)}
    sizes = {i: 1 for i in range(n)}
    active = list(range(n))
    merges: list[dict] = []
    while len(active) > 1:
        d2ij, a, b = min(
            ((d2[i, j], i, j) for i, j in itertools.combinations(active, 2)),
            key=lambda t: t[0],
        )
        merges.append({"step": len(merges) + 1, "left": members[a], "right": members[b],
                       "height": float(np.sqrt(max(d2ij, 0.0))),
                       "size": sizes[a] + sizes[b]})
        na, nb = sizes[a], sizes[b]
        for l in active:
            if l in (a, b):
                continue
            nl = sizes[l]
            w = na + nb + nl
            updated = (na + nb) / w * d2[a, l] + nl / w * d2[b, l] - nl / w * d2ij
            d2[a, l] = d2[l, a] = updated
        sizes[a] = na + nb
        members[a] = members[a] + members[b]
        active.remove(b)
        del members[b], sizes[b]
    return merges


def cut(merges: list[dict], n: int, k: int) -> np.ndarray:
    """Метки K кластеров: выполняются первые n − k слияний."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for m in merges[: n - k]:
        parent[find(m["right"][0])] = find(m["left"][0])
    roots = sorted({find(i) for i in range(n)})
    idx = {r: c for c, r in enumerate(roots)}
    return np.array([idx[find(i)] for i in range(n)])


def ward_labels(D: np.ndarray, k: int) -> np.ndarray:
    """Метки Ward для K кластеров по матрице расстояний D."""
    return cut(ward_merges(D), D.shape[0], k)


def kmeans(Z: np.ndarray, k: int, seed: int, n_init: int = 50) -> np.ndarray:
    """K-Means++ с n_init независимыми запусками; возвращает лучшие метки."""
    rng = np.random.default_rng(seed)
    best_labels, best_inertia = None, np.inf
    for _ in range(n_init):
        centers = [Z[rng.integers(len(Z))]]
        for _ in range(1, k):
            d2 = np.min(((Z[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
            centers.append(Z[rng.choice(len(Z), p=d2 / d2.sum())] if d2.sum() > 0
                           else Z[rng.integers(len(Z))])
        C = np.array(centers)
        labels = None
        for _ in range(100):
            new = ((Z[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
            if labels is not None and np.array_equal(new, labels):
                break
            labels = new
            for c in range(k):
                if (labels == c).any():
                    C[c] = Z[labels == c].mean(0)
        inertia = float(((Z - C[labels]) ** 2).sum())
        if inertia < best_inertia - 1e-12:
            best_inertia, best_labels = inertia, labels.copy()
    return best_labels


def pca(Xs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PCA по корреляционной матрице (вход стандартизован).

    Возвращает (λ, доля дисперсии, счёты, нагрузки). Знаки нагрузок выбраны
    так, чтобы максимальный по модулю элемент столбца был положителен.
    """
    evals, evecs = np.linalg.eigh(np.cov(Xs, rowvar=False))
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    for c in range(evecs.shape[1]):
        if evecs[np.argmax(np.abs(evecs[:, c])), c] < 0:
            evecs[:, c] *= -1
    return evals, evals / evals.sum(), Xs @ evecs, evecs


def zscore(X: np.ndarray) -> np.ndarray:
    """Столбцовые z-оценки; постоянные столбцы дают нули, а не NaN."""
    s = X.std(0, ddof=1)
    s = np.where(s > 0, s, 1.0)
    return (X - X.mean(0)) / s


def select_columns(X: np.ndarray, names: list[str],
                   cv_min: float = CV_MIN, corr_max: float = CORR_MAX,
                   max_features: int = MAX_FEATURES) -> dict:
    """Отбор признаков гипотезы B по трём правилам (см. docstring модуля).

    Пороги — параметры, а не жёстко зашитые константы: так проверяется
    чувствительность результата к их выбору (``sensitivity_sweep``).
    """
    p = X.shape[1]
    s = X.std(0, ddof=1)
    mean = X.mean(0)
    safe = np.where(np.abs(mean) > 1e-12, np.abs(mean), np.nan)
    cv = s / safe  # NaN там, где среднее ровно 0 — столбец отбрасывается
    zeros = (X == 0).mean(0)
    ok_var = np.isfinite(cv) & (s > 0) & (cv >= cv_min) & (zeros <= ZERO_MAX)

    # правило 2: группы коллинеарности |r| > corr_max
    absR = np.abs(np.nan_to_num(np.corrcoef(X, rowvar=False)))
    np.fill_diagonal(absR, 0.0)
    kept = list(np.where(ok_var)[0])
    groups: list[list[int]] = []
    remaining = list(kept)
    while remaining:
        i = remaining[0]
        # столбец i входит в группу всегда: иначе при отсутствии корреляций
        # группа пуста и цикл не продвигается
        grp = [i] + [j for j in remaining if j != i and absR[i, j] > corr_max]
        groups.append(grp)
        remaining = [j for j in remaining if j not in grp]
    centrality = absR.sum(1)  # сумма |r| к остальным столбцам
    reps = [max(g, key=lambda i: centrality[i]) for g in groups]
    dropped = sorted(set(kept) - set(reps))

    # правило 3: k ≤ max_features
    if len(reps) > max_features:
        reps = sorted(sorted(reps, key=lambda i: -centrality[i])[:max_features])

    mask = np.zeros(p, bool)
    mask[reps] = True
    return {
        "mask": mask,
        "selected": [names[i] for i in reps],
        "passed_variance": [names[i] for i in kept],
        "failed_variance": [names[i] for i in np.where(~ok_var)[0]],
        "corr_groups": [[names[i] for i in g] for g in groups if len(g) > 1],
        "dropped_collinear": [names[i] for i in dropped],
        "cv": cv,
        "zeros": zeros,
        "std": s,
        "centrality": centrality,
    }


def best_k(D: np.ndarray, labels_of) -> tuple[int, float, list[dict]]:
    """K с максимальным силуэтом и таблица кандидатов."""
    table, best_kk, best_s = [], None, -np.inf
    for k in K_RANGE:
        lab = labels_of(k)
        sc = silhouette(D, lab)
        table.append({"k": k, "silhouette": sc, "labels": lab.tolist()})
        if sc > best_s:
            best_kk, best_s = k, float(sc)
    return best_kk, best_s, table


def run_A(Xraw: np.ndarray) -> dict:
    """Процедура A: z-оценки → PCA (≥85 %) → Ward → K по силуэту."""
    Xs = zscore(Xraw)
    evals, ratio, scores, loadings = pca(Xs)
    m = int(np.searchsorted(np.cumsum(ratio), VAR_TARGET) + 1)
    Z = scores[:, :m]
    D = dist_matrix(Z)
    k, sc, table = best_k(D, lambda kk: ward_labels(D, kk))
    labels = np.array(table[[t["k"] for t in table].index(k)]["labels"])
    return {"space": Z, "D": D, "k": k, "silhouette": sc, "table": table,
            "labels": labels, "dim": m, "evals": evals, "ratio": ratio,
            "loadings": loadings, "n_comp_kaiser": int((evals > 1.0).sum())}


def run_B(Xraw: np.ndarray, names: list[str], method: str,
          fixed_idx: np.ndarray | None = None, cv_min: float = CV_MIN,
          corr_max: float = CORR_MAX, max_features: int = MAX_FEATURES) -> dict:
    """Процедура B: отбор → z-оценки → K-Means или Ward → K по силуэту.

    ``fixed_idx`` — ручное подмножество столбцов (тогда отбор не выполняется).
    """
    if fixed_idx is None:
        sel = select_columns(Xraw, names, cv_min, corr_max, max_features)
        idx = np.where(sel["mask"])[0]
    else:
        sel = None
        idx = np.asarray(fixed_idx)
    Z = zscore(Xraw[:, idx])
    D = dist_matrix(Z)
    if method == "kmeans":
        k, sc, table = best_k(D, lambda kk: kmeans(Z, kk, 0))
    else:
        k, sc, table = best_k(D, lambda kk: ward_labels(D, kk))
    labels = np.array(table[[t["k"] for t in table].index(k)]["labels"])
    return {"space": Z, "D": D, "k": k, "silhouette": sc, "table": table,
            "labels": labels, "dim": int(len(idx)), "selection": sel, "idx": idx}


def adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    """Индекс скорректированного Рэнда (Hubert & Arabie, 1985)."""
    n = len(a)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    M = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(M, (ai, bi), 1)

    def comb(m: float) -> float:
        return m * (m - 1) / 2

    sij = comb(M).sum()
    sa, sb = comb(M.sum(1)).sum(), comb(M.sum(0)).sum()
    expected = sa * sb / comb(n)
    max_index = (sa + sb) / 2
    if max_index == expected:
        return 1.0
    return float((sij - expected) / (max_index - expected))


def permutation_test(Xraw: np.ndarray, runner, observed: float, B: int,
                     seed: int) -> dict:
    """Перестановочный тест: независимая перестановка значений внутри столбцов.

    Нулевая гипотеза — значение коэффициента не связано с годом. На каждой
    итерации процедура (с отбором признаков в B) выполняется заново.
    """
    rng = np.random.default_rng(seed)
    n, p = Xraw.shape
    null = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=(n, p))
        null[b] = runner(np.take_along_axis(Xraw, idx, axis=0))["silhouette"]
    return {
        "reps": int(B),
        "observed": float(observed),
        "p_value": float((np.count_nonzero(null >= observed - 1e-12) + 1) / (B + 1)),
        "null_mean": float(null.mean()),
        "null_q50": float(np.quantile(null, 0.50)),
        "null_q95": float(np.quantile(null, 0.95)),
        "null_q99": float(np.quantile(null, 0.99)),
        "values": null,
    }


def null_covariance_test(Xraw: np.ndarray, runner, observed: float, B: int,
                         seed: int, standardize: bool = True) -> dict:
    """Нулевая ковариационная модель: N(μ̂, Σ̂), процедура выполняется заново.

    Σ̂ — выборочная ковариационная матрица (после стандартизации — корреляционная
    матрица исходных данных). Порог q95 — силуэт, который та же процедура даёт
    на данных без структуры, но с той же корреляционной геометрией.
    """
    rng = np.random.default_rng(seed)
    base = zscore(Xraw) if standardize else Xraw
    n, p = base.shape
    mu = base.mean(0)
    Sigma = np.cov(base, rowvar=False) + 1e-10 * np.eye(p)
    L = np.linalg.cholesky(Sigma)
    vals = np.empty(B)
    for b in range(B):
        S = mu + rng.standard_normal((n, p)) @ L.T
        vals[b] = runner(S)["silhouette"]
    return {
        "reps": int(B),
        "observed": float(observed),
        "null_mean": float(vals.mean()),
        "null_q50": float(np.quantile(vals, 0.50)),
        "null_q95": float(np.quantile(vals, 0.95)),
        "share_at_or_above_observed": float(np.mean(vals >= observed - 1e-12)),
        "values": vals,
    }


def null_diagonal_test(Xraw: np.ndarray, runner, observed: float, B: int,
                       seed: int) -> dict:
    """Диагональная нулевая модель: столбцы независимы, разбросы сохранены.

    В отличие от нулевой ковариационной модели здесь обнуляются все
    корреляции: каждая выборка — матрица ``n × p`` из независимых
    N(0, s_c²) по столбцам. Модель проверяет более сильное утверждение:
    «структура отсутствует не только поверх корреляций, но и внутри самого
    корреляционного профиля». Если силуэт ниже квантиля обеих нулевых
    моделей, вывод об отсутствии структуры не зависит от вида нулевой модели.
    """
    rng = np.random.default_rng(seed)
    s = Xraw.std(0, ddof=1)
    s = np.where(s > 0, s, 1.0)
    mu = Xraw.mean(0)
    n, p = Xraw.shape
    vals = np.empty(B)
    for b in range(B):
        S = mu + rng.standard_normal((n, p)) * s[None, :]
        vals[b] = runner(S)["silhouette"]
    return {
        "reps": int(B),
        "observed": float(observed),
        "null_mean": float(vals.mean()),
        "null_q50": float(np.quantile(vals, 0.50)),
        "null_q95": float(np.quantile(vals, 0.95)),
        "share_at_or_above_observed": float(np.mean(vals >= observed - 1e-12)),
        "values": vals,
    }


def stability_test(Xraw: np.ndarray, runner, base_labels: np.ndarray, B: int,
                   seed: int, mode: str = "noise") -> dict:
    """Устойчивость разбиения при возмущении данных.

    ``mode = "noise"`` — к каждому значению добавлен независимый гауссов шум
    σ = NOISE_SIGMA · s столбца; вектор года остаётся целым.
    ``mode = "bootstrap"`` — столбцы выбираются с возвращением (34 из 34), то
    есть имитируется другая выгрузка коэффициентов: набор и порядок столбцов
    меняются, отбор признаков и кластеризация выполняются заново.
    """
    rng = np.random.default_rng(seed)
    s = Xraw.std(0, ddof=1)
    s = np.where(s > 0, s, 1.0)
    aris = np.empty(B)
    ks = np.empty(B, int)
    for b in range(B):
        if mode == "noise":
            Xn = Xraw + rng.standard_normal(Xraw.shape) * (NOISE_SIGMA * s)[None, :]
        else:
            Xn = Xraw[:, rng.integers(0, Xraw.shape[1], size=Xraw.shape[1])]
        r = runner(Xn)
        aris[b] = adjusted_rand(base_labels, r["labels"])
        ks[b] = r["k"]
    return {
        "mode": mode,
        "reps": int(B),
        "noise_sigma": NOISE_SIGMA if mode == "noise" else None,
        "ari_mean": float(aris.mean()),
        "ari_q05": float(np.quantile(aris, 0.05)),
        "ari_q50": float(np.quantile(aris, 0.50)),
        "ari_q95": float(np.quantile(aris, 0.95)),
        "ari_threshold": ARI_OK,
        "share_ari_above_threshold": float(np.mean(aris > ARI_OK)),
        "k_mode": int(np.bincount(ks).argmax()),
        "share_k_eq_mode": float(np.mean(ks == int(np.bincount(ks).argmax()))),
        "values": aris,
    }


def sensitivity_sweep(Xraw: np.ndarray, names: list[str],
                      corr_grid: tuple[float, ...] = (0.70, 0.80, 0.85, 0.90),
                      k_grid: tuple[int, ...] = (4, 6, 8, 10)) -> list[dict]:
    """Чувствительность гипотезы B к порогам отбора.

    Перебираются порог |r| и ограничение k; для каждой пары выполняется вся
    процедура B (отбор → z-оценки → Ward → K по силуэту). Если силуэт и выбор K
    меняются вместе с порогами, результат определяется порогами, а не данными.
    """
    out = []
    for corr in corr_grid:
        for kmax in k_grid:
            r = run_B(Xraw, names, "ward", None, CV_MIN, corr, kmax)
            out.append({"corr_max": float(corr), "max_features": int(kmax),
                        "n_selected": int(r["dim"]),
                        "selected": list(r["selection"]["selected"]),
                        "k": int(r["k"]), "silhouette": float(r["silhouette"])})
    return out


def strip_all(d: dict, keys=("values",)) -> dict:
    """Словарь без массивов значений (для JSON)."""
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in d.items() if k not in keys}


def validate_sweep_best(Xraw: np.ndarray, names: list[str], years: np.ndarray,
                        sweep: list[dict], perm: int, nnull: int, boot: int,
                        seed: int) -> dict:
    """Проверка лучшей по силуэту конфигурации из сетки порогов.

    Сетка порогов — это 16 неявных сравнений: максимум силуэта по сетке
    завышен по построению. Поэтому $p$-значение умножается на число
    конфигураций (поправка Бонферрони), а нулевые модели строятся заново для
    выбранной конфигурации: отбор признаков с этими порогами повторяется на
    каждой синтетической выборке.
    """
    best = max(sweep, key=lambda r: r["silhouette"])
    corr, kmax = best["corr_max"], best["max_features"]

    def runner(Xr: np.ndarray) -> dict:
        return run_B(Xr, names, "ward", None, CV_MIN, corr, kmax)

    base = runner(Xraw)
    p_perm = permutation_test(Xraw, runner, best["silhouette"], perm, seed + 61)
    null = null_covariance_test(Xraw, runner, best["silhouette"], nnull, seed + 62)
    diag = null_diagonal_test(Xraw, runner, best["silhouette"], nnull, seed + 63)
    stab = stability_test(Xraw, runner, base["labels"], boot, seed + 64, "noise")
    m = len(sweep)
    return {
        "config": {"corr_max": corr, "max_features": kmax,
                   "n_selected": len(best["selected"]), "selected": best["selected"]},
        "k": int(best["k"]), "silhouette": float(best["silhouette"]),
        "labels": {str(int(y)): int(c) for y, c in zip(years, base["labels"])},
        "comparisons": int(m),
        "permutation_test": strip_all(p_perm),
        "p_value_bonferroni": float(min(1.0, p_perm["p_value"] * m)),
        "null_covariance_model": strip_all(null),
        "null_diagonal_model": strip_all(diag),
        "stability_noise": strip_all(stab),
    }


def leave_one_out(Xraw: np.ndarray, years: np.ndarray, runner) -> list[dict]:
    """Leave-one-out: процедура на 9 годах без одного года.

    Показывает, насколько выбор ``K`` и уровень силуэта зависят от одного
    наблюдения. Метки кластеров при разных ``n`` несравнимы, поэтому
    сравниваются только ``K`` и силуэт.
    """
    out = []
    for i in range(Xraw.shape[0]):
        keep = np.arange(Xraw.shape[0]) != i
        r = runner(Xraw[keep])
        sizes = np.bincount(r["labels"]).tolist()
        out.append({"year_dropped": int(years[i]), "k": int(r["k"]),
                    "silhouette": float(r["silhouette"]), "cluster_sizes": sizes})
    return out


def verdict(perm: dict, null: dict, diag: dict, stab: dict, sil: float) -> str:
    """Вердикт по трём условиям; формулировка — с числами.

    Условия проверяются по более строгой из двух нулевых моделей: силуэт должен
    превышать квантиль и ковариационной, и диагональной модели.
    """
    q95 = max(null["null_q95"], diag["null_q95"])
    ok_p = perm["p_value"] < 0.05
    ok_null = sil > q95
    ok_stab = stab["share_ari_above_threshold"] >= ARI_OK
    head = "подтверждена" if (ok_p and ok_null and ok_stab) else "не подтверждена"
    tail = (
        f"p_perm = {perm['p_value']:.4f} ({'значимо' if ok_p else 'не значимо'}); "
        f"силуэт {sil:.3f} против q95 нулевых моделей {q95:.3f} "
        f"({'выше' if ok_null else 'ниже'}); доля запусков с ARI > 0,8 — "
        f"{stab['share_ari_above_threshold']:.3f} "
        f"({'устойчиво' if ok_stab else 'неустойчиво'})"
    )
    return f"{head}; {tail}"

