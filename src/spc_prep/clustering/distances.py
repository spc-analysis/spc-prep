"""Матрицы расстояний и проверки их математических свойств.

Модуль даёт три вещи:

1. **Расстояния** между объектами: евклидово, манхэттенское, косинусное,
   корреляционное, DTW (симметричный вариант) и Gower для смешанных шкал.
2. **Свойства матрицы** — :func:`distance_diagnostics` проверяет симметрию,
   нулевую диагональ, неотрицательность, неравенство треугольника и
   согласованность с метрикой (для ``shape``).
3. **DTW**: реализован явно, потому что классическая формула с шагом
   ``(i−1, j), (i, j−1), (i−1, j−1)`` симметрична только при усреднении
   прямого и обратного проходов; асимметричный вариант нужен для проверки.

Симметрия — не косметика: иерархическая кластеризация и силуэт ожидают
``D[i, j] = D[j, i]``. Если расстояние несимметрично, разбиение зависит от
порядка объектов, и это надо фиксировать, а не сглаживать.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import pairwise_distances

from .datasets import Dataset

#: Допуск для проверок симметрии и диагонали.
TOL = 1e-9


def euclidean(X: np.ndarray) -> np.ndarray:
    return pairwise_distances(X, metric="euclidean")


def manhattan(X: np.ndarray) -> np.ndarray:
    return pairwise_distances(X, metric="manhattan")


def cosine(X: np.ndarray) -> np.ndarray:
    return pairwise_distances(X, metric="cosine")


def correlation(X: np.ndarray) -> np.ndarray:
    """Расстояние ``1 − r`` по строкам; постоянная строка даёт ``1``."""
    if X.shape[1] < 2:
        return np.zeros((X.shape[0], X.shape[0]))
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.corrcoef(X)
    R = np.nan_to_num(R, nan=0.0)
    D = 1.0 - R
    np.fill_diagonal(D, 0.0)
    return np.clip(D, 0.0, 2.0)


def gower(X: np.ndarray, is_binary: np.ndarray | None = None) -> np.ndarray:
    """Gower-расстояние для смешанных признаков.

    Числовые признаки нормируются на размах, бинарные сравниваются как есть.
    Признаки с нулевым размахом исключаются из среднего.
    """
    X = np.asarray(X, dtype=float)
    m, p = X.shape
    if is_binary is None:
        is_binary = np.zeros(p, dtype=bool)
    ranges = X.max(axis=0) - X.min(axis=0)
    scales = np.where(ranges > 1e-12, ranges, np.nan)
    D = np.zeros((m, m))
    counts = np.zeros((m, m))
    for j in range(p):
        col = X[:, j]
        diff = np.abs(col[:, None] - col[None, :])
        if is_binary[j]:
            contrib = diff
        else:
            if np.isnan(scales[j]):
                continue
            contrib = diff / scales[j]
        D += contrib
        counts += 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        D = np.where(counts > 0, D / counts, 0.0)
    np.fill_diagonal(D, 0.0)
    return D


def _dtw_forward(a: np.ndarray, b: np.ndarray, asymmetric: bool = False) -> float:
    """DTW; ``asymmetric`` ограничивает шаги ``(i−1, j)`` и ``(i−1, j−1)``.

    Симметричный набор шагов ``{(i−1,j), (i,j−1), (i−1,j−1)}`` даёт
    ``dtw(a, b) = dtw(b, a)`` автоматически: транспонирование оптимального
    пути — допустимый путь для обратной пары. Асимметричный набор (без
    ``(i, j−1)``) такого свойства не имеет и нужен только для демонстрации.
    """
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = (a[i - 1] - b[j - 1]) ** 2
            if asymmetric:
                D[i, j] = cost + min(D[i - 1, j], D[i - 1, j - 1])
            else:
                D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(np.sqrt(D[n, m]))


def dtw(a: np.ndarray, b: np.ndarray, symmetric: bool = True) -> float:
    """Динамическое искажение времени между двумя рядами.

    ``symmetric=True`` — симметричный набор шагов, свойство
    ``dtw(a, b) == dtw(b, a)`` выполняется по построению.
    ``symmetric=False`` — асимметричный набор шагов; значение зависит от
    порядка аргументов, поэтому в расчётах не используется.
    """
    return _dtw_forward(np.asarray(a, float), np.asarray(b, float),
                        asymmetric=not symmetric)


def dtw_matrix(X: np.ndarray, symmetric: bool = True) -> np.ndarray:
    """Матрица DTW по строкам ``X``."""
    m = X.shape[0]
    D = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            value = dtw(X[i], X[j], symmetric=symmetric)
            D[i, j] = D[j, i] = value
    return D


def shape_distance(dataset: Dataset, metric: str = "correlation") -> np.ndarray:
    """Расстояние между траекториями предприятий.

    Траектория — значения одного показателя по годам. Пропуски заполняются
    медианой года, чтобы корреляция была определена; число замен
    фиксируется вызывающей стороной через ``transforms``.
    """
    from .transforms import fill_with_median

    parts = []
    for metric_name in dataset.metrics:
        raw = dataset.blocks[metric_name].to_numpy(dtype=float)
        filled, _ = fill_with_median(raw)
        parts.append(filled)
    X = np.hstack(parts)
    if metric == "correlation":
        return correlation(X)
    if metric == "euclidean":
        return euclidean(X)
    if metric == "manhattan":
        return manhattan(X)
    if metric == "cosine":
        return cosine(X)
    if metric == "dtw":
        return dtw_matrix(X)
    raise ValueError(f"неизвестная метрика формы: {metric}")


def distance_diagnostics(D: np.ndarray) -> dict:
    """Проверить свойства матрицы расстояний.

    Returns
    -------
    dict
        ``symmetric`` — максимальное отклонение ``|D − Dᵀ|``;
        ``diagonal_max`` — максимальное ``|D[i, i]|``;
        ``min_value`` — минимум (должен быть ≥ 0);
        ``triangle_violations`` — доля троек с ``D[i,j] > D[i,k] + D[k,j]``;
        ``triangle_max_excess`` — максимальное превышение;
        ``degenerate`` — есть ли нули вне диагонали (совпадающие объекты).
    """
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    asymmetry = float(np.max(np.abs(D - D.T))) if n else 0.0
    diagonal = float(np.max(np.abs(np.diag(D)))) if n else 0.0
    finite = np.isfinite(D)
    min_value = float(np.min(D[finite])) if finite.any() else float("nan")

    violations = 0
    total = 0
    max_excess = 0.0
    if n >= 3:
        for i in range(n):
            for j in range(i + 1, n):
                # D[i, k] + D[k, j] для всех k; при симметричной матрице
                # это D[i, :] + D[j, :].
                via = D[i, :] + D[j, :]
                excess = D[i, j] - via
                # exclude the trivial k == i and k == j
                excess = np.delete(excess, [i, j])
                total += excess.size
                count = int((excess > TOL).sum())
                violations += count
                if count:
                    max_excess = max(max_excess, float(excess.max()))
    off_diag = D[~np.eye(n, dtype=bool)] if n else np.array([])
    return {
        "n": n,
        "asymmetry_max": asymmetry,
        "is_symmetric": bool(asymmetry <= TOL),
        "diagonal_max": diagonal,
        "is_zero_diagonal": bool(diagonal <= TOL),
        "min_value": min_value,
        "is_nonnegative": bool(min_value >= -TOL),
        "triangle_violations": violations,
        "triangle_pairs": total,
        "triangle_share": (violations / total) if total else 0.0,
        "triangle_max_excess": max_excess,
        "is_metric": bool(violations == 0 and asymmetry <= TOL and diagonal <= TOL),
        "min_off_diagonal": float(np.min(off_diag)) if off_diag.size else None,
    }
