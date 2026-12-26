"""Методы кластеризации: единый интерфейс и собственные реализации.

Обёртки приводят все методы к сигнатуре ``fit(X, D, k, seed) -> labels``:

- ``labels`` — целочисленный массив длины ``n``; ``-1`` означает шум
  (DBSCAN/HDBSCAN); для нечёткого c-means возвращается жёсткое разбиение по
  максимальной степени принадлежности;
- методы, которым нужно ``k``, получают его извне (сетка перебирается
  вызывающей стороной); методы плотности определяют число кластеров сами.

Реализации K-Means, Ward, силуэта и ARI уже есть в
:mod:`spc_prep.explore`; здесь они не дублируются. Собственными сделаны
только PAM и нечёткий c-means: в ``scikit-learn`` их нет, а внешние пакеты
(``scikit-learn-extra``, ``scikit-fuzzy``) не поддерживают Python 3.14 либо
не нужны ради 40 строк кода.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import pairwise_distances

from .config import METHODS
from .distances import correlation, euclidean

#: Плотностные методы возвращают ``-1`` для шума.
NOISE_LABEL = -1


def pam(D: np.ndarray, k: int, seed: int = 0, n_init: int = 10) -> np.ndarray:
    """k-медоиды (PAM, алгоритм BUILD + SWAP) по матрице расстояний.

    Медоид — реальный объект, поэтому метод устойчивее K-Means к выбросам:
    центр не «уплывает» в пустую область. Сложность ``O(n² k)`` на итерацию,
    что при ``n ≤ 38`` несущественно.
    """
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    if k >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    best_labels, best_cost = None, np.inf
    for _ in range(max(1, n_init)):
        # BUILD: первый медоид — с минимальной суммарной стоимостью, далее жадно.
        first = int(np.argmin(D.sum(axis=1)))
        medoids = [first]
        nearest = D[first].copy()
        while len(medoids) < k:
            gains = np.maximum(nearest[None, :] - D, 0.0).sum(axis=1)
            gains[medoids] = -np.inf
            candidate = int(np.argmax(gains))
            if not np.isfinite(gains[candidate]):
                candidate = int(rng.choice([i for i in range(n) if i not in medoids]))
            medoids.append(candidate)
            nearest = np.minimum(nearest, D[candidate])

        for _ in range(100):
            labels = np.argmin(D[:, medoids], axis=1)
            new_medoids = []
            for c in range(k):
                members = np.flatnonzero(labels == c)
                if members.size == 0:
                    new_medoids.append(medoids[c])
                    continue
                sub = D[np.ix_(members, members)]
                new_medoids.append(int(members[int(np.argmin(sub.sum(axis=1)))]))
            if new_medoids == medoids:
                break
            medoids = new_medoids
        labels = np.argmin(D[:, medoids], axis=1)
        medoid_array = np.asarray(medoids, dtype=int)
        cost = float(D[np.arange(n), medoid_array[labels]].sum())
        if cost < best_cost - 1e-12:
            best_cost, best_labels = cost, labels.copy()
    return best_labels


def fuzzy_cmeans(X: np.ndarray, k: int, seed: int = 0, m: float = 2.0,
                 n_init: int = 5, max_iter: int = 100, tol: float = 1e-4
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Нечёткий c-means: возвращает жёсткие метки и матрицу принадлежностей.

    Минимизируется ``J = Σ_i Σ_c u_{ic}^m ‖x_i − v_c‖²`` при ``Σ_c u_{ic} = 1``.
    ``m = 2`` — стандартная «нечёткость»; при ``m → 1`` метод вырождается в
    K-Means. Степени принадлежности показывают, насколько объект пограничный.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if k >= n:
        U = np.zeros((n, k))
        U[np.arange(n), np.arange(n)] = 1.0
        return np.argmin(U, axis=1), U
    rng = np.random.default_rng(seed)
    best_U, best_J = None, np.inf
    x_sq = (X ** 2).sum(axis=1)[:, None]
    for _ in range(max(1, n_init)):
        U = rng.random((n, k))
        U /= U.sum(axis=1, keepdims=True)
        dist2 = np.zeros((n, k))
        for _ in range(max_iter):
            Um = U ** m
            centers = (Um.T @ X) / np.maximum(Um.sum(axis=0)[:, None], 1e-12)
            # ‖x − v‖² без вызова pairwise_distances: заметно дешевле
            # на тысячах коротких итераций.
            dist2 = np.maximum(
                x_sq - 2.0 * X @ centers.T + (centers ** 2).sum(axis=1)[None, :],
                1e-12,
            )
            inv = dist2 ** (-1.0 / (m - 1.0))
            U_new = inv / inv.sum(axis=1, keepdims=True)
            if np.max(np.abs(U_new - U)) < tol:
                U = U_new
                break
            U = U_new
        J = float((U ** m * dist2).sum())
        if J < best_J:
            best_J, best_U = J, U.copy()
    return np.argmax(best_U, axis=1), best_U


def _gmm(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Gaussian Mixture с диагональной ковариацией.

    Диагональ, а не полная матрица: при ``n ≤ 38`` и ``p`` до 20 полная
    ковариация переобучается (число параметров ``O(p²)`` на компоненту).
    """
    model = GaussianMixture(
        n_components=k,
        covariance_type="diag",
        n_init=5,
        random_state=seed,
        reg_covar=1e-6,
    )
    return model.fit_predict(X)


def _spectral(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Спектральная кластеризация на kNN-графе.

    kNN-граф, а не полный RBF: при тяжёлых хвостах полный граф соединяет всё
    со всем, и спектр вырождается.
    """
    n = X.shape[0]
    neighbors = max(2, min(n - 1, int(np.sqrt(n)) + 1))
    model = SpectralClustering(
        n_clusters=k,
        affinity="nearest_neighbors",
        n_neighbors=neighbors,
        assign_labels="kmeans",
        random_state=seed,
    )
    return model.fit_predict(X)


def _spectral_from_distance(D: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Спектральная кластеризация по готовой матрице расстояний.

    Расстояния переводятся в сходства гауссовым ядром с шириной по медиане
    ненулевых расстояний: это единственный масштабно-свободный выбор без
    подбора параметра.
    """
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    off = D[~np.eye(n, dtype=bool)]
    positive = off[off > 0]
    sigma = float(np.median(positive)) if positive.size else 1.0
    S = np.exp(-(D ** 2) / (2.0 * sigma ** 2))
    np.fill_diagonal(S, 1.0)
    model = SpectralClustering(
        n_clusters=k,
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=seed,
    )
    return model.fit_predict(S)


def _dbscan(D: np.ndarray, k: int) -> np.ndarray:
    """DBSCAN с ``eps`` по k-му расстоянию (правило «колена»).

    ``eps`` берётся как квантиль 90 % k-х соседских расстояний: единственный
    параметр плотности выводится из данных, а не подбирается вручную.
    """
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    min_samples = max(2, min(5, n // 5))
    kth = np.sort(D, axis=1)[:, min(min_samples, n - 1)]
    eps = float(np.quantile(kth, 0.9))
    if eps <= 0:
        eps = float(np.median(kth[kth > 0])) if np.any(kth > 0) else 1.0
    return DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed").fit_predict(D)


def _hdbscan(D: np.ndarray, k: int) -> np.ndarray:
    """HDBSCAN по матрице расстояний; ``min_cluster_size`` — доля от n."""
    n = D.shape[0]
    min_cluster_size = max(2, min(8, n // 5))
    return HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric="precomputed",
        copy=True,
    ).fit_predict(D)


def fit_method(name: str, X: np.ndarray | None, D: np.ndarray | None, k: int,
               seed: int = 0, n_init: int = 10) -> np.ndarray:
    """Единая точка вызова метода.

    Parameters
    ----------
    name:
        Имя метода из :data:`spc_prep.clustering.config.METHODS`.
    X:
        Матрица признаков; ``None`` для методов, работающих только с ``D``.
    D:
        Матрица расстояний; вычисляется из ``X``, если не передана.
    k:
        Число кластеров (игнорируется плотностными методами).
    seed:
        Зерно для стохастических методов.
    """
    if name not in METHODS:
        raise ValueError(f"неизвестный метод: {name}")
    if name in {"kmeans", "gmm", "fuzzy"} and (X is None or X.size == 0):
        raise ValueError(f"{name}: нужна матрица признаков, а передана только матрица расстояний")

    if D is None:
        D = euclidean(X) if X is not None else None

    if name == "kmeans":
        return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(X)
    if name == "pam":
        n = D.shape[0]
        effective = n_init if n <= 150 else max(1, min(3, n_init))
        return pam(D, k, seed=seed, n_init=effective)
    if name in {"ward", "average", "complete", "single"}:
        from scipy.cluster.hierarchy import fcluster, linkage as scipy_linkage

        Z = scipy_linkage(D[np.triu_indices_from(D, 1)], method=name)
        return fcluster(Z, t=k, criterion="maxclust") - 1
    if name == "gmm":
        return _gmm(X, k, seed)
    if name == "dbscan":
        return _dbscan(D, k)
    if name == "hdbscan":
        return _hdbscan(D, k)
    if name == "spectral":
        if X is not None and X.shape[1] > 0:
            return _spectral(X, k, seed)
        return _spectral_from_distance(D, k, seed)
    if name == "fuzzy":
        n = X.shape[0]
        effective = n_init if n <= 150 else max(1, min(2, n_init))
        labels, _U = fuzzy_cmeans(X, k, seed=seed, n_init=effective,
                                  max_iter=100 if n > 150 else 150)
        return labels
    raise AssertionError(name)


def method_supports_view(name: str, view: str) -> bool:
    """Может ли метод работать с данным представлением."""
    if view == "shape":
        from .config import DISTANCE_METHODS

        return name in DISTANCE_METHODS
    return True


def hierarchical_cut(matrix: np.ndarray, k: int, *, method: str = "ward",
                     distance: bool = False) -> tuple[np.ndarray, float, np.ndarray]:
    """Разрезать иерархию на ``k`` кластеров и вернуть высоту разреза.

    В отличие от ``criterion="maxclust"`` разрез берётся по середине между
    двумя соседними высотами слияния. Это даёт ту же разметку, но позволяет
    нарисовать линию разреза и объяснить, куда именно попадает граница: если
    соседние высоты далеко друг от друга, разрез устойчив, если близко —
    число групп почти неразличимо.

    Parameters
    ----------
    matrix:
        Наблюдения (``m × p``) или квадратная матрица расстояний.
    distance:
        ``True``, если передана матрица расстояний. Ward требует евклидова
        расстояния, поэтому для корреляционного используйте ``average``.

    Returns
    -------
    tuple
        Метки (с нуля), высота разреза, матрица слияний ``Z``.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    values = np.asarray(matrix, dtype=float)
    if distance:
        condensed = squareform(values, checks=False)
        Z = linkage(condensed, method=method)
    else:
        Z = linkage(values, method=method)
    heights = np.sort(Z[:, 2])
    # После m слияний остаётся n − m кластеров, поэтому ровно k кластеров
    # даёт разрез между m = n − k слияниями: heights[m−1] < t < heights[m].
    lower = len(heights) - k
    if lower < 0:
        cut = float(heights[0]) * 0.5
    elif lower + 1 >= len(heights):
        cut = float(heights[-1]) * 1.05
    else:
        cut = float((heights[lower] + heights[lower + 1]) / 2.0)
    return fcluster(Z, t=cut, criterion="distance") - 1, cut, Z


def distance_for(X: np.ndarray) -> np.ndarray:
    """Расстояние, согласованное с методом по умолчанию (евклидово)."""
    return euclidean(X)


def shape_matrix(X: np.ndarray) -> np.ndarray:
    """Корреляционное расстояние — используется в тестах симметрии."""
    return correlation(X)
