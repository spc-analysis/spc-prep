"""Представления данных, шкалы и сводные признаки.

Модуль превращает :class:`~spc_prep.clustering.datasets.Dataset` в матрицу
признаков одного из представлений:

``series``
    Траектория предприятия: годы как признаки (``T`` столбцов на показатель).
``compact``
    Сводные признаки траектории: уровень, разброс, тренд, минимум, максимум,
    автокорреляция, доля пропусков.
``compact_pca``
    Те же признаки после PCA: контроль мультиколлинеарности; число компонент
    выбирается по накопленной дисперсии.
``entity_year``
    Строки «предприятие-год»: значение, задержка, профиль предприятия.
``shape``
    Матрица расстояний между траекториями; признаки не нужны.

Все преобразования детерминированы и не меняют исходные данные: пропуски
заполняются медианой столбца (или предприятия), шкалы считаются по столбцам.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtri

from .datasets import Dataset

#: Порог накопленной дисперсии для ``compact_pca``.
PCA_VARIANCE = 0.85

#: Минимальное число наблюдений для оценки тренда и AR(1).
MIN_POINTS_TREND = 4


@dataclass
class ViewData:
    """Матрица признаков одного представления.

    Attributes
    ----------
    X:
        ``m × p`` — объекты × признаки; ``NaN`` уже заполнены.
    names:
        Имена признаков.
    labels:
        Идентификаторы объектов (предприятие или ``предприятие/год``).
    view:
        Имя представления.
    scale:
        Имя шкалы; для ``shape`` — ``"none"``.
    distance:
        ``m × m`` матрица расстояний для ``shape``; иначе ``None``.
    meta:
        Диагностика: число заполненных пропусков, доля, размерность PCA.
    """

    X: np.ndarray
    names: list[str]
    labels: list[str]
    view: str
    scale: str
    distance: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.X.shape[0])

    @property
    def p(self) -> int:
        return int(self.X.shape[1])


# --------------------------------------------------------------------------
# заполнение пропусков
# --------------------------------------------------------------------------


def fill_with_median(X: np.ndarray) -> tuple[np.ndarray, int]:
    """Заменить ``NaN`` медианой столбца; вернуть матрицу и число замен."""
    out = np.array(X, dtype=float, copy=True)
    n_missing = int(np.isnan(out).sum())
    for j in range(out.shape[1]):
        col = out[:, j]
        mask = np.isnan(col)
        if not mask.any():
            continue
        valid = col[~mask]
        fill = float(np.median(valid)) if valid.size else 0.0
        col[mask] = fill
        out[:, j] = col
    return out, n_missing


def fill_rows_with_entity_median(
    frame: pd.DataFrame, entity_index: pd.Series
) -> tuple[np.ndarray, int]:
    """Заполнить пропуски медианой предприятия; вернуть матрицу и число замен.

    ``frame`` — длинная таблица с колонкой ``value`` и индексом-ссылкой
    ``entity_index`` той же длины.
    """
    values = frame["value"].to_numpy(dtype=float)
    entities = entity_index.to_numpy()
    out = values.copy()
    n_missing = 0
    for entity in pd.unique(entities):
        mask = (entities == entity) & np.isnan(out)
        if not mask.any():
            continue
        valid = values[(entities == entity) & ~np.isnan(values)]
        fill = float(np.median(valid)) if valid.size else 0.0
        out[mask] = fill
        n_missing += int(mask.sum())
    return out, n_missing


# --------------------------------------------------------------------------
# шкалы
# --------------------------------------------------------------------------


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    den = np.where(np.abs(den) > 1e-12, den, 1.0)
    return num / den


def scale_columns(X: np.ndarray, method: str) -> np.ndarray:
    """Масштабировать столбцы матрицы.

    Parameters
    ----------
    X:
        ``m × p`` без ``NaN``.
    method:
        ``zscore`` — среднее/стандартное отклонение;
        ``robust`` — медиана/межквартильный размах;
        ``winsor`` — винзоризация 1–99 % и z-оценки;
        ``quantile`` — ранги, преобразованные в нормальные оценки.
    """
    X = np.asarray(X, dtype=float)
    if method == "zscore":
        center = X.mean(axis=0)
        spread = X.std(axis=0, ddof=1)
        return _safe_div(X - center, spread)
    if method == "robust":
        center = np.median(X, axis=0)
        q1 = np.quantile(X, 0.25, axis=0)
        q3 = np.quantile(X, 0.75, axis=0)
        spread = q3 - q1
        spread = np.where(np.abs(spread) > 1e-12, spread, X.std(axis=0, ddof=1))
        return _safe_div(X - center, spread)
    if method == "winsor":
        lo = np.quantile(X, 0.01, axis=0)
        hi = np.quantile(X, 0.99, axis=0)
        clipped = np.clip(X, lo, hi)
        center = clipped.mean(axis=0)
        spread = clipped.std(axis=0, ddof=1)
        return _safe_div(clipped - center, spread)
    if method == "quantile":
        m = X.shape[0]
        out = np.empty_like(X)
        for j in range(X.shape[1]):
            ranks = pd.Series(X[:, j]).rank(method="average").to_numpy()
            # (r − 0.5) / m keeps values inside (0, 1) → finite normal scores.
            out[:, j] = ndtri((ranks - 0.5) / m)
        return out
    raise ValueError(f"неизвестная шкала: {method}")


# --------------------------------------------------------------------------
# сводные признаки
# --------------------------------------------------------------------------


def _slope(values: np.ndarray) -> float:
    """Наклон линейного тренда по доступным точкам."""
    idx = np.flatnonzero(~np.isnan(values))
    if idx.size < MIN_POINTS_TREND:
        return float("nan")
    y = values[idx]
    x = idx.astype(float)
    return float(np.polyfit(x, y, 1)[0])


def _ar1(values: np.ndarray) -> float:
    """Автокорреляция первого порядка по доступным парам."""
    pairs = []
    for t in range(1, len(values)):
        if not (np.isnan(values[t]) or np.isnan(values[t - 1])):
            pairs.append((values[t - 1], values[t]))
    if len(pairs) < 3:
        return float("nan")
    arr = np.asarray(pairs, dtype=float)
    a, b = arr[:, 0], arr[:, 1]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def compact_features(dataset: Dataset) -> tuple[np.ndarray, list[str], list[str]]:
    """Сводные признаки предприятия по каждому показателю.

    На показатель: медиана (уровень), среднее, стандартное отклонение,
    коэффициент вариации, наклон тренда, минимум, максимум, AR(1) и доля
    пропусков. Признаки с ``NaN`` (мало точек) заполняются медианой столбца
    на уровне :func:`fill_with_median`.
    """
    rows: list[dict[str, float]] = []
    for entity in dataset.entities:
        row: dict[str, float] = {}
        for metric in dataset.metrics:
            values = dataset.blocks[metric].loc[entity].to_numpy(dtype=float)
            valid = values[~np.isnan(values)]
            level = float(np.median(valid)) if valid.size else float("nan")
            mean = float(np.mean(valid)) if valid.size else float("nan")
            std = float(np.std(valid, ddof=1)) if valid.size > 1 else float("nan")
            cv = std / abs(level) if valid.size > 1 and abs(level) > 1e-12 else float("nan")
            row[f"{metric}_level"] = level
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_cv"] = cv
            row[f"{metric}_slope"] = _slope(values)
            row[f"{metric}_min"] = float(np.min(valid)) if valid.size else float("nan")
            row[f"{metric}_max"] = float(np.max(valid)) if valid.size else float("nan")
            row[f"{metric}_ar1"] = _ar1(values)
            row[f"{metric}_missing_share"] = float(np.isnan(values).mean())
        rows.append(row)
    names = list(rows[0].keys())
    X = np.array([[r[name] for name in names] for r in rows], dtype=float)
    return X, names, list(dataset.entities)


def reduce_pca(X: np.ndarray, names: list[str], variance: float = PCA_VARIANCE
               ) -> tuple[np.ndarray, list[str], dict]:
    """PCA по корреляционной матрице с сохранением ``variance`` дисперсии.

    Возвращает счёты, имена компонент и диагностику. Знаки компонент
    фиксируются так, чтобы максимальная по модулю нагрузка была положительной:
    иначе разбиение зависит от знака собственного вектора.
    """
    from spc_prep.explore import pca

    standardized = scale_columns(X, "zscore")
    _evals, ratio, scores, _loadings = pca(standardized)
    cumulative = np.cumsum(ratio)
    m = int(np.searchsorted(cumulative, variance) + 1)
    m = max(1, min(m, X.shape[1], max(1, X.shape[0] - 1)))
    scores = scores[:, :m]
    comp_names = [f"PC{i + 1}" for i in range(m)]
    meta = {
        "n_components": m,
        "explained": [round(float(r), 6) for r in ratio[:m]],
        "cumulative": round(float(cumulative[m - 1]), 6),
    }
    return scores, comp_names, meta


# --------------------------------------------------------------------------
# представления
# --------------------------------------------------------------------------


def build_view(dataset: Dataset, view: str, scale: str) -> ViewData:
    """Собрать матрицу признаков для пары «представление × шкала»."""
    if view == "series":
        raw = dataset.series_matrix()
        filled, n_missing = fill_with_median(raw)
        X = scale_columns(filled, scale)
        return ViewData(
            X=X,
            names=dataset.series_columns(),
            labels=list(dataset.entities),
            view=view,
            scale=scale,
            meta={
                "n_objects": dataset.n,
                "n_features": len(dataset.series_columns()),
                "imputed_cells": n_missing,
                "imputed_share": round(n_missing / raw.size, 6) if raw.size else 0.0,
            },
        )

    if view in {"compact", "compact_pca"}:
        raw, names, labels = compact_features(dataset)
        filled, n_missing = fill_with_median(raw)
        meta = {
            "n_objects": len(labels),
            "n_features_raw": len(names),
            "imputed_cells": n_missing,
            "imputed_share": round(n_missing / raw.size, 6) if raw.size else 0.0,
        }
        if view == "compact_pca":
            filled, names, pca_meta = reduce_pca(filled, names)
            meta.update(pca_meta)
        X = scale_columns(filled, scale)
        return ViewData(X=X, names=names, labels=labels, view=view, scale=scale, meta=meta)

    if view == "entity_year":
        frame = entity_year_features(dataset)
        raw = frame[frame.columns.difference(["entity_id", "year"])].to_numpy(dtype=float)
        filled, n_missing = fill_with_median(raw)
        X = scale_columns(filled, scale)
        labels = [f"{e}/{y}" for e, y in zip(frame["entity_id"], frame["year"])]
        return ViewData(
            X=X,
            names=list(frame.columns.difference(["entity_id", "year"])),
            labels=labels,
            view=view,
            scale=scale,
            meta={
                "n_objects": len(labels),
                "n_features": raw.shape[1],
                "imputed_cells": n_missing,
                "imputed_share": round(n_missing / raw.size, 6) if raw.size else 0.0,
            },
        )

    if view == "shape":
        from .distances import shape_distance

        D = shape_distance(dataset, metric="correlation")
        return ViewData(
            X=np.empty((dataset.n, 0)),
            names=[],
            labels=list(dataset.entities),
            view=view,
            scale="none",
            distance=D,
            meta={"n_objects": dataset.n, "n_features": 0, "distance": "correlation"},
        )

    raise ValueError(f"неизвестное представление: {view}")


def entity_year_features(dataset: Dataset) -> pd.DataFrame:
    """Признаки строки «предприятие-год».

    Значение показателя, его задержка, профиль предприятия (медиана и
    стандартное отклонение его ряда), z-оценка внутри предприятия и номер года.
    Строки, где все показатели отсутствуют, отбрасываются.
    """
    frame = dataset.entity_year()
    for metric in dataset.metrics:
        wide = dataset.blocks[metric]
        median = wide.median(axis=1)
        std = wide.std(axis=1, ddof=1)
        frame[f"{metric}_entity_median"] = frame["entity_id"].map(median)
        frame[f"{metric}_entity_std"] = frame["entity_id"].map(std)
        frame[f"{metric}_entity_z"] = (
            frame[metric] - frame[f"{metric}_entity_median"]
        ) / frame[f"{metric}_entity_std"].replace(0, np.nan)
        lag = []
        for _, row in frame.iterrows():
            series = wide.loc[row["entity_id"]]
            year = int(row["year"])
            position = wide.columns.get_loc(year)
            lag.append(series.iloc[position - 1] if position > 0 else np.nan)
        frame[f"{metric}_lag1"] = lag
    frame["year_index"] = frame["year"].astype(int) - min(dataset.years)
    frame["year_index"] = frame["year_index"] / max(1, len(dataset.years) - 1)

    metric_cols = list(dataset.metrics)
    all_missing = frame[metric_cols].isna().all(axis=1)
    return frame.loc[~all_missing].reset_index(drop=True)
