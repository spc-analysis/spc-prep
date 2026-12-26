"""Загрузка панели и сборка матриц для кластеризации.

Единая точка чтения подготовленных таблиц: одиночные задачи читают
``data/panel/<sector>_<metric>.csv``, joint-задачи — ``panel_long.csv``.
Пропуски берутся из ``value_effective`` (``NaN`` там, где значение помечено
как отсутствующее), исходные значения не пересчитываются.

Все матрицы имеют вид «строка = предприятие, столбец = год»; для joint-задачи
блоки ROE и КФУ склеиваются по столбцам, поэтому траектория предприятия —
20 чисел (10 лет × 2 показателя).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import DATA_DIR, JOIN_CONFIDENCE, DatasetSpec

#: Колонки, которые обязаны быть в подготовленной таблице.
_REQUIRED = ("entity_id", "year", "value_effective")


@dataclass
class Dataset:
    """Задача кластеризации в готовом к расчёту виде.

    Attributes
    ----------
    spec:
        Описание задачи.
    entities:
        Идентификаторы предприятий в порядке строк матрицы.
    years:
        Годы в порядке столбцов.
    blocks:
        ``{metric: DataFrame(n × T)}``; ``NaN`` — отсутствующее значение.
    excluded:
        Предприятия, не вошедшие в joint-задачу (есть только один показатель).
    join_confidence:
        Для joint-задачи — достоверность связи ROE и КФУ.
    """

    spec: DatasetSpec
    entities: list[str]
    years: list[int]
    blocks: dict[str, pd.DataFrame]
    excluded: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return self.spec.key

    @property
    def title(self) -> str:
        return self.spec.title

    @property
    def n(self) -> int:
        return len(self.entities)

    @property
    def metrics(self) -> tuple[str, ...]:
        return self.spec.metrics

    @property
    def join_confidence(self) -> str | None:
        return JOIN_CONFIDENCE.get(self.key) if self.spec.is_joint else None

    @property
    def missing_cells(self) -> int:
        return int(sum(int(b.isna().to_numpy().sum()) for b in self.blocks.values()))

    @property
    def missing_share(self) -> float:
        total = self.n * len(self.years) * len(self.metrics)
        return self.missing_cells / total if total else 0.0

    def series_matrix(self) -> np.ndarray:
        """Матрица ``n × (T · |metrics|)``: блоки показателей по столбцам."""
        parts = [self.blocks[m].to_numpy(dtype=float) for m in self.metrics]
        return np.hstack(parts)

    def series_columns(self) -> list[str]:
        """Имена столбцов ``series_matrix``: ``roe_2015``, ``kfu_2015``, …."""
        return [f"{m}_{y}" for m in self.metrics for y in self.years]

    def entity_year(self) -> pd.DataFrame:
        """Длинная таблица «предприятие-год» с колонками показателей."""
        rows = []
        for entity in self.entities:
            for year in self.years:
                row = {"entity_id": entity, "year": year}
                for metric in self.metrics:
                    row[metric] = self.blocks[metric].loc[entity, year]
                rows.append(row)
        return pd.DataFrame(rows)

    def metric_matrix(self, metric: str) -> pd.DataFrame:
        return self.blocks[metric]


def _read_single(spec: DatasetSpec) -> pd.DataFrame:
    path = DATA_DIR / spec.source_file
    if not path.is_file():
        raise FileNotFoundError(
            f"нет файла {path}; скопируйте *_clean.csv из processed/ в data/panel/"
        )
    frame = pd.read_csv(path)
    missing = [c for c in _REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"{path.name}: отсутствуют колонки {missing}")
    return frame


def _pivot(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    wide = frame.pivot_table(
        index="entity_id", columns="year", values="value_effective", aggfunc="first"
    )
    wide = wide.sort_index().sort_index(axis=1)
    wide.columns = [int(c) for c in wide.columns]
    return wide


def load_dataset(spec: DatasetSpec) -> Dataset:
    """Прочитать одну задачу и вернуть :class:`Dataset`."""
    if spec.is_joint:
        return _load_joint(spec)

    frame = _read_single(spec)
    wide = _pivot(frame, spec.metrics[0])
    return Dataset(
        spec=spec,
        entities=list(wide.index),
        years=list(wide.columns),
        blocks={spec.metrics[0]: wide},
    )


def _load_joint(spec: DatasetSpec) -> Dataset:
    path = DATA_DIR / "panel_long.csv"
    if not path.is_file():
        raise FileNotFoundError(f"нет файла {path}; скопируйте panel_long.csv в data/panel/")
    frame = pd.read_csv(path)
    frame = frame[frame["sector"] == spec.sector]

    blocks: dict[str, pd.DataFrame] = {}
    entity_sets: dict[str, set[str]] = {}
    for metric in spec.metrics:
        col = metric
        missing_col = f"{metric}_is_missing"
        sub = frame[["entity_id", "year", col]].copy()
        if missing_col in frame.columns:
            sub.loc[frame[missing_col] == 1, col] = np.nan
        wide = sub.pivot_table(index="entity_id", columns="year", values=col, aggfunc="first")
        wide = wide.sort_index().sort_index(axis=1)
        wide.columns = [int(c) for c in wide.columns]
        blocks[metric] = wide
        entity_sets[metric] = set(wide.index)

    common = sorted(set.intersection(*entity_sets.values()))
    excluded = sorted(set.union(*entity_sets.values()) - set(common))
    years = sorted(set.intersection(*(set(b.columns) for b in blocks.values())))

    trimmed = {m: b.loc[common, years] for m, b in blocks.items()}
    return Dataset(
        spec=spec,
        entities=list(common),
        years=list(years),
        blocks=trimmed,
        excluded=excluded,
    )


def load_all() -> list[Dataset]:
    """Загрузить все задачи из :data:`spc_prep.clustering.config.DATASETS`."""
    from .config import DATASETS

    return [load_dataset(spec) for spec in DATASETS]


def dataset_summary(dataset: Dataset) -> dict:
    """Краткая сводка для JSON: размеры, пропуски, достоверность связи."""
    return {
        "key": dataset.key,
        "title": dataset.title,
        "sector": dataset.spec.sector,
        "metrics": list(dataset.metrics),
        "kind": dataset.spec.kind,
        "n_entities": dataset.n,
        "n_years": len(dataset.years),
        "years": [int(y) for y in dataset.years],
        "n_features_series": len(dataset.series_columns()),
        "missing_cells": dataset.missing_cells,
        "missing_share": round(dataset.missing_share, 6),
        "excluded_entities": dataset.excluded,
        "join_confidence": dataset.join_confidence,
    }
