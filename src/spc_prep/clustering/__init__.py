"""Кластеризация панели предприятий: методы, метрики, согласованность.

Подпакет отвечает на вопрос «распадаются ли предприятия на устойчивые
группы по траекториям ROE и КФУ» и насколько ответ зависит от метода.

Состав
------
:mod:`spc_prep.clustering.config`
    Задачи, шкалы, методы, сетки ``k``.
:mod:`spc_prep.clustering.datasets`
    Чтение подготовленных таблиц, сборка матриц, joint-задачи.
:mod:`spc_prep.clustering.transforms`
    Представления (``series``, ``compact``, ``shape``, ``entity_year``) и шкалы.
:mod:`spc_prep.clustering.distances`
    Расстояния и проверки их свойств.
:mod:`spc_prep.clustering.methods`
    Обёртки методов и собственные PAM / нечёткий c-means.
:mod:`spc_prep.clustering.metrics`
    Внутренние критерии, согласие, устойчивость, симметрия.
:mod:`spc_prep.clustering.runner`
    Перебор конфигураций и сборка результата по датасету;
:mod:`spc_prep.clustering.report`
    Markdown- и LaTeX/PDF-отчёты из одного представления.
"""

from __future__ import annotations

from .config import DATASETS, METHODS, SCALES, VIEWS, DatasetSpec, k_range
from .datasets import Dataset, load_all, load_dataset
from .distances import distance_diagnostics
from .metrics import agreement, agreement_matrix, coassociation, coassociation as consensus_matrix
from .metrics import internal_metrics, symmetry_checks
from .runner import run_all, run_dataset
from .transforms import build_view, compact_features

__all__ = [
    "DATASETS",
    "METHODS",
    "SCALES",
    "VIEWS",
    "Dataset",
    "DatasetSpec",
    "agreement",
    "agreement_matrix",
    "build_view",
    "coassociation",
    "compact_features",
    "consensus_matrix",
    "distance_diagnostics",
    "internal_metrics",
    "k_range",
    "load_all",
    "load_dataset",
    "run_all",
    "run_dataset",
    "symmetry_checks",
]
