"""Предварительный анализ и подготовка данных для контрольных карт.

Модули пакета:

- :mod:`spc_prep.loading` — загрузка таблиц с автоопределением разделителя и
  десятичного знака;
- :mod:`spc_prep.validation` — проверки и преобразования перед построением
  карт, конвейер ``DataPipeline``;
- :mod:`spc_prep.quality` — качество данных: IQR-границы, выбросы,
  винзоризация, сводка по датасету;
- :mod:`spc_prep.explore` — разведочный анализ: кластеризация лет по набору
  коэффициентов.
"""

from spc_prep.explore import (
    K_RANGE,
    run_A,
    run_B,
    select_columns,
    silhouette,
    zscore,
)
from spc_prep.loading import DataLoader
from spc_prep.quality import (
    find_iqr_outliers,
    iqr_fences,
    replace_outliers_with_subgroup_median,
    summarize_dataset,
    winsorize_outliers,
)
from spc_prep.validation import DataPipeline, DataPreprocessor

__all__ = [
    "__version__",
    "DataLoader",
    "DataPreprocessor",
    "DataPipeline",
    "K_RANGE",
    "run_A",
    "run_B",
    "select_columns",
    "silhouette",
    "zscore",
    "find_iqr_outliers",
    "iqr_fences",
    "replace_outliers_with_subgroup_median",
    "summarize_dataset",
    "winsorize_outliers",
]

__version__ = "0.1.0"
