"""Конфигурация экспериментов кластеризации панели предприятий.

Модуль описывает **что** кластеризуется и **как**, не выполняя вычислений:

- :class:`DatasetSpec` — одна задача кластеризации: отрасль, показатель,
  объединённый ли это набор ROE+КФУ;
- :data:`DATASETS` — 8 отдельных задач (sector × metric) и 4 joint-задачи;
- :data:`SCALES` — шкалы предварительного преобразования признаков;
- :data:`METHODS` — методы кластеризации, участвующие в батарее;
- :func:`k_range` — сетка числа кластеров с поправкой на малый ``n``.

Константы вынесены сюда, чтобы эксперимент и отчёты ссылались на один
источник, а не дублировали числа.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: Корень репозитория: поднимаемся от ``src/spc_prep/clustering/`` до каталога,
#: в котором лежит ``data/panel``.
def repo_root() -> Path:
    """Каталог репозитория ``spc-prep``."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data" / "panel").is_dir():
            return parent
    return here.parents[3]


#: Каталог с подготовленными таблицами (копии ``processed/*_clean.csv``).
DATA_DIR = repo_root() / "data" / "panel"

#: Фиксированное зерно всех стохастических процедур.
SEED = 20261126

#: Число запусков K-Means/PAM при поиске и в финальном разбиении.
N_INIT = 50

#: Число bootstrap-повторов для устойчивости.
BOOTSTRAP = 200

#: Число повторов в проверках симметричности, где нужна случайность.
SYMMETRY_REPS = 50


@dataclass(frozen=True)
class DatasetSpec:
    """Описание одной задачи кластеризации.

    Attributes
    ----------
    key:
        Имя задачи; оно же имя файла результатов.
    sector:
        Отрасль (``metallurgy``, ``food``, ``mining``, ``construction``).
    metrics:
        Показатели, входящие в матрицу: ``("roe",)``, ``("kfu",)`` или
        ``("roe", "kfu")`` для joint-задачи.
    title:
        Заголовок для отчётов.
    kind:
        ``"single"`` — один показатель, ``"joint"`` — ROE и КФУ одной матрицей.
    """

    key: str
    sector: str
    metrics: tuple[str, ...]
    title: str
    kind: str = "single"

    @property
    def is_joint(self) -> bool:
        return self.kind == "joint"

    @property
    def source_file(self) -> str:
        """Имя CSV для одиночной задачи."""
        if self.is_joint:
            raise ValueError(f"{self.key}: joint-задача собирается из panel_long")
        return f"{self.sector}_{self.metrics[0]}.csv"


#: 12 задач: 8 отдельных и 4 joint по отраслям, где есть пересечение ROE и КФУ.
DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec("metallurgy_roe", "metallurgy", ("roe",), "Металлургия, ROE"),
    DatasetSpec("metallurgy_kfu", "metallurgy", ("kfu",), "Металлургия, КФУ"),
    DatasetSpec("food_roe", "food", ("roe",), "Пищевая, ROE"),
    DatasetSpec("food_kfu", "food", ("kfu",), "Пищевая, КФУ"),
    DatasetSpec("mining_roe", "mining", ("roe",), "Горная, ROE"),
    DatasetSpec("mining_kfu", "mining", ("kfu",), "Горная, КФУ"),
    DatasetSpec("construction_roe", "construction", ("roe",), "Строительство, ROE"),
    DatasetSpec("construction_kfu", "construction", ("kfu",), "Строительство, КФУ"),
    DatasetSpec("joint_metallurgy", "metallurgy", ("roe", "kfu"), "Металлургия, ROE+КФУ", "joint"),
    DatasetSpec("joint_food", "food", ("roe", "kfu"), "Пищевая, ROE+КФУ", "joint"),
    DatasetSpec("joint_mining", "mining", ("roe", "kfu"), "Горная, ROE+КФУ", "joint"),
    DatasetSpec("joint_construction", "construction", ("roe", "kfu"), "Строительство, ROE+КФУ", "joint"),
)

#: Достоверность связи ROE и КФУ для joint-задач (из пайплайна очистки).
JOIN_CONFIDENCE: dict[str, str] = {
    "joint_metallurgy": "positional_unverified",
    "joint_food": "positional_unverified",
    "joint_mining": "positional_unverified",
    "joint_construction": "labels_match",
}

#: Представления данных. ``series`` — траектория как набор признаков-лет,
#: ``compact`` — сводные признаки предприятия, ``shape`` — корреляционное
#: расстояние между траекториями, ``entity_year`` — строки «предприятие-год».
VIEWS: tuple[str, ...] = ("series", "compact", "shape", "entity_year")

#: Шкалы. ``winsor`` — винзоризация 1–99 % с последующей z-оценкой.
SCALES: tuple[str, ...] = ("zscore", "robust", "winsor", "quantile")

#: Методы кластеризации.
METHODS: tuple[str, ...] = (
    "kmeans",
    "pam",
    "ward",
    "average",
    "complete",
    "single",
    "gmm",
    "dbscan",
    "hdbscan",
    "spectral",
    "fuzzy",
)

#: Методы, работающие с матрицей расстояний (view ``shape``).
DISTANCE_METHODS: tuple[str, ...] = ("pam", "ward", "average", "complete", "single", "dbscan",
                                     "hdbscan", "spectral")

#: Методы, которым нужно число кластеров заранее.
K_METHODS: frozenset[str] = frozenset(
    {"kmeans", "pam", "ward", "average", "complete", "single", "gmm", "spectral", "fuzzy"}
)

#: Минимальный размер кластера для иерархических методов и метрик.
MIN_CLUSTER_SIZE = 2

#: Минимальный размер кластера, при котором разбиение считается «ровным» и
#: участвует в выборе итогового разбиения. Кластеры из двух предприятий уже
#: дают 20 точек на панели и пригодны для карт, поэтому нижняя граница
#: рейтинга — 2, а «ровным» считается разбиение без одиночек.
BALANCED_CLUSTER_SIZE = 3

#: Максимальная доля объектов в одном кластере. Кластер больше 85 % выборки
#: означает, что метод не разделил данные, а отделил хвост: для карт такая
#: группа бесполезна, потому что смешивает разнородные предприятия.
MAX_CLUSTER_SHARE = 0.85

#: Целевое число предприятий в кластере для построения групповой карты.
#: Меньше — карта по кластеру опирается на слишком мало рядов; такие кластеры
#: помечаются как «малая группа» и проверяются отдельно.
CHART_MIN_ENTITIES = 2


def k_range(n: int) -> tuple[int, ...]:
    """Сетка ``k`` для задачи с ``n`` объектами.

    Верхняя граница ``min(8, n // 3)``: при ``k > n/3`` кластеры становятся
    сопоставимы с отдельными объектами, и силуэт перестаёт различать
    структуру и шум. Для малых задач (``n = 14``) сетка урезается до 4.
    """
    top = min(8, max(2, n // 3))
    return tuple(range(2, top + 1))


def entity_year_k_range(n: int) -> tuple[int, ...]:
    """Сетка ``k`` для view «предприятие-год» (строк больше, чем предприятий)."""
    top = min(8, max(2, n // 25))
    return tuple(range(2, top + 1))


#: Подписи шкал для отчётов.
SCALE_TITLES: dict[str, str] = {
    "zscore": "z-оценки",
    "robust": "робастные (медиана/IQR)",
    "winsor": "винзоризация 1–99 %",
    "quantile": "квантильные оценки",
}

#: Подписи методов для отчётов.
METHOD_TITLES: dict[str, str] = {
    "kmeans": "K-Means",
    "pam": "PAM (k-медоиды)",
    "ward": "Ward",
    "average": "средняя связь",
    "complete": "полная связь",
    "single": "одиночная связь",
    "gmm": "Gaussian Mixture",
    "dbscan": "DBSCAN",
    "hdbscan": "HDBSCAN",
    "spectral": "спектральный",
    "fuzzy": "нечёткий c-means",
}

#: Подписи представлений для отчётов.
VIEW_TITLES: dict[str, str] = {
    "series": "траектория (годы как признаки)",
    "compact": "сводные признаки",
    "shape": "форма траектории (расстояния)",
    "entity_year": "наблюдения «предприятие-год»",
}

#: Короткие подписи представлений для широких таблиц: полные названия не
#: влезают в строку и выталкивают числовые столбцы за поля.
VIEW_SHORT: dict[str, str] = {
    "series": "траектория",
    "compact": "сводные",
    "shape": "форма",
    "entity_year": "набл.-год",
}

#: Короткие подписи шкал для широких таблиц.
SCALE_SHORT: dict[str, str] = {
    "zscore": "z",
    "robust": "робастная",
    "winsor": "винзор 1–99",
    "quantile": "квантильная",
    "none": "—",
}
