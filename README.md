# spc-prep

Предварительный анализ и подготовка данных: всё, что делается **до**
построения карты.

## Что здесь будет

| Модуль | Назначение | Откуда переносится |
|---|---|---|
| `spc_prep.loading` | загрузка, кодировки, разделители, десятичная запятая | `spc_tools.utils.data_loader` |
| `spc_prep.validation` | проверки схемы, пропуски, согласованность подгрупп | `spc_tools.utils.data_preprocessor` |
| `spc_prep.quality` | IQR-заборы, поиск и замена выбросов, сводка набора | `spc_tools.utils.data_quality` |
| `spc_prep.explore` | PCA, иерархическая кластеризация, K-Means, силуэт | `spc-tools/experiments/year-clustering` |
| `spc_prep.transforms` | нормализующие преобразования (Джонсон, Пирсон) | Chakraborti & Graham (2019), § 3 |
| `spc_prep.phase1` | подготовка данных Phase I | Chakraborti & Graham (2019), § 3.12 |

Сейчас это **каркас**: каталог, пакет, правила и узлы графа. Перенос кода —
отдельный майлстоун.

## Граф

```bash
spc-graph scan && spc-graph merge
spc-graph next --top 10
open graph/site/index.html
```

## Первоисточник

`../spc-tools/docs/papers/pdf/chakraborti-2019-nonparametric-spc.pdf`
(Chakraborti & Graham, 2019). Печатная страница = PDF-страница − 22.
