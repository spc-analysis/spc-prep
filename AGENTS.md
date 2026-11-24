# AGENTS.md — spc-prep

Предварительный анализ и подготовка данных.
Пакет: `spc_prep`. Ветка по умолчанию: `main`.

Этот файл — **только указатели и жёсткие правила**. Всё длинное живёт в
`.opencode/rules/` и `.opencode/skills/`.

## Жёсткие правила

1. **Сначала граф.** `graph/INDEX.md` → `spc-graph query` → только потом код.
   Правило: `.opencode/rules/graph-first.md`.
2. **Граф обновляется в том же коммите**, что и код: `spc-graph scan &&
   spc-graph merge`. CI проверяет `spc-graph check`.
3. **Зона записи.** Только: src/**, tests/**, notebooks/**, experiments/**, results/**, docs/reports/**, docs/figures/**, data/**, graph/curated/**. Чужие репозитории — чтение.
4. **Первоисточник.** Формула, константа, правило сигнала — с якорем (раздел и
   печатная страница): ../spc-tools/docs/papers/pdf/chakraborti-2019-nonparametric-spc.pdf.
5. **Гейт перед merge** — 8 пунктов, 8-й — граф. Слияние после подтверждения
   пользователя.
6. **Артефакты обязательны** — `.opencode/rules/reproducibility.md`.
7. **Язык** — русский; код, имена, пути, DOI — без перевода.

## Дерево репозиториев

Состав и связи — `../spc-tools/workspace.json`. Соседи: spc-tools, spc-core, parametric-charts, nonparametric-charts.

Владеет: загрузка и валидация данных; качество данных и пропуски; обнаружение выбросов; PCA и кластеризация; нормализующие преобразования; подготовка данных Phase I.
Не владеет: построение карт — оно в parametric-charts и nonparametric-charts; интерфейс — он в spc-tools.

## Навигация

| Что | Где |
|---|---|
| Граф реализаций (компактный) | `graph/INDEX.md` |
| Что делать дальше | `graph/roadmap.json` |
| Правки графа | `graph/curated/*.json` |
| Инструмент графа | `spc-graph` (пакет, ставится в dev-зависимости) |
| Веб-граф | `graph/site/index.html` |
| Правила | `.opencode/rules/` |
| Агент | `.opencode/agents/prep-engineer.md` |
| Задачи и коммиты | `../spc-tools/experiments/tasks/task-graph.json` |

<!-- harness:tree -->
## Дерево репозиториев и граф реализаций

Проект — дерево репозиториев; состав и связи — `../spc-tools/workspace.json`.
Соседи: spc-tools, spc-core, parametric-charts, nonparametric-charts.

Этот репозиторий: **spc-prep**. Владеет: загрузка и валидация данных; качество данных и пропуски; обнаружение выбросов; PCA и кластеризация; нормализующие преобразования; подготовка данных Phase I. Не владеет: построение карт — оно в parametric-charts и nonparametric-charts; интерфейс — он в spc-tools.
Писать можно только в: src/**, tests/**, notebooks/**, experiments/**, results/**, docs/reports/**, docs/figures/**, data/**, graph/curated/**.

**Первое действие в любой задаче — граф, не код.**

```bash
sed -n '1,120p' graph/INDEX.md     # где что лежит (компактно)
spc-graph query <термин> --repo .  # точный ответ по узлу
spc-graph next --top 10            # что логичнее делать дальше
spc-graph drift                    # расхождения плана и кода
spc-graph scan && spc-graph merge  # пересобрать граф (в том же коммите, что код)
open graph/site/index.html         # веб-граф
```

Правило: `.opencode/rules/graph-first.md`. Обновление графа — 8-й пункт гейта
слияния. Первоисточник: ../spc-tools/docs/papers/pdf/chakraborti-2019-nonparametric-spc.pdf.
<!-- /harness:tree -->
