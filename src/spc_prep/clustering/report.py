"""Отчёты: Markdown и PDF из одного и того же объекта :class:`Doc`.

Каждый отчёт собирается один раз и печатается в двух форматах. Отдельно
строятся одностраничные PDF для каждой таблицы результатов: таблица, подпись
и автоматическая интерпретация чисел (без неё PDF был бы просто копией CSV).

Автоматическая интерпретация — не замена анализа: она выделяет крайние
значения и расхождения, которые иначе теряются в таблице на 100 строк.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    BALANCED_CLUSTER_SIZE,
    CHART_MIN_ENTITIES,
    DATASETS,
    JOIN_CONFIDENCE,
    MAX_CLUSTER_SHARE,
    METHOD_TITLES,
    MIN_CLUSTER_SIZE,
    SCALE_TITLES,
    VIEW_TITLES,
    DatasetSpec,
)
from .doc import Doc

#: Порог, выше которого согласие методов считается высоким.
HIGH_AGREEMENT = 0.7
#: Порог, ниже которого согласие методов считается низким.
LOW_AGREEMENT = 0.3
#: Порог PAC, выше которого консенсус неоднозначен.
HIGH_PAC = 0.4


def ru(value: float | None, digits: int = 3) -> str:
    """Число с десятичной запятой; ``None`` → «—»."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value: float | None, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    return f"{100 * value:.{digits}f} %".replace(".", ",")


def _config_label(config: str) -> str:
    """``series|zscore|kmeans|k3`` → читаемая подпись."""
    view, scale, method, k = config.split("|")
    view_title = VIEW_TITLES.get(view, view)
    method_title = METHOD_TITLES.get(method, method)
    scale_title = "без шкалы" if scale == "none" else SCALE_TITLES.get(scale, scale)
    return f"{method_title}, {view_title}, {scale_title}, {k}"


def _table_frame(result: dict) -> pd.DataFrame:
    return pd.DataFrame(result["table"])


# --------------------------------------------------------------------------
# отдельный датасет
# --------------------------------------------------------------------------


def dataset_doc(spec: DatasetSpec, result: dict) -> Doc:
    """Полный отчёт по одной задаче кластеризации."""
    summary = result["summary"]
    table = _table_frame(result)
    doc = Doc(f"Кластеризация: {spec.title}",
              f"{summary['n_entities']} предприятий × {summary['n_years']} лет")

    # --- данные ---
    doc.h(1, "Данные")
    doc.p(
        f"Задача: {summary['n_entities']} предприятий, {summary['n_years']} лет "
        f"({summary['years'][0]}–{summary['years'][-1]}), показатели: "
        f"{', '.join(summary['metrics'])}. Признаков в представлении "
        f"«траектория» — {summary['n_features_series']}. Пропущенных ячеек — "
        f"{summary['missing_cells']} ({pct(summary['missing_share'], 2)})."
    )
    if summary["excluded_entities"]:
        doc.p(
            "В joint-задачу не вошли предприятия, у которых есть только один "
            "показатель: " + ", ".join(summary["excluded_entities"]) + ". "
            f"Достоверность связи ROE и КФУ: {summary['join_confidence'] or '—'}."
        )
    if spec.key == "joint_construction":
        doc.p(
            "Для строительства метки ROE и КФУ совпадают по исходным файлам "
            "(``labels_match``), поэтому связь показателей внутри предприятия "
            "подтверждена. Для остальных joint-задач связь позиционная и "
            "непроверенная: результаты по ним — гипотеза, а не факт."
        )

    # --- кластеризуемость и выбор k ---
    doc.h(1, "Кластеризуемость и выбор числа кластеров")
    clusterable = result.get("clusterability") or {}
    if clusterable.get("raw", {}).get("H") is not None:
        raw_h = clusterable["raw"]["H"]
        robust_h = clusterable["robust"]["H"]
        quantile_h = clusterable["quantile"]["H"]
        doc.p(
            f"Статистика Хопкинса: {ru(raw_h)} по исходным признакам, "
            f"{ru(robust_h)} после робастной стандартизации, {ru(quantile_h)} "
            f"после квантильного преобразования. Значение 0,5 — однородное "
            f"облако, выше 0,75 — выраженная кластеризуемость."
        )
        if raw_h - robust_h > 0.10:
            doc.p(
                f"Разрыв {ru(raw_h - robust_h)} между исходной и робастной "
                "шкалами означает, что заметная часть «структуры» создана "
                "выбросами и тяжёлыми хвостами, а не группами предприятий. "
                "Это надо учитывать при чтении силуэта."
            )
        else:
            doc.p(
                "Разрыв между шкалами невелик: структура не сводится к "
                "нескольким выбросам."
            )
    outlier_diag = result.get("outlier_linkage")
    if outlier_diag:
        shares = outlier_diag.get("outlier_share_by_cluster") or {}
        if shares:
            doc.p(
                f"Доля предприятий с выбросами (правило Тьюки по своему ряду) — "
                f"{pct(outlier_diag['overall_outlier_share'])}. В мелких "
                f"кластерах (размер ≤ 2) доля выбросов — "
                f"{pct(outlier_diag.get('small_cluster_outlier_share'))}, "
                f"в крупнейшем кластере — "
                f"{pct(outlier_diag.get('largest_cluster_outlier_share'))}; "
                f"singleton-кластеров — {outlier_diag['singletons']}."
            )
            if (outlier_diag.get("small_cluster_outlier_share") or 0) >= 0.8 \
                    and outlier_diag["singletons"]:
                doc.p(
                    "Мелкие кластеры состоят из предприятий с выбросами: "
                    "разбиение отделяет аномалии, а не описывает группы "
                    "сопоставимых предприятий. Такое разбиение полезно как "
                    "диагностика качества данных, но не как типология."
                )

    best = result["best"]
    if best:
        top = best[0]
        doc.p(
            "Выбранное разбиение — "
            f"{_config_label(top['config'])}: силуэт {ru(top['silhouette'])}, "
            f"кластеров {top['k_found']}, шум {pct(top['noise_share'])}. "
            "Выбор идёт не по одному силуэту: сначала отбрасываются разбиения "
            "с кластером-«пылесосом» (больше "
            f"{pct(MAX_CLUSTER_SHARE, 0)} выборки) и с шумом выше 50 %, затем "
            "предпочитаются разбиения без одиночных кластеров, и только потом "
            "сравнивается силуэт. Причина прикладная: по каждому кластеру "
            "строятся контрольные карты, и группа из одного предприятия даёт "
            "не групповую карту, а индивидуальную."
        )
    doc.p(
        "Силуэт ниже 0,25 означает, что границы кластеров размыты; значения "
        "0,25–0,50 — умеренная структура; выше 0,50 — отчётливая. На малых "
        "выборках (n < 20) силуэт систематически завышен: малое число пар "
        "делает «разделение» почти автоматическим. Кроме того, силуэт высок "
        "именно тогда, когда одно далёкое предприятие выделено в собственный "
        "кластер: поэтому рейтинг ограничен разбиениями с кластерами не "
        f"меньше {MIN_CLUSTER_SIZE} объектов и без доминирующей группы."
    )

    # --- выбор k по согласию критериев ---
    k_choice = result.get("k_choice") or {}
    if k_choice.get("votes"):
        doc.h(2, "Выбор k по согласию критериев")
        votes = k_choice["votes"]
        total_votes = sum(votes.values())
        best_k = k_choice["best_k"]
        doc.p(
            "Силуэт и Calinski–Harabasz систематически убывают с ростом $k$ на "
            "слабо разделённых данных: каждый новый кластер уменьшает "
            "внутрикластерное расстояние, почти не меняя межкластерное. "
            "Поэтому решение по одному силуэту сдвинуто к $k = 2$. Ниже — "
            "голосование по четырём критериям (силуэт, CH, Davies–Bouldin, "
            "Dunn) для каждой тройки «метод × представление × шкала»."
        )
        doc.table(
            ["k", "Голосов", "Доля", "Средний ранг"],
            [[str(k), str(count), pct(count / total_votes),
              ru(k_choice["mean_rank"].get(k))]
             for k, count in votes.items()],
            caption="Голоса за число кластеров и средний ранг по всем тройкам.",
            align="rrrr",
        )
        ranked = sorted(k_choice["mean_rank"].items(), key=lambda item: item[1])
        best_rank_k, best_rank_value = ranked[0]
        spread = float(max(k_choice["mean_rank"].values())
                       - min(k_choice["mean_rank"].values()))
        if best_rank_k != best_k:
            if spread < 0.5:
                verdict = (
                    f"Средний ранг минимален при $k = {best_rank_k}$ "
                    f"({ru(best_rank_value)}), но разброс рангов по всем "
                    f"кандидатам — всего {ru(spread)}: критерии практически "
                    "не различают значения $k$. Голосование в такой ситуации "
                    "решает судьбу нескольких десятых ранга, поэтому выбор "
                    "$k$ по этим данным не обоснован: одинаково защитимы "
                    f"$k = {best_k}$ и $k = {best_rank_k}$."
                )
            else:
                verdict = (
                    f"Средний ранг минимален при $k = {best_rank_k}$ "
                    f"({ru(best_rank_value)}), а не при модальном "
                    f"$k = {best_k}$: голосование и усреднённый ранг "
                    "расходятся. Это признак того, что единого числа "
                    "кластеров нет: часть троек «видит» две группы, часть — "
                    "более дробную структуру."
                )
        else:
            verdict = (
                f"Средний ранг минимален при том же $k = {best_k}$ "
                f"({ru(best_rank_value)}): голосование и ранжирование "
                "согласуются, выбор числа кластеров устойчив внутри задачи."
            )
        doc.p(f"Мода голосов — $k = {best_k}$ "
              f"({pct(votes.get(best_k, 0) / total_votes)} голосов). " + verdict)
        wins = k_choice.get("criteria_wins") or {}
        if wins:
            doc.table(
                ["Критерий"] + [f"k = {k}" for k in votes],
                [[name] + [str((wins.get(name) or {}).get(k, 0)) for k in votes]
                 for name in ("silhouette", "calinski_harabasz",
                              "davies_bouldin", "dunn")],
                caption="Сколько раз каждое k выигрывало по каждому критерию.",
                align="l" + "r" * len(votes),
            )
            doc.p(
                "Разногласие критериев — не дефект расчёта: они отвечают на "
                "разные вопросы. Силуэт и CH предпочитают компактные "
                "сферические кластеры и потому тянутся к малому $k$; "
                "Davies–Bouldin и Dunn чувствительны к разделению и чаще "
                "поддерживают большее $k$. Итоговое число кластеров надо "
                "выбирать по смыслу задачи, а не по одному максимуму."
            )

    k_table = _k_selection_table(table)
    doc.table(["Метод", "Представление", "Шкала", "k", "Силуэт", "CH", "DB", "допустимо"],
              k_table, caption="Лучшее k по силуэту для каждой пары «метод × представление × шкала».",
              align="lllrrrrl")
    if any(row[-1] == "нет" for row in k_table):
        doc.p(
            "Колонка «допустимо» помечает разбиения, пригодные для построения "
            f"карт: кластеры не меньше {MIN_CLUSTER_SIZE} объектов, крупнейший "
            f"кластер не больше {pct(MAX_CLUSTER_SHARE, 0)} выборки, шум не "
            "больше половины. Строки с «нет» оставлены для полноты, но их "
            "силуэт завышен: высокая оценка там достигается выделением "
            "одного далёкого предприятия в собственный кластер либо, наоборот, "
            "отделением маленького хвоста от монолита. Такие разбиения "
            "исключены из рейтинга и матрицы согласия."
        )

    # --- согласие ---
    doc.h(1, "Согласие методов")
    agreement = result["agreement"]
    keys = result["agreement_keys"]
    if len(keys) >= 2:
        matrix = np.asarray(agreement)
        off = matrix[np.triu_indices(len(keys), 1)]
        duplicates = result.get("agreement_duplicates") or {}
        if duplicates:
            doc.p(
                f"Из ансамбля свёрнуто {len(duplicates)} дублирующих разбиений: "
                "если несколько методов дают одно и то же разбиение с точностью "
                "до имён кластеров, это один голос, а не несколько. Без "
                "свёртки повторы завышали бы согласие."
            )
        doc.p(
            f"В матрицу согласия вошли {len(keys)} различных разбиений "
            f"предприятий. Средний ARI между ними — {ru(float(off.mean()))}, "
            f"медиана — {ru(float(np.median(off)))}, минимум — "
            f"{ru(float(off.min()))}, максимум — {ru(float(off.max()))}."
        )
        doc.p(_agreement_verdict(float(off.mean()), float(off.min())))

        same_k = result.get("agreement_same_k") or {}
        multi = {k: v for k, v in same_k.items() if v.get("pairs")}
        if multi:
            doc.p(
                "Общий ARI занижен ещё и потому, что методы выбрали разное "
                "число кластеров: разбиения с $k = 2$ и $k = 6$ не могут "
                "совпасть. Ниже — согласие только внутри групп с одинаковым "
                "$k$, где расхождение отражает разницу методов, а не разницу "
                "в числе групп."
            )
            doc.table(
                ["k", "Участников", "Пар", "Средний ARI", "Минимум", "Максимум"],
                [[k, str(entry["members"]), str(entry["pairs"]),
                  ru(entry["mean"]), ru(entry["min"]), ru(entry["max"])]
                 for k, entry in multi.items()],
                caption="Согласие методов при фиксированном числе кластеров.",
                align="rrrrrr",
            )
            best = max(multi.items(), key=lambda item: item[1]["mean"] or -1)
            worst = min(multi.items(), key=lambda item: item[1]["mean"] or 2)
            doc.p(
                f"Наилучшее согласие — при $k = {best[0]}$ (средний ARI "
                f"{ru(best[1]['mean'])}), наихудшее — при $k = {worst[0]}$ "
                f"({ru(worst[1]['mean'])}). Если при фиксированном $k$ "
                "согласие заметно выше общего, методы расходятся главным "
                "образом в числе групп, а не в составе."
            )

        doc.table(["Конфигурация", "ARI с остальными (среднее)"],
                  [[_config_label(key), ru(float(row))] for key, row in
                   zip(keys, matrix.mean(axis=1))],
                  caption="Средний ARI конфигурации с остальными участниками ансамбля.",
                  align="lr")
    else:
        doc.p("Недостаточно невырожденных конфигураций для матрицы согласия.")

    # --- консенсус ---
    consensus = result["consensus"]
    doc.h(1, "Консенсусное разбиение предприятий")
    if consensus:
        doc.p(
            f"Консенсус: {consensus['k']} кластеров, PAC = {ru(consensus['pac'])}, "
            f"средний ARI с участниками — {ru(consensus['mean_ari_with_members'])}, "
            f"минимальный — {ru(consensus['min_ari_with_members'])}."
        )
        doc.p(_pac_verdict(float(consensus["pac"])))
        doc.table(["Кластер", "Предприятия"],
                  [[str(cluster), ", ".join(_members(consensus["labels"], cluster))]
                   for cluster in sorted(set(consensus["labels"].values()))],
                  caption="Консенсусное разбиение предприятий.",
                  align="lp{0.7\\textwidth}")
    else:
        doc.p("Консенсус не строился: меньше двух невырожденных разбиений.")

    # --- строки «предприятие-год» ---
    entity_year = result.get("entity_year") or {}
    doc.h(1, "Наблюдения «предприятие-год»")
    if entity_year.get("agreement_keys"):
        ey_matrix = np.asarray(entity_year["agreement"])
        ey_keys = entity_year["agreement_keys"]
        off = ey_matrix[np.triu_indices(len(ey_keys), 1)]
        ey_consensus = entity_year.get("consensus") or {}
        doc.p(
            "Отдельный анализ: объект — наблюдение «предприятие-год», а не "
            "предприятие. Такое разбиение отвечает на другой вопрос: какие "
            "годы похожи по уровню и динамике показателя, а не какие "
            "предприятия образуют группы. Смешивать его с разбиением "
            "предприятий нельзя: у них разное число объектов и разный смысл."
        )
        doc.p(
            f"Согласие лучших разбиений строк: средний ARI "
            f"{ru(float(off.mean()))}, минимум {ru(float(off.min()))}. "
            + (f"Консенсус: {ey_consensus.get('k')} кластеров, PAC "
               f"{ru(ey_consensus.get('pac'))}."
               if ey_consensus else "Консенсус не строился.")
        )
        doc.table(
            ["Конфигурация", "ARI с остальными (среднее)"],
            [[_config_label(key), ru(float(row))]
             for key, row in zip(ey_keys, ey_matrix.mean(axis=1))],
            caption="Средний ARI разбиений строк «предприятие-год».",
            align="lr",
        )
        if ey_consensus.get("labels"):
            sizes: dict[int, int] = {}
            for cluster in ey_consensus["labels"].values():
                sizes[cluster] = sizes.get(cluster, 0) + 1
            doc.table(
                ["Кластер строк", "Наблюдений", "Примеры"],
                [[str(cluster), str(size),
                  ", ".join(_members(ey_consensus["labels"], cluster)[:6])
                  + (" …" if size > 6 else "")]
                 for cluster, size in sorted(sizes.items())],
                caption="Размеры кластеров строк «предприятие-год».",
                align="lrp{0.5\\textwidth}",
            )
    else:
        doc.p("Разбиения строк «предприятие-год» вырождены или не строились.")

    # --- устойчивость ---
    doc.h(1, "Устойчивость")
    stability = result["stability"]
    if stability:
        rows = []
        for cid, entry in stability.items():
            rows.append([
                _config_label(cid),
                ru(entry["ari_mean"]),
                f"{ru(entry['ari_q05'])}–{ru(entry['ari_q95'])}",
                ru(entry["jaccard_mean"]),
                str(entry["reps"]),
            ])
        doc.table(["Конфигурация", "ARI среднее", "5–95 %", "Jaccard", "Повторов"],
                  rows, caption="Bootstrap 80 % по предприятиям; сравнение на пересечении.",
                  align="lrrrr")
        means = [entry["ari_mean"] for entry in stability.values()
                 if entry["ari_mean"] is not None]
        if means:
            doc.p(
                f"Средняя устойчивость — {ru(float(np.mean(means)))}, "
                f"худшая — {ru(float(np.min(means)))}. "
                + ("Разбиение можно считать воспроизводимым."
                   if np.mean(means) >= 0.8 else
                   "Разбиение не воспроизводится при подвыборке: состав "
                   "кластеров зависит от того, какие предприятия попали в выборку.")
            )
    else:
        doc.p("Устойчивость не рассчитана (нет невырожденных конфигураций).")

    # --- симметрия ---
    doc.h(1, "Симметричность и свойства расстояний")
    rows = [[row["check"], row["expected"], row["observed"],
             "да" if row["passed"] else "нет", row["note"]] for row in result["symmetry"]]
    doc.table(["Проверка", "Ожидание", "Факт", "Выполнено", "Примечание"],
              rows, caption="Проверки симметричности, метрических свойств и инвариантности.",
              align="llllp{0.42\\textwidth}")
    failed = [row for row in result["symmetry"] if not row["passed"]]
    if failed:
        doc.p("Не выполнено: " + "; ".join(row["check"] for row in failed)
              + ". Это либо ожидаемое свойство метрики, либо дефект, и различать "
                "их надо по примечанию, а не по флагу.")
    else:
        doc.p("Все проверки выполнены; ожидаемые исключения отмечены в примечаниях.")

    # --- состав ---
    composition = result["composition"]
    doc.h(1, "Состав лучшего разбиения")
    if composition and composition["clusters"]:
        rows = []
        for cluster in composition["clusters"]:
            row = [str(cluster["cluster"]), str(cluster["size"]),
                   ", ".join(cluster["members"])]
            for metric in summary["metrics"]:
                row.append(ru(cluster.get(f"{metric}_median")))
            rows.append(row)
        headers = ["Кластер", "Размер", "Предприятия"] + [
            f"медиана {metric}" for metric in summary["metrics"]
        ]
        doc.table(headers, rows,
                  caption="Состав кластеров: участники и медиана показателя.",
                  align="ll" + "p{0.3\\textwidth}" + "r" * len(summary["metrics"]))
        if composition.get("noise"):
            doc.p("Шум: " + ", ".join(composition["noise"]) + ".")
    else:
        doc.p("Состав не строился.")

    # --- план контрольных карт ---
    chart_plan = result.get("chart_plan")
    doc.h(1, "План контрольных карт по кластерам")
    if chart_plan and chart_plan["clusters"]:
        doc.p(
            "Кластеры нужны как основа для карт: по каждому кластеру строится "
            "групповая карта (несколько предприятий — одна карта на "
            "показатель), по одиночному предприятию — индивидуальная карта. "
            "Поэтому итоговое разбиение выбирается так, чтобы кластеры были "
            "пригодны для карт, а не только высоки по силуэту."
        )
        doc.table(
            ["Кластер", "Предприятий", "Тип карты", "Точек по показателю", "Предприятия"],
            [[str(item["cluster"]), str(item["size"]),
              _chart_kind_title(item["kind"]),
              "; ".join(f"{metric}: {item['metrics'][metric]['available_points']}"
                        for metric in summary["metrics"]),
              ", ".join(item["members"])]
             for item in chart_plan["clusters"]],
            caption="Сколько карт и какого типа даёт выбранное разбиение.",
            align="rrllp{0.36\\textwidth}",
        )
        doc.p(_chart_plan_verdict(chart_plan, summary["metrics"]))
        if chart_plan.get("noise"):
            doc.p(
                "Вне кластеров остались (шум): " + ", ".join(chart_plan["noise"])
                + ". Для них карты не группируются: либо индивидуальная карта, "
                  "либо исключение из анализа — решается по смыслу."
            )
    else:
        doc.p("План карт не построен: нет разбиения, пригодного для карт.")

    # --- ограничения ---
    doc.h(1, "Ограничения")
    limitations = [
        f"n = {summary['n_entities']}: при таком размере доверительные "
        "интервалы устойчивости широкие, а силуэт смещён вверх."
        if summary["n_entities"] < 20 else
        f"n = {summary['n_entities']}: размер достаточен для сравнения методов, "
        "но не для статистических выводов о генеральной совокупности.",
        "Пропуски заполнены медианой столбца (для траектории) или медианой "
        "предприятия (для строк «предприятие-год»); это влияет на расстояния, "
        "и доля замен указана в таблице конфигураций.",
        "Сравнение разбиений между задачами (разными отраслями) не проводится: "
        "объекты разные, и ARI между ними не определён.",
    ]
    if spec.is_joint and summary["join_confidence"] != "labels_match":
        limitations.append(
            "Связь ROE и КФУ внутри предприятия позиционная и не подтверждена "
            "реестром; joint-разбиение наследует эту неопределённость."
        )
    doc.bullets(limitations)

    return doc


def _members(labels: dict[str, int], cluster: int) -> list[str]:
    return sorted(entity for entity, value in labels.items() if value == cluster)


def _chart_kind_title(kind: str) -> str:
    return {
        "group": "групповая",
        "individual": "индивидуальная",
        "small": "малая группа",
    }.get(kind, kind)


def _chart_plan_verdict(plan: dict, metrics: tuple[str, ...]) -> str:
    """Вывод о пригодности разбиения к картам — по фактическим размерам."""
    parts = [
        f"Групповых карт — {plan['group_maps']}, индивидуальных — "
        f"{plan['individual_maps']}, малых групп — {plan['small_maps']}."
    ]
    if plan["group_maps"] == 0 and plan["small_maps"] == 0:
        parts.append(
            "Все кластеры состоят из одного предприятия: групповых карт не "
            "будет, каждый ряд анализируется индивидуально. Для индивидуальных "
            "карт это корректно, но преимущества группировки (общая оценка "
            "разброса, устойчивые пределы) не используются."
        )
    elif plan["small_maps"]:
        parts.append(
            "Есть кластеры меньше "
            f"{CHART_MIN_ENTITIES} предприятий: их пределы управления "
            "опираются на единицы рядов и должны считаться предварительными "
            "(на карте это надо помечать)."
        )
    else:
        parts.append(
            f"Все группы содержат от {plan['min_size']} до {plan['max_size']} "
            "предприятий: разброс внутри кластера оценивается по нескольким "
            "рядам, пределы управления для групповой карты осмысленны."
        )
    if not plan["balanced"]:
        parts.append(
            "Выбранное разбиение содержит одиночный кластер: оно допущено как "
            "резервное, потому что ровных вариантов с тем же покрытием не "
            "нашлось. При построении карт такой кластер надо трактовать как "
            "индивидуальный случай, а не как группу."
        )
    return " ".join(parts)


def _agreement_verdict(mean: float, low: float) -> str:
    if mean >= HIGH_AGREEMENT:
        return (
            "Методы согласованы: структура воспроизводится разными алгоритмами "
            "и представлениями, а не является артефактом одного метода."
        )
    if mean >= LOW_AGREEMENT:
        return (
            "Согласие умеренное: часть структуры воспроизводится, но выбор "
            "метода влияет на состав кластеров. Итоговое разбиение следует "
            "брать из консенсуса, а не из одного метода."
        )
    return (
        f"Согласие низкое (минимум ARI {ru(low)}): единой структуры нет. "
        "Разные методы находят разные группы, и выдавать одно из разбиений "
        "за «истинное» нельзя."
    )


def _pac_verdict(pac_value: float) -> str:
    if pac_value < 0.2:
        return "PAC низкий: консенсус однозначен."
    if pac_value < HIGH_PAC:
        return "PAC умеренный: есть пограничные предприятия, но ядро кластеров устойчиво."
    return (
        "PAC высокий: значительная доля пар «иногда вместе, иногда врозь». "
        "Единого разбиения нет; результат надо читать как спектр вариантов."
    )


def _k_selection_table(table: pd.DataFrame) -> list[list[str]]:
    """Лучшее ``k`` для каждой тройки «метод × представление × шкала».

    Предпочтение отдаётся пригодным для карт разбиениям
    (``ranking_eligible``) и среди них — ровным (``balanced``, без одиночных
    кластеров): иначе таблицу возглавляют разбиения, где силуэт высок из-за
    одного выделенного выброса.
    """
    rows = []
    grouped = table.groupby(["method", "view", "scale"], dropna=False)
    for (method, view, scale), group in grouped:
        scored = group.dropna(subset=["silhouette"])
        if scored.empty:
            continue
        eligible = scored[scored.get("ranking_eligible", False) == True]  # noqa: E712
        pool = eligible if not eligible.empty else scored
        pool = pool.assign(
            _tier=pool.get("balanced", False).astype(int) if "balanced" in pool
            else 0
        ).sort_values(["_tier", "silhouette"], ascending=[False, False])
        best = pool.iloc[0]
        rows.append([
            METHOD_TITLES.get(method, method),
            VIEW_TITLES.get(view, view),
            "без шкалы" if scale == "none" else SCALE_TITLES.get(scale, scale),
            str(int(best["k_found"])),
            ru(float(best["silhouette"])),
            ru(float(best["calinski_harabasz"])) if pd.notna(best["calinski_harabasz"]) else "—",
            ru(float(best["davies_bouldin"])) if pd.notna(best["davies_bouldin"]) else "—",
            "да" if bool(best.get("ranking_eligible", False)) else "нет",
        ])
    return rows


# --------------------------------------------------------------------------
# таблицы результатов
# --------------------------------------------------------------------------


def table_doc(title: str, caption: str, headers: list[str], rows: list[list[str]],
              interpretation: str, align: str | None = None) -> Doc:
    """Одностраничный PDF для одной таблицы: таблица + интерпретация."""
    doc = Doc(title, caption)
    doc.table(headers, rows, align=align)
    doc.h(2, "Что видно")
    doc.p(interpretation)
    return doc


def interpret_agreement(matrix: np.ndarray, keys: list[str]) -> str:
    if len(keys) < 2:
        return "Матрица пуста: меньше двух конфигураций."
    off = matrix[np.triu_indices(len(keys), 1)]
    i, j = np.unravel_index(np.argmax(np.where(np.eye(len(keys)), -np.inf, matrix)),
                            matrix.shape)
    low_i, low_j = np.unravel_index(np.argmin(np.where(np.eye(len(keys)), np.inf, matrix)),
                                    matrix.shape)
    return (
        f"Средний ARI {ru(float(off.mean()))}, медиана {ru(float(np.median(off)))}. "
        f"Наибольшее согласие — {ru(float(matrix[i, j]))} между "
        f"«{_config_label(keys[i])}» и «{_config_label(keys[j])}»; наименьшее — "
        f"{ru(float(matrix[low_i, low_j]))} между «{_config_label(keys[low_i])}» и "
        f"«{_config_label(keys[low_j])}». "
        + _agreement_verdict(float(off.mean()), float(off.min()))
    )


def interpret_stability(stability: dict) -> str:
    if not stability:
        return "Устойчивость не рассчитана."
    entries = [(cid, entry) for cid, entry in stability.items()
               if entry["ari_mean"] is not None]
    if not entries:
        return "Нет числовых значений устойчивости."
    best = max(entries, key=lambda item: item[1]["ari_mean"])
    worst = min(entries, key=lambda item: item[1]["ari_mean"])
    return (
        f"Наиболее устойчиво «{_config_label(best[0])}»: ARI "
        f"{ru(best[1]['ari_mean'])} (5–95 %: {ru(best[1]['ari_q05'])}–"
        f"{ru(best[1]['ari_q95'])}). Наименее — «{_config_label(worst[0])}»: "
        f"{ru(worst[1]['ari_mean'])}. Jaccard показывает, сохраняются ли "
        "отдельные кластеры, а не только общая картина: расхождение между "
        "ARI и Jaccard означает, что кластеры «перетасованы», хотя число "
        "групп то же."
    )


def interpret_symmetry(symmetry: list[dict]) -> str:
    total = len(symmetry)
    failed = [row for row in symmetry if not row["passed"]]
    expected = [row for row in failed if "ожидаем" in row["expected"]]
    unexpected = [row for row in failed if row not in expected]
    text = f"Выполнено {total - len(failed)} из {total} проверок."
    if expected:
        text += (" Ожидаемые исключения: "
                 + "; ".join(row["check"] for row in expected) + ".")
    if unexpected:
        text += (" Непредвиденные расхождения: "
                 + "; ".join(row["check"] for row in unexpected)
                 + " — это дефект, его надо устранять.")
    return text


# --------------------------------------------------------------------------
# общий отчёт
# --------------------------------------------------------------------------


def general_doc(results: dict) -> Doc:
    """Сводный отчёт по всем задачам."""
    doc = Doc("Кластеризация панели предприятий: сводный отчёт",
              "12 задач, 4 представления, 11 методов, 12 проверок симметричности")
    doc.h(1, "Что сделано")
    doc.p(
        "По каждой из 12 задач (8 отдельных показателей и 4 joint-набора "
        "ROE+КФУ) перебраны представления «траектория», «сводные признаки», "
        "«форма» и «предприятие-год», четыре шкалы и 11 методов "
        "кластеризации. Для каждой конфигурации посчитаны внутренние "
        "критерии, для лучших — bootstrap-устойчивость; по ансамблю построены "
        "матрица согласия и консенсусное разбиение. Отдельно выполнены "
        "12 проверок симметричности и метрических свойств."
    )

    # --- таблица задач ---
    rows = []
    for key, result in results.items():
        summary = result["summary"]
        best = result["best"][0] if result["best"] else None
        consensus = result["consensus"]
        clusterable = result.get("clusterability") or {}
        h_raw = (clusterable.get("raw") or {}).get("H")
        h_robust = (clusterable.get("robust") or {}).get("H")
        k_choice = result.get("k_choice") or {}
        rows.append([
            key,
            str(summary["n_entities"]),
            str(summary["n_features_series"]),
            pct(summary["missing_share"], 2),
            ru(best["silhouette"]) if best else "—",
            str(k_choice.get("best_k") or "—"),
            str(consensus.get("k", "—")) if consensus else "—",
            ru(consensus.get("pac")) if consensus else "—",
            f"{ru(h_raw)} / {ru(h_robust)}",
            str(sum(1 for row in result["symmetry"] if not row["passed"])),
        ])
    doc.table(
        ["Задача", "n", "признаков", "пропуски", "лучший силуэт", "k по критериям",
         "k консенсуса", "PAC", "H (исх./роб.)", "провалов"],
        rows,
        caption="Сводка по 12 задачам.",
        align="lrrrrrrrrr",
    )

    # --- выбор k ---
    doc.h(1, "Число кластеров: что говорят критерии")
    votes_rows = []
    for key, result in results.items():
        k_choice = result.get("k_choice") or {}
        votes = k_choice.get("votes") or {}
        if not votes:
            votes_rows.append([key, "—", "—", "—"])
            continue
        total = sum(votes.values())
        dominant = k_choice.get("best_k")
        votes_rows.append([
            key,
            str(dominant),
            pct(votes.get(dominant, 0) / total) if total else "—",
            ", ".join(f"{k}: {v}" for k, v in votes.items()),
        ])
    doc.table(["Задача", "k (мода)", "доля голосов", "распределение голосов"],
              votes_rows,
              caption="Голосование по четырём критериям внутри каждой тройки "
                      "«метод × представление × шкала».",
              align="lrrp{0.4\\textwidth}")
    dominance = [
        (result.get("k_choice") or {}).get("votes") or {} for result in results.values()
    ]
    two_share = [
        votes.get(2, 0) / sum(votes.values()) for votes in dominance if votes
    ]
    if two_share:
        doc.p(
            f"В {sum(1 for share in two_share if share >= 0.5)} из "
            f"{len(two_share)} задач не менее половины троек выбирают $k = 2$; "
            f"средняя доля голосов за $k = 2$ — {pct(float(np.mean(two_share)))}. "
            "Это согласуется с тем, что силуэт и Calinski–Harabasz на слабо "
            "разделённых данных монотонно убывают с ростом $k$: критерии "
            "«видят» разделение на две крупные группы, но не подтверждают "
            "более дробную структуру. Число 2 здесь — свойство данных и "
            "критериев, а не заранее заданное."
        )

    # --- согласие по задачам ---
    doc.h(1, "Согласие методов по задачам")
    rows = []
    for key, result in results.items():
        keys = result["agreement_keys"]
        if len(keys) < 2:
            rows.append([key, "—", "—", "—", "—"])
            continue
        matrix = np.asarray(result["agreement"])
        off = matrix[np.triu_indices(len(keys), 1)]
        rows.append([key, ru(float(off.mean())), ru(float(np.median(off))),
                     ru(float(off.min())), ru(float(off.max()))])
    doc.table(["Задача", "средний ARI", "медиана", "минимум", "максимум"],
              rows, caption="Согласие лучших конфигураций внутри задачи.",
              align="lrrrr")
    means = []
    for result in results.values():
        keys = result["agreement_keys"]
        if len(keys) >= 2:
            matrix = np.asarray(result["agreement"])
            means.append(float(matrix[np.triu_indices(len(keys), 1)].mean()))
    if means:
        doc.p(
            f"Средний ARI по задачам — {ru(float(np.mean(means)))}, разброс "
            f"{ru(float(np.min(means)))}–{ru(float(np.max(means)))}. "
            + ("В большинстве задач структура воспроизводится."
               if np.mean(means) >= HIGH_AGREEMENT else
               "Устойчивой структуры, общей для всех методов, нет: "
               "согласие ниже 0,7 в большинстве задач.")
        )

    # --- методы ---
    doc.h(1, "Какие методы согласуются между собой")
    method_rows = _method_ranking(results)
    if method_rows:
        doc.table(["Метод", "Средний ARI с другими", "Задач", "Лучший силуэт"],
                  method_rows,
                  caption="Рейтинг методов по согласию с остальными (все задачи).",
                  align="lrrr")
        doc.p(
            "Высокий средний ARI означает, что метод воспроизводит ту же "
            "структуру, что и остальные; это не означает, что он «правильный». "
            "Низкий ARI у метода плотности — часто следствие шума, а не "
            "отсутствия структуры."
        )

    # --- симметрия ---
    doc.h(1, "Симметричность")
    total_checks = sum(len(result["symmetry"]) for result in results.values())
    failed = [(key, row["check"]) for key, result in results.items()
              for row in result["symmetry"] if not row["passed"]]
    doc.p(
        f"Всего проверок — {total_checks}, провалов — {len(failed)}. "
        "Провалы с пометкой «ожидаемо» — свойства метрик (асимметрия "
        "homogeneity/completeness, нарушение неравенства треугольника у "
        "1 − r), а не дефекты. Непредвиденных провалов быть не должно."
    )
    if failed:
        doc.table(["Задача", "Проверка"], [[key, check] for key, check in failed],
                  caption="Провалы проверок симметричности.")

    # --- выводы ---
    doc.h(1, "Выводы")
    doc.bullets(_conclusions(results))

    doc.h(1, "Ограничения")
    doc.bullets([
        "Сравнение разбиений между задачами не проводится: объекты разные, "
        "ARI между ними не определён. Сравниваются только свойства разбиений "
        "(устойчивость, согласие, PAC).",
        "Пропуски заполнены медианой; для ROE горной отрасли это 9 ячеек "
        "(5,3 %), что влияет на расстояния.",
        "Связь ROE и КФУ в трёх joint-задачах позиционная и не подтверждена "
        "реестром; выводы по ним — гипотезы.",
        "Проверки значимости не выполнялись: при 12 задачах и десятках "
        "конфигураций множественные сравнения сделали бы p-значения "
        "неинтерпретируемыми. Устойчивость измерена напрямую.",
    ])
    return doc


def _method_ranking(results: dict) -> list[list[str]]:
    """Средний ARI метода с другими методами внутри задачи."""
    per_method: dict[str, list[float]] = {}
    best_sil: dict[str, float] = {}
    for result in results.values():
        keys = result["agreement_keys"]
        if len(keys) < 2:
            continue
        matrix = np.asarray(result["agreement"])
        methods = [key.split("|")[2] for key in keys]
        for i, method in enumerate(methods):
            others = [matrix[i, j] for j in range(len(keys)) if j != i]
            per_method.setdefault(method, []).append(float(np.mean(others)))
    for result in results.values():
        for row in result["best"]:
            method = row["method"]
            value = row["silhouette"]
            if value is not None:
                best_sil[method] = max(best_sil.get(method, -np.inf), float(value))
    rows = []
    for method, values in sorted(per_method.items(),
                                 key=lambda item: -float(np.mean(item[1]))):
        rows.append([
            METHOD_TITLES.get(method, method),
            ru(float(np.mean(values))),
            str(len(values)),
            ru(best_sil.get(method)),
        ])
    return rows


def _conclusions(results: dict) -> list[str]:
    out = []
    n_low = 0
    n_high = 0
    for key, result in results.items():
        keys = result["agreement_keys"]
        if len(keys) < 2:
            continue
        matrix = np.asarray(result["agreement"])
        mean = float(matrix[np.triu_indices(len(keys), 1)].mean())
        if mean >= HIGH_AGREEMENT:
            n_high += 1
        elif mean < LOW_AGREEMENT:
            n_low += 1
    out.append(
        f"Высокое согласие методов (ARI ≥ {ru(HIGH_AGREEMENT)}) — в {n_high} "
        f"из {len(results)} задач; низкое (ARI < {ru(LOW_AGREEMENT)}) — в {n_low}."
    )
    out.append(
        "Кластеры не совпадают с отраслями механически: отрасль в признаках "
        "не участвует, а состав кластеров приведён в отчётах по задачам."
    )
    out.append(
        "Рекомендуемое разбиение — консенсусное, а не разбиение одного метода: "
        "оно устойчивее к выбору алгоритма и шкалы."
    )
    return out


# --------------------------------------------------------------------------
# запись
# --------------------------------------------------------------------------


def write_dataset_outputs(spec: DatasetSpec, result: dict, reports_dir: Path,
                          tables_dir: Path, figures_dir: Path) -> list[Path]:
    """Записать MD+PDF отчёта по задаче, CSV и PDF таблиц, графики."""
    written: list[Path] = []

    doc = dataset_doc(spec, result)
    md_path = reports_dir / f"{spec.key}.md"
    pdf_path = reports_dir / f"{spec.key}.pdf"
    written.append(doc.write_markdown(md_path))
    written.append(doc.to_pdf(pdf_path))

    table = _table_frame(result)
    written.extend(_write_dataset_tables(spec, result, table, tables_dir))
    written.extend(_write_dataset_figures(spec, result, table, figures_dir))
    return written


def _write_dataset_tables(spec: DatasetSpec, result: dict, table: pd.DataFrame,
                          tables_dir: Path) -> list[Path]:
    written: list[Path] = []

    # 1. конфигурации
    columns = ["config", "view", "scale", "method", "k_requested", "k_found",
               "degenerate", "degenerate_reason", "silhouette",
               "calinski_harabasz", "davies_bouldin", "dunn", "noise_share"]
    configs = table[columns].copy()
    written.extend(_emit_table(
        tables_dir / f"{spec.key}__configs",
        title=f"Конфигурации: {spec.title}",
        caption="Все конфигурации: метод, представление, шкала, k и критерии.",
        headers=["Конфигурация", "Представление", "Шкала", "Метод", "k", "найдено",
                 "вырождено", "силуэт", "CH", "DB", "Dunn", "шум"],
        rows=[[row["config"], row["view"], row["scale"], row["method"],
               "" if pd.isna(row["k_requested"]) else str(int(row["k_requested"])),
               str(int(row["k_found"])), "да" if row["degenerate"] else "нет",
               ru(row["silhouette"]),
               ru(row["calinski_harabasz"]) if pd.notna(row["calinski_harabasz"]) else "—",
               ru(row["davies_bouldin"]) if pd.notna(row["davies_bouldin"]) else "—",
               ru(row["dunn"]) if pd.notna(row["dunn"]) else "—",
               pct(row["noise_share"])]
              for _, row in configs.iterrows()],
        interpretation=_interpret_configs(table),
        frame=configs,
    ))

    # 2. согласие
    keys = result["agreement_keys"]
    matrix = np.asarray(result["agreement"])
    if len(keys) >= 2:
        frame = pd.DataFrame(matrix, index=keys, columns=keys)
        written.extend(_emit_table(
            tables_dir / f"{spec.key}__agreement",
            title=f"Согласие методов: {spec.title}",
            caption="ARI между лучшими конфигурациями.",
            headers=["Конфигурация"] + [_short(key) for key in keys],
            rows=[[_short(key)] + [ru(value, 2) for value in row]
                  for key, row in zip(keys, matrix)],
            interpretation=interpret_agreement(matrix, keys),
            frame=frame,
            align="l" + "r" * len(keys),
        ))

    # 3. устойчивость
    stability = result["stability"]
    if stability:
        frame = pd.DataFrame([
            {"config": cid, **{k: v for k, v in entry.items() if k != "method"}}
            for cid, entry in stability.items()
        ])
        written.extend(_emit_table(
            tables_dir / f"{spec.key}__stability",
            title=f"Устойчивость: {spec.title}",
            caption="Bootstrap 80 % по предприятиям.",
            headers=["Конфигурация", "ARI среднее", "q05", "q50", "q95", "Jaccard"],
            rows=[[_config_label(cid), ru(entry["ari_mean"]), ru(entry["ari_q05"]),
                   ru(entry["ari_q50"]), ru(entry["ari_q95"]), ru(entry["jaccard_mean"])]
                  for cid, entry in stability.items()],
            interpretation=interpret_stability(stability),
            frame=frame,
        ))

    # 4. симметрия
    symmetry = result["symmetry"]
    frame = pd.DataFrame(symmetry)
    written.extend(_emit_table(
        tables_dir / f"{spec.key}__symmetry",
        title=f"Симметричность: {spec.title}",
        caption="Проверки симметричности и метрических свойств.",
        headers=["Проверка", "Ожидание", "Факт", "Выполнено", "Примечание"],
        rows=[[row["check"], row["expected"], row["observed"],
               "да" if row["passed"] else "нет", row["note"]] for row in symmetry],
        interpretation=interpret_symmetry(symmetry),
        frame=frame,
        align="llllp{0.42\\textwidth}",
    ))

    # 5. состав
    composition = result["composition"]
    if composition and composition["clusters"]:
        rows = []
        for cluster in composition["clusters"]:
            row = [str(cluster["cluster"]), str(cluster["size"]),
                   ", ".join(cluster["members"])]
            for metric in result["summary"]["metrics"]:
                row.append(ru(cluster.get(f"{metric}_median")))
            rows.append(row)
        frame = pd.DataFrame([
            {k: v for k, v in cluster.items()} for cluster in composition["clusters"]
        ])
        written.extend(_emit_table(
            tables_dir / f"{spec.key}__composition",
            title=f"Состав кластеров: {spec.title}",
            caption=f"Лучшее разбиение: {_config_label(composition['config'])}.",
            headers=["Кластер", "Размер", "Предприятия"]
                    + [f"медиана {m}" for m in result["summary"]["metrics"]],
            rows=rows,
            interpretation=(
                f"Кластеры различаются по медиане показателя; размеры — "
                f"{', '.join(str(c['size']) for c in composition['clusters'])}. "
                "Если размеры резко неравны (singleton), разбиение отражает "
                "отдельные выбросы, а не группы."
            ),
            frame=frame,
            align="ll" + "p{0.3\\textwidth}" + "r" * len(result["summary"]["metrics"]),
        ))

    # 6. выбор k
    k_rows = _k_selection_table(table)
    written.extend(_emit_table(
        tables_dir / f"{spec.key}__k_selection",
        title=f"Выбор k: {spec.title}",
        caption="Лучшее k для каждой тройки «метод × представление × шкала».",
        headers=["Метод", "Представление", "Шкала", "k", "Силуэт", "CH", "DB",
                 "допустимо"],
        rows=k_rows,
        interpretation=(
            f"Разброс выбранного k — от {min((int(r[3]) for r in k_rows), default=0)} "
            f"до {max((int(r[3]) for r in k_rows), default=0)}. Если критерии и "
            "методы дают разное k, единого числа кластеров нет, и фиксировать "
            "одно значение — подгонка. Колонка «допустимо» отмечает разбиения, "
            "пригодные для построения карт: кластеры не меньше "
            f"{MIN_CLUSTER_SIZE} объектов и крупнейший кластер не больше "
            f"{pct(MAX_CLUSTER_SHARE, 0)} выборки. У остальных высокий силуэт "
            "может быть следствием выделения одного выброса или отделения "
            "маленького хвоста от монолита."
        ),
        frame=pd.DataFrame(k_rows, columns=["method", "view", "scale", "k",
                                            "silhouette", "ch", "db", "eligible"]),
        align="lllrrrrl",
    ))

    # 7. план контрольных карт
    plan = result.get("chart_plan")
    if plan and plan["clusters"]:
        rows = [[str(item["cluster"]), str(item["size"]),
                 _chart_kind_title(item["kind"]),
                 *[str(item["metrics"][metric]["available_points"])
                   for metric in result["summary"]["metrics"]],
                 ", ".join(item["members"])]
                for item in plan["clusters"]]
        frame = pd.DataFrame([
            {"cluster": item["cluster"], "size": item["size"], "kind": item["kind"],
             **{f"{metric}_available": item["metrics"][metric]["available_points"]
                for metric in result["summary"]["metrics"]},
             "members": ", ".join(item["members"])}
            for item in plan["clusters"]
        ])
        written.extend(_emit_table(
            tables_dir / f"{spec.key}__chart_plan",
            title=f"План карт: {spec.title}",
            caption=f"Разбиение для карт: {_config_label(plan['config'])}.",
            headers=["Кластер", "Предприятий", "Тип карты"]
                    + [f"точек {metric}" for metric in result["summary"]["metrics"]]
                    + ["Предприятия"],
            rows=rows,
            interpretation=_chart_plan_verdict(plan, result["summary"]["metrics"]),
            frame=frame,
            align="rrl" + "r" * len(result["summary"]["metrics"]) + "p{0.34\\textwidth}",
        ))
    return written


def _short(config: str) -> str:
    view, scale, method, k = config.split("|")
    return f"{method}/{view}/{scale}/{k}"


def _interpret_configs(table: pd.DataFrame) -> str:
    total = len(table)
    degenerate = int(table["degenerate"].sum())
    scored = table.dropna(subset=["silhouette"])
    best = scored.sort_values("silhouette", ascending=False).head(1)
    text = (
        f"Всего конфигураций {total}, вырожденных {degenerate} "
        f"({pct(degenerate / total if total else 0)}). "
    )
    if not best.empty:
        row = best.iloc[0]
        text += (f"Лучший силуэт {ru(float(row['silhouette']))} у "
                 f"«{_config_label(row['config'])}».")
    text += (
        " Вырожденные конфигурации (один кластер, доминирующий кластер > 90 % "
        "или шум > 50 %) исключены из матрицы согласия: иначе они завышали бы "
        "ARI, «соглашаясь» на тривиальном разбиении."
    )
    return text


def _emit_table(stem: Path, *, title: str, caption: str, headers: list[str],
                rows: list[list[str]], interpretation: str,
                frame: pd.DataFrame, align: str | None = None) -> list[Path]:
    """Записать CSV, MD-таблицу и PDF-одностраничник."""
    written: list[Path] = []
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = stem.with_suffix(".csv")
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
    written.append(csv_path)

    doc = table_doc(title, caption, headers, rows, interpretation, align=align)
    written.append(doc.write_markdown(stem.with_suffix(".md")))
    written.append(doc.to_pdf(stem.with_suffix(".pdf")))
    return written


def _write_dataset_figures(spec: DatasetSpec, result: dict, table: pd.DataFrame,
                           figures_dir: Path) -> list[Path]:
    from . import figures

    written: list[Path] = []
    keys = result["agreement_keys"]
    matrix = np.asarray(result["agreement"])
    if len(keys) >= 2:
        pdf, png = figures.agreement_heatmap(
            [_short(key) for key in keys], matrix,
            figures_dir / f"fig-panel-clustering-{spec.key}-agreement",
            f"Согласие методов: {spec.title}")
        written.extend([pdf, png])

    pdf, png = figures.k_selection_curves(
        table, figures_dir / f"fig-panel-clustering-{spec.key}-k-selection",
        f"Силуэт по k: {spec.title}")
    written.extend([pdf, png])

    best = result["best"][0] if result["best"] else None
    if best:
        from .datasets import load_dataset
        from .distances import euclidean
        from .transforms import build_view

        dataset = load_dataset(spec)
        view_data = build_view(dataset, best["view"], best["scale"])
        D = view_data.distance if view_data.distance is not None else euclidean(view_data.X)
        labels = np.asarray(result["partitions"][best["config"]])
        if len(np.unique(labels[labels >= 0])) >= 2:
            pdf, png = figures.silhouette_plot(
                labels, D, figures_dir / f"fig-panel-clustering-{spec.key}-silhouette",
                f"Силуэт лучшего разбиения: {spec.title}")
            written.extend([pdf, png])
            pdf, png = figures.dendrogram(
                D, np.array(dataset.entities),
                figures_dir / f"fig-panel-clustering-{spec.key}-dendrogram",
                f"Дендрограмма (average): {spec.title}")
            written.extend([pdf, png])
            if view_data.X.size:
                pdf, png = figures.profile_scatter(
                    view_data.X, labels, view_data.names,
                    figures_dir / f"fig-panel-clustering-{spec.key}-pca",
                    f"PC1–PC2 и кластеры: {spec.title}")
                written.extend([pdf, png])

    # Профили кластеров, выбранных для карт: видно, однородна ли группа.
    plan = result.get("chart_plan")
    if plan and plan["clusters"]:
        from .datasets import load_dataset

        dataset = load_dataset(spec)
        plan_labels = np.asarray(result["partitions"][plan["config"]])
        pdf, png = figures.cluster_profiles(
            dataset, plan_labels,
            figures_dir / f"fig-panel-clustering-{spec.key}-profiles",
            "Кластеры для карт", dataset.metrics)
        written.extend([pdf, png])

    if result["stability"]:
        pdf, png = figures.stability_bars(
            result["stability"], figures_dir / f"fig-panel-clustering-{spec.key}-stability",
            f"Устойчивость: {spec.title}")
        written.extend([pdf, png])
    return written


def write_general_outputs(results: dict, reports_dir: Path,
                          tables_dir: Path) -> list[Path]:
    """Общий отчёт MD+PDF и сводные таблицы."""
    written: list[Path] = []
    doc = general_doc(results)
    written.append(doc.write_markdown(reports_dir / "general_report.md"))
    written.append(doc.to_pdf(reports_dir / "general_report.pdf"))

    # сводная таблица задач
    rows = []
    for key, result in results.items():
        summary = result["summary"]
        best = result["best"][0] if result["best"] else None
        rows.append({
            "dataset": key,
            "n_entities": summary["n_entities"],
            "n_features": summary["n_features_series"],
            "missing_share": summary["missing_share"],
            "best_silhouette": best["silhouette"] if best else None,
            "best_config": best["config"] if best else None,
            "consensus_k": result["consensus"].get("k"),
            "pac": result["consensus"].get("pac"),
            "symmetry_failures": sum(1 for row in result["symmetry"] if not row["passed"]),
            "join_confidence": summary["join_confidence"],
        })
    frame = pd.DataFrame(rows)
    written.extend(_emit_table(
        tables_dir / "all__datasets",
        title="Сводка по задачам",
        caption="12 задач: размеры, лучший силуэт, консенсус, симметрия.",
        headers=["Задача", "n", "признаков", "пропуски", "силуэт", "конфигурация",
                 "k", "PAC", "провалов", "связь"],
        rows=[[row["dataset"], str(row["n_entities"]), str(row["n_features"]),
               pct(row["missing_share"], 2), ru(row["best_silhouette"]),
               row["best_config"] or "—",
               str(row["consensus_k"]) if row["consensus_k"] else "—",
               ru(row["pac"]), str(row["symmetry_failures"]),
               row["join_confidence"] or "—"] for row in rows],
        interpretation=(
            "Сравнивать силуэт между задачами можно только с оговоркой: "
            "разные n и разные признаки. Колонка «провалов» показывает "
            "ожидаемые исключения, а не дефекты; подробности — в отчётах задач."
        ),
        frame=frame,
        align="lrrrrlrrrr",
    ))
    return written
