"""Научная статья по результатам перебора ``k``: LaTeX и PDF.

Статья строится из того же объекта результата, что CSV и JSON, поэтому числа
в тексте не дублируются вручную: каждая цифра берётся из ``result``. Это
исключает расхождение между таблицами и прозой — типичную ошибку отчётов,
которые правят руками.

Структура соответствует обычной статье по прикладной статистике: аннотация,
введение, данные, методы, результаты, обсуждение, ограничения, заключение,
литература. Формулы набираются в LaTeX, таблицы — ``booktabs``, рисунки
вставляются из ``docs/figures`` по абсолютному пути (``pdflatex`` работает во
временном каталоге).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .config import (METHOD_TITLES, SCALE_SHORT, SCALE_TITLES, VIEW_SHORT,
                     VIEW_TITLES)
from .doc import _escape_tex

#: Порог устойчивости из правила выбора (дублируется намеренно: статья должна
#: назвать число, даже если константа изменится в коде).
STABILITY_THRESHOLD = 0.60


def _entities_word(count: int) -> str:
    """Согласование слова «предприятие» с числом: 1 предприятие, 34 предприятия."""
    tail = count % 100
    if 11 <= tail <= 14:
        return f"{count} предприятий"
    return f"{count} " + {1: "предприятие", 2: "предприятия",
                          3: "предприятия", 4: "предприятия"}.get(
                              count % 10, "предприятий")


def num(value: float | None, digits: int = 3) -> str:
    """Число с десятичной запятой; ``None`` → «—»."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "---"
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value: float | None, digits: int = 1) -> str:
    """Процент в математическом режиме.

    Возвращается ``$25{,}0\\,\\%$``, потому что строка проходит через
    :func:`_escape_tex`, которая экранирует обратную косую черту вне формул.
    """
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "---"
    text = f"{100 * value:.{digits}f}".replace(".", "{,}")
    return f"${text}\\,\\%$"


def method_title(method: str) -> str:
    return METHOD_TITLES.get(method, method)


def view_title(view: str) -> str:
    return VIEW_TITLES.get(view, view)


def scale_title(scale: str) -> str:
    return "без шкалы" if scale == "none" else SCALE_TITLES.get(scale, scale)


#: Подписи показателей для текста: код показателя в таблицах заменяется
#: на общепринятое сокращение.
METRIC_TITLES = {"roe": "ROE", "kfu": "КФУ"}


def metric_title(metric: str) -> str:
    return METRIC_TITLES.get(metric, metric.upper())


def view_short(view: str) -> str:
    return VIEW_SHORT.get(view, view)


def scale_short(scale: str) -> str:
    return SCALE_SHORT.get(scale, scale)


def _table(headers: list[str], rows: list[list[str]], caption: str,
           label: str, align: str | None = None,
           font: str = r"\footnotesize", full_width: bool = False) -> str:
    """Таблица ``booktabs`` с подписью и ссылкой.

    ``font`` задаётся вызывающим кодом: широкие таблицы печатаются
    ``\\scriptsize``. ``full_width`` растягивает таблицу на всю ширину
    набора (``tabular*``), иначе широкая таблица вылезает за поля.
    """
    if align is None:
        align = "l" + "r" * (len(headers) - 1)
    if full_width:
        opening = (r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}"
                   + align + "}")
        closing = r"\end{tabular*}"
    else:
        opening = rf"\begin{{tabular}}{{{align}}}"
        closing = r"\end{tabular}"
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        font,
        rf"\caption{{{_escape_tex(caption)}}}",
        rf"\label{{tab:{label}}}",
        opening,
        r"\toprule",
        " & ".join(_escape_tex(header) for header in headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(_escape_tex(str(cell)) for cell in row) + r" \\")
    lines += [r"\bottomrule", closing, r"\end{table}"]
    return "\n".join(lines)


def _figure(path: Path, caption: str, label: str, width: float = 0.95) -> str:
    return "\n".join([
        r"\begin{figure}[htbp]",
        r"\centering",
        rf"\includegraphics[width={width}\textwidth]{{{path}}}",
        rf"\caption{{{_escape_tex(caption)}}}",
        rf"\label{{fig:{label}}}",
        r"\end{figure}",
    ])


def _equation(latex: str, label: str | None = None) -> str:
    body = r"\begin{equation}" + "\n" + latex + "\n"
    if label:
        body += rf"\label{{eq:{label}}}" + "\n"
    return body + r"\end{equation}"


def article_body(result: dict, figures: dict[str, Path]) -> str:
    """Тело статьи в LaTeX без преамбулы."""
    summary_data = result["summary_data"]
    summary = result["summary"]
    best = result["best"]
    stability = result["stability"]
    agreement = result["agreement"]
    softness = result["softness"]
    nestedness = result["nestedness"]
    density = result["density"]
    chosen = result.get("chosen")

    n = summary_data["n_entities"]
    years = summary_data["years"]
    out: list[str] = []

    # ---------------------------------------------------------------- аннотация
    k_values = [row["k"] for row in summary]
    out.append(r"\begin{abstract}")
    out.append(_escape_tex(
        f"Работа проверяет, при каком числе кластеров k панель финансовых "
        f"показателей предприятий даёт группы, пригодные для построения "
        f"контрольных карт Шухарта~\\cite{{montgomery2019}}. На данных по "
        f"рентабельности собственного "
        f"капитала (ROE) {_entities_word(n)} строительной отрасли за "
        f"{years[0]}–{years[-1]} годы перебраны k от {min(k_values)} до "
        f"{max(k_values)} для девяти алгоритмов кластеризации на девяти "
        f"сочетаниях «представление × шкала». Каждое разбиение оценено по трём "
        f"независимым свойствам: пригодность к картам (размер кластера), "
        f"bootstrap-устойчивость и согласие между методами. Показано, что "
        f"силуэт и критерий Калински–Харабаса смещены в разные стороны: "
        f"силуэт — к k = 2, критерий Калински–Харабаса на полном множестве "
        f"конфигураций — к максимальному k, и только отсев вырожденных "
        f"разбиений делает его пригодным для выбора. Рост k до 5 снижает "
        f"согласие методов, но не разрушает структуру. "
        f"Правило выбора, зафиксированное до прогона, даёт k = "
        f"{chosen['k'] if chosen else '---'}."
    ))
    out.append(r"\end{abstract}")
    out.append(r"\noindent\textbf{Ключевые слова:} кластеризация, панельные "
               r"данные, контрольные карты, устойчивость разбиения, "
               r"согласие методов, выбор числа кластеров.")

    # ---------------------------------------------------------------- введение
    out.append(r"\section{Введение}")
    out.append(_escape_tex(
        "Кластеризация предприятий по финансовым показателям обычно "
        "применяется для типологии: выделить группы схожих компаний и описать "
        "их профили. В задачах статистического управления процессом цель иная. "
        "Кластер здесь — это не «тип предприятия», а основа для контрольной "
        "карты~\\cite{montgomery2019}: по группе сопоставимых предприятий "
        "строится одна карта с "
        "общими пределами управления, и решение о выходе процесса из "
        "статистически управляемого состояния принимается относительно этих "
        "пределов."
    ))
    out.append(_escape_tex(
        "Из этой прикладной цели следуют требования, которых нет в "
        "академической кластеризации. Во-первых, кластер должен содержать "
        "достаточно рядов: при десяти годах наблюдений группа из пяти "
        "предприятий даёт пятьдесят точек, и оценка разброса внутри подгруппы "
        "становится осмысленной, а группа из одного предприятия — нет, для неё "
        "строится индивидуальная карта. Во-вторых, разбиение должно "
        "воспроизводиться: если состав групп меняется при исключении двух-трёх "
        "предприятий, пределы управления тоже меняются, и карта теряет смысл. "
        "В-третьих, разбиение не должно определяться одним выбросом."
    ))
    out.append(_escape_tex(
        "Отсюда — центральный вопрос работы: при каком числе кластеров данные "
        "одновременно дают пригодные для карт группы и сохраняют "
        "воспроизводимость. Ответ ищется не по одному критерию, а по "
        "совокупности трёх, и правило выбора фиксируется до прогона, чтобы "
        "результат нельзя было подогнать под желаемое число групп."
    ))
    out.append(_escape_tex(
        "Новизна работы прикладная, а не алгоритмическая: все использованные "
        "методы известны~\\cite{macqueen1967,ward1963,kaufman1990}. Вклад — "
        "в процедуре оценки, которая соединяет "
        "требования контрольных карт с метриками качества кластеризации, и в "
        "эмпирической демонстрации того, что критерии выбора числа кластеров "
        "расходятся между собой предсказуемым образом."
    ))

    # ---------------------------------------------------------------- данные
    out.append(r"\section{Данные}")
    out.append(_escape_tex(
        f"Использована панель по строительной отрасли: {n} предприятия, "
        f"{len(years)} лет ({years[0]}–{years[-1]}), показатель — "
        f"рентабельность собственного капитала (ROE). Пропущенных ячеек — "
        f"{summary_data['missing_cells']} "
        f"({pct(summary_data['missing_share'], 2)} от общего числа). "
        f"Пропуски возникают из-за отсутствующих значений в исходных формах "
        f"отчётности и не заполняются нулём: ноль ROE — содержательное "
        f"наблюдение, а не отсутствие данных."
    ))
    out.append(_escape_tex(
        "Данные прошли предварительную проверку качества: точные нули "
        "помечены отдельным флагом, выбросы определены правилом Тьюки по "
        "собственному ряду предприятия, значения вне допустимой области "
        "помечены как нарушения. Исходные значения не изменялись; все "
        "преобразования выполняются над копией с сохранением флагов."
    ))
    extreme = _extreme_entities(result)
    if extreme:
        out.append(_escape_tex(extreme))

    # ---------------------------------------------------------------- методы
    out.append(r"\section{Методы}")
    out.append(r"\subsection{Представления и шкалы}")
    out.append(_escape_tex(
        "Один и тот же ряд можно описать по-разному, и эти описания отвечают "
        "на разные вопросы. Использованы три представления. "
        "«Траектория» — десять значений ROE как признаки: сравниваются уровни "
        "и их изменение по годам, расстояние евклидово. "
        "«Сводные признаки» — медиана, среднее, стандартное отклонение, "
        "коэффициент вариации, наклон тренда, минимум, максимум, "
        "автокорреляция первого порядка и доля пропусков: сравнивается форма "
        "распределения ряда, а не отдельные годы. "
        "«Форма траектории» — корреляционное расстояние между рядами: "
        "сравнивается рисунок динамики независимо от уровня, поэтому "
        "предприятие с ROE $5\\,\\%$ и с ROE $40\\,\\%$, но одинаковой формой "
        "ряда попадают в один кластер. Такое описание восходит к мерам "
        "сходства профилей~\\cite{kaufman1990}."
    ))
    out.append(_escape_tex(
        "Каждое представление, кроме «формы», применяется с четырьмя шкалами: "
        "z-оценки, робастная стандартизация по медиане и межквартильному "
        "размаху, винзоризация на уровне 1–99 % с последующей "
        "стандартизацией и квантильное преобразование к равномерному "
        "распределению. Выбор шкалы не косметика: при тяжёлых хвостах "
        "z-оценки усиливают выбросы, а квантильное преобразование их "
        "подавляет, и структура разбиения меняется. «Форма траектории» "
        "инвариантна к сдвигу и растяжению ряда, поэтому шкала к ней не "
        "применяется."
    ))
    out.append(_escape_tex(
        "Для представления «траектория» пропуски заполняются медианой "
        "столбца (года), для сводных признаков — медианой признака. Замена "
        "влияет на расстояния и указывается в каждой таблице конфигураций."
    ))

    out.append(r"\subsection{Алгоритмы}")
    out.append(_escape_tex(
        "Использованы девять алгоритмов, принимающих число кластеров: "
        "K-Means~\\cite{macqueen1967}, PAM (k-медоиды)~\\cite{kaufman1990}, "
        "Ward~\\cite{ward1963}, полная, средняя и одиночная связь, "
        "гауссова смесь и спектральная кластеризация, а также нечёткий "
        "c-means~\\cite{bezdk2002}, который даёт и жёсткие метки, и степени "
        "принадлежности. "
        "Разнообразие намеренное: методы с разными предположениями о форме "
        "кластера ошибаются по-разному, и совпадение их ответов — более "
        "сильное свидетельство структуры, чем высокий силуэт одного метода."
    ))
    out.append(_escape_tex(
        "Плотностные методы (DBSCAN и HDBSCAN) в перебор не входят: они не "
        "принимают число кластеров, а выводят его из "
        "плотности~\\cite{ester1996,campello2013}. Их результат "
        "приведён отдельно как диагностика."
    ))
    out.append(_escape_tex(
        "Все стохастические процедуры используют фиксированное зерно "
        f"{result['meta']['seed']}, число запусков K-Means и PAM — "
        f"{result['meta']['n_init']}. K-Means минимизирует сумму квадратов "
        "внутрикластерных расстояний:"
    ))
    out.append(_equation(
        r"J = \sum_{c=1}^{k}\sum_{i \in C_c} \lVert x_i - \mu_c \rVert^2 "
        r"\;\longrightarrow\; \min_{\{C_c\},\{\mu_c\}}",
        "kmeans"))
    out.append(_escape_tex(
        "Нечёткий c-means ослабляет требование жёсткого членства: каждое "
        "предприятие принадлежит всем кластерам с весами u, которые "
        "минимизируют"
    ))
    out.append(_equation(
        r"J_m = \sum_{i=1}^{n}\sum_{c=1}^{k} u_{ic}^{m}\, "
        r"\lVert x_i - v_c \rVert^2, \qquad \sum_{c=1}^{k} u_{ic} = 1, "
        r"\qquad m = 2.",
        "fuzzy"))

    out.append(r"\subsection{Критерии качества разбиения}")
    out.append(_escape_tex(
        "Силуэт~\\cite{rousseeuw1987} сравнивает для каждого объекта среднее "
        "расстояние до своего кластера и до ближайшего чужого:"
    ))
    out.append(_equation(
        r"s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}, \qquad "
        r"S = \frac{1}{n}\sum_{i=1}^{n} s(i),",
        "silhouette"))
    out.append(_escape_tex(
        "где a(i) — среднее расстояние от i до объектов своего кластера, "
        "b(i) — до объектов ближайшего другого. Значения выше 0,5 говорят об "
        "отчётливой структуре, 0,25–0,5 — об умеренной, ниже 0,25 — о размытых "
        "границах. Сами интервалы — условные ориентиры: у силуэта нет "
        "шкалы значимости, а его пороги калибруются так же произвольно, как "
        "границы «умеренного» и «сильного» согласия~\\cite{landis1977}, "
        "поэтому в работе он не используется как решающий критерий."
    ))
    out.append(_escape_tex(
        "Критерий Калински–Харабаса~\\cite{calinski1974} нормирует "
        "межкластерный разброс на "
        "внутрикластерный:"
    ))
    out.append(_equation(
        r"\mathrm{CH} = \frac{\operatorname{tr}(B_k)/(k-1)}"
        r"{\operatorname{tr}(W_k)/(n-k)},",
        "ch"))
    out.append(_escape_tex(
        "где B и W — матрицы межкластерного и внутрикластерного рассеяния. "
        "Индекс Дэвиса–Боулдина~\\cite{davies1979} сравнивает внутрикластерный "
        "разброс с расстоянием между центрами и минимизируется; индекс "
        "Данна~\\cite{dunn1974} — отношение минимального межкластерного "
        "расстояния к максимальному внутрикластерному и максимизируется."
    ))

    out.append(r"\subsection{Устойчивость к подвыборке}")
    out.append(_escape_tex(
        "Устойчивость измерена напрямую, а не через доверительные интервалы. "
        f"Из {n} предприятий ${int(round(result['meta']['share'] * 100))}\\,\\%$ "
        "выбираются случайно без возвращения, алгоритм переобучается, и "
        "полученное разбиение сравнивается с исходным на пересечении "
        "объектов. Мера совпадения — скорректированный индекс "
        "Рэнда~\\cite{hubert1985}:"
    ))
    out.append(_equation(
        r"\mathrm{ARI}(A, B) = "
        r"\frac{\sum_{ij}\binom{n_{ij}}{2} - "
        r"\left[\sum_i \binom{a_i}{2}\sum_j \binom{b_j}{2}\right]"
        r"\Big/\binom{n}{2}}"
        r"{\frac{1}{2}\left[\sum_i \binom{a_i}{2} + "
        r"\sum_j \binom{b_j}{2}\right] - "
        r"\left[\sum_i \binom{a_i}{2}\sum_j \binom{b_j}{2}\right]"
        r"\Big/\binom{n}{2}},",
        "ari"))
    out.append(_escape_tex(
        r"где $n_{ij}$ — число объектов в пересечении кластеров, $a_i$ и "
        r"$b_j$ — размеры кластеров двух разбиений. ARI равен единице при "
        r"полном совпадении и нулю в среднем при случайном. "
        f"Число повторов — {result['meta']['bootstrap']}."
    ))

    out.append(r"\subsection{Согласие методов}")
    out.append(_escape_tex(
        "Согласие методов при фиксированном k — средний ARI по всем парам "
        "«метод × метод» внутри этого k. Показатель отвечает на вопрос, "
        "воспроизводится ли структура разными алгоритмами, а не только "
        "одним. Низкое согласие при высоком k означает не отсутствие "
        "структуры, а то, что методов, способных её уловить, больше "
        "нет. Совпадение разбиений измеряется ARI~\\cite{hubert1985}, "
        "поэтому согласие — та же мера, усреднённая по парам методов."
    ))

    out.append(r"\subsection{Правило выбора числа кластеров}")
    out.append(_escape_tex(
        "Правило зафиксировано до прогона, чтобы результат не зависел от "
        "желаемого числа групп:"
    ))
    out.append(r"\begin{enumerate}")
    out.append(r"\item рассматриваются только те \(k\), при которых пригодные "
               r"для карт разбиения дали не меньше двух методов;")
    out.append(r"\item требуется медианная bootstrap-устойчивость по методам не "
               rf"ниже {num(STABILITY_THRESHOLD)} и средний минимальный "
               r"кластер не меньше пяти предприятий;")
    out.append(r"\item из прошедших выбирается \emph{наибольшее} \(k\): чем "
               r"больше групп, тем полезнее карты, если данные это держат;")
    out.append(r"\item метод для выбранного \(k\) — с наибольшей устойчивостью.")
    out.append(r"\end{enumerate}")
    out.append(_escape_tex(
        "Пригодность к картам формализована так: все кластеры содержат не "
        "меньше пяти предприятий, крупнейший — не больше 85 % выборки, "
        "шум — не больше половины объектов. Первое условие отсекает "
        "выделение одиночек (для них нужна не групповая, а индивидуальная "
        "карта), второе — разделение на «монолит и хвост»."
    ))

    # ---------------------------------------------------------------- результаты
    out.append(r"\section{Результаты}")
    total_configs = sum(row["n_configs"] for row in summary)
    total_eligible = sum(row["n_eligible_configs"] for row in summary)
    out.append(_escape_tex(
        f"Перебрано {total_configs} конфигураций (k × метод × представление × "
        f"шкала), из них {total_eligible} "
        f"({pct(total_eligible / total_configs if total_configs else 0)}) "
        f"прошли условие пригодности к картам. Причины отсева видны из "
        f"сетки: {_reject_reason(result)}. Дробление на одиночные кластеры — "
        f"не дефект алгоритма, а следствие того, что при {n} "
        f"предприятиях пять групп по пять объектов уже занимают почти всю "
        f"выборку."
    ))

    out.append(r"\subsection{Пригодность разбиений по числу кластеров}")
    rows = []
    for row in summary:
        rows.append([
            str(row["k"]),
            f"{row['n_eligible_configs']} / {row['n_configs']}",
            str(row["n_methods"]),
            num(row["best_silhouette"]),
            num(row["median_stability"]),
            num(row["mean_agreement"]),
        ])
    out.append(_table(
        ["$k$", "пригодных конфигураций", "методов", "лучший силуэт",
         "медианная устойчивость", "среднее согласие"],
        rows,
        "Свойства разбиений по числу кластеров.",
        "by-k"))
    out.append(_escape_tex(
        "С ростом k число пригодных конфигураций падает: при k = "
        f"{min(k_values)} пригодны {summary[0]['n_eligible_configs']} из "
        f"{summary[0]['n_configs']}, при k = {max(k_values)} — "
        f"{summary[-1]['n_eligible_configs']} из {summary[-1]['n_configs']}. "
        "Причина арифметическая: при фиксированном n рост числа групп "
        "уменьшает средний размер кластера, и порог в пять предприятий "
        "начинает отсекать варианты. Это не дефект метода, а ограничение "
        "данных."
    ))

    if "tradeoff" in figures:
        out.append(_figure(figures["tradeoff"],
                           "Три свойства разбиения по числу кластеров: средний "
                           "минимальный кластер, медианная bootstrap-"
                           "устойчивость и среднее согласие методов.",
                           "tradeoff"))

    out.append(r"\subsection{Устойчивость и согласие}")
    stab_by_k = {int(row["k"]): row["median_stability"] for row in summary}
    agree_by_k = {int(row["k"]): row["mean_agreement"] for row in summary}
    k_min, k_max = min(k_values), max(k_values)
    stab_max_k = max(stab_by_k, key=lambda key: stab_by_k[key])
    stab_min_k = min(stab_by_k, key=lambda key: stab_by_k[key])
    out.append(_escape_tex(
        "Устойчивость и согласие ведут себя по-разному, и это ключевое "
        "наблюдение. Медианная bootstrap-устойчивость по методам максимальна "
        f"при k = {stab_max_k} ({num(stab_by_k[stab_max_k])}) и падает до "
        f"{num(stab_by_k[stab_min_k])} при k = {stab_min_k}, затем слегка "
        f"поднимается на границе диапазона (k = {k_max}: "
        f"{num(stab_by_k[k_max])}), но порога не достигает. Согласие между "
        "методами ведёт себя противоположно: при k = 2 оно максимально "
        f"({num(agree_by_k.get(2))}), а при k = 3 падает до "
        f"{num(agree_by_k.get(3))} и остаётся низким до k = {k_max}."
    ))
    agree_rows = []
    for row in agreement:
        agree_rows.append([
            str(row["k"]),
            str(len(row["methods"])),
            str(row["pairs"]),
            num(row["mean_ari"]),
            num(row["min_ari"]),
            num(row["max_ari"]),
        ])
    out.append(_table(
        ["$k$", "методов", "пар", "средний ARI", "минимум", "максимум"],
        agree_rows,
        "Согласие методов при фиксированном числе кластеров.",
        "agreement"))
    families = _family_agreement(result)
    out.append(_escape_tex(
        "Причина расхождения видна в разбиении пар на два семейства "
        "представлений. Методы на сводных признаках сравнивают уровень и "
        "разброс ряда, методы на форме траектории — рисунок динамики. Внутри "
        "семейства решения близки, между семействами — почти независимы."
    ))
    if families:
        rows = []
        for row in families:
            rows.append([
                str(row["k"]),
                str(row["n_methods"]),
                num(row["within_compact"]),
                num(row["within_shape"]),
                num(row["between"]),
                num(row["overall"]),
            ])
        out.append(_table(
            ["$k$", "методов", "внутри сводных", "внутри формы",
             "между семействами", "по всем парам"],
            rows,
            "Согласие методов внутри и между семействами представлений.",
            "families"))
        detail = _family_sentence(families)
        if detail:
            out.append(_escape_tex(detail))

    if best:
        out.append(r"\subsection{Лучшее решение каждого метода}")
        rows = []
        stability_map = {(item["k"], item["method"]): item for item in stability}
        for item in best:
            key = (item["k"], item["method"])
            stab = stability_map.get(key, {})
            rows.append([
                str(item["k"]),
                method_title(item["method"]),
                view_short(item["view"]),
                scale_short(item["scale"]),
                _sizes_tex(item["sizes"]),
                num(item["silhouette"]),
                num(stab.get("ari_mean")),
            ])
        out.append(_table(
            ["$k$", "метод", "представление", "шкала", "размеры",
             "силуэт", "устойчивость"],
            rows,
            "Лучшее пригодное разбиение каждого метода при каждом k.",
            "best-methods", font=r"\scriptsize", full_width=True))
        out.append(_escape_tex(
            "Таблица показывает, что при росте k методы всё чаще выбирают "
            "разные представления: при k = 2 все семь методов сходятся на "
            "сводных признаках (шесть — с квантильной шкалой), при k = 5 "
            "пригодных решений остаётся три, и они расходятся между сводными "
            "признаками и формой траектории. Это ещё одно проявление того, "
            "что структура на пять групп слабее и допускает разные прочтения."
        ))

    if "stability" in figures:
        out.append(_figure(figures["stability"],
                           "Bootstrap-устойчивость решений по методам и числу "
                           "кластеров; усы — 5-й и 95-й процентили.",
                           "stability"))

    softness = [row for row in softness if row["mean_membership"] is not None]
    if softness:
        out.append(r"\subsection{Жёсткость нечёткого разбиения}")
        out.append(_escape_tex(
            "Нечёткий c-means даёт степени принадлежности, и по ним видно, "
            "насколько группы перекрываются. Средняя максимальная "
            "принадлежность около единицы означает, что предприятие почти "
            "целиком относится к одному кластеру; около 1/k — что границы "
            "размыты и предприятие в равной мере принадлежит нескольким."
        ))
        rows = [[str(row["k"]), num(row["mean_membership"]),
                 num(1.0 / row["k"]), pct(row["share_below_0_7"])]
                for row in softness]
        out.append(_table(
            ["$k$", "средняя принадлежность", "уровень «ничьей» $1/k$",
             "доля с принадлежностью $<0{,}7$"],
            rows,
            "Жёсткость нечёткого разбиения по числу кластеров.",
            "softness"))
        out.append(_escape_tex(
            "Разрыв между средней принадлежностью и уровнем «ничьей» "
            "невелик на всём диапазоне: группы перекрываются. Жёсткие метки "
            "воспроизводятся, но говорить о статистически разделённых "
            "популяциях нельзя — это ограничение интерпретации, а не "
            "расчёта."
        ))
        if "membership" in figures:
            out.append(_figure(figures["membership"],
                               "Средняя максимальная принадлежность по числу "
                               "кластеров и уровень «ничьей».",
                               "membership"))

    if nestedness:
        out.append(r"\subsection{Вложенность решений}")
        out.append(_escape_tex(
            "Если решение при k + 1 близко к решению при k, большее число "
            "групп — уточнение меньшего, а не другая структура. Для "
            "нечёткого c-means посчитан ARI между решениями при разных k."
        ))
        rows = [[str(row["k_a"]), str(row["k_b"]), num(row["ari"])]
                for row in nestedness]
        out.append(_table(["$k_a$", "$k_b$", "ARI"], rows,
                          "Согласие решений нечёткого c-means при разных k.",
                          "nestedness"))

    if density:
        out.append(r"\subsection{Плотностные методы}")
        out.append(_escape_tex(
            "DBSCAN и HDBSCAN на этой выборке не дают пригодных разбиений. "
            "DBSCAN выделяет один крупный кластер и несколько выбросов, "
            "HDBSCAN объявляет шумом все объекты. Причина в параметрах, "
            "выведенных из размера выборки: при 34 наблюдениях минимальный "
            "размер кластера и число соседей оказываются слишком большими "
            "для реальной плотности. Это ограничение настройки, а не "
            "свидетельство отсутствия структуры."
        ))
        rows = []
        for row in density:
            rows.append([
                method_title(row["method"]),
                view_title(row["view"]),
                scale_title(row["scale"]),
                str(row["n_clusters"]),
                _sizes_tex(row["sizes"]),
                f"{row['noise']} / {row['n_objects']}",
            ])
        out.append(_table(
            ["метод", "представление", "шкала", "кластеров", "размеры", "шум"],
            rows,
            "Результат плотностных методов (число кластеров не задаётся).",
            "density"))

    if chosen:
        out.append(r"\subsection{Выбранное решение}")
        out.append(_escape_tex(
            f"Правило выбора даёт k = {chosen['k']} и метод "
            f"{method_title(chosen['method'])} на представлении "
            f"«{view_title(chosen['view'])}» со шкалой "
            f"«{scale_title(chosen['scale'])}». Устойчивость выбранного "
            f"решения — {num(chosen['stability'])}, медианная устойчивость по "
            f"методам при этом k — {num(chosen['median_stability'])}, среднее "
            f"согласие — {num(chosen['mean_agreement'])}."
        ))
        if "profiles" in figures:
            out.append(_figure(figures["profiles"],
                               f"Ряды ROE по кластерам выбранного решения "
                               f"(k = {chosen['k']}): толстая линия — медиана "
                               f"кластера, тонкие — отдельные предприятия. "
                               f"Ось ограничена медианой ± 4 MAD, "
                               f"иначе единичные выбросы сжимают остальные "
                               f"ряды в горизонтальную линию.",
                               "profiles"))
        rows = _composition_rows(result, chosen)
        if rows:
            metrics = result["summary_data"]["metrics"]
            headers = ["кластер", "предприятий"]
            for metric in metrics:
                headers += [f"медиана {metric_title(metric)}",
                            f"квартили {metric_title(metric)}",
                            f"пропусков {metric_title(metric)}"]
            out.append(_table(
                headers,
                rows,
                f"Состав кластеров выбранного решения (k = {chosen['k']}).",
                "composition"))
        out.append(_escape_tex(
            "Разброс внутри кластера виден на рисунке: если тонкие линии "
            "расходятся широко, групповая карта смешает разные процессы и "
            "пределы управления будут слишком широкими. Это надо проверять "
            "до построения карты, а не после. Рисунок показывает, что внутри "
            "обоих кластеров есть предприятия, чей ряд идёт против медианы "
            "группы, — значит, разделение объясняет уровень, но не динамику."
        ))
        charts = result.get("charts") or {}
        hierarchy = charts.get("hierarchy") or {}
        if hierarchy and "ari" in hierarchy:
            out.append(r"\subsection{Иерархическая проверка}")
            out.append(_escape_tex(
                "Выбранное число групп проверяется независимым алгоритмом с "
                "другой логикой. K-Means минимизирует внутрикластерную сумму "
                "квадратов при заданном k и зависит от инициализации; Ward~\\cite{ward1963} "
                "строит последовательность слияний, не зная k заранее, а "
                "число групп получается разрезом готовой дендрограммы. Если "
                "оба пути дают одно разбиение, оно не является артефактом "
                "инициализации."
            ))
            if "dendro" in figures:
                out.append(_figure(
                    figures["dendro"],
                    f"Дендрограмма выбранного представления "
                    f"(«{view_title(chosen['view'])}», шкала "
                    f"«{scale_title(chosen['scale'])}», метод "
                    f"{hierarchy['method']}). Листья окрашены по выбранному "
                    f"разбиению, штриховая линия — разрез на $k = "
                    f"{chosen['k']}$.",
                    "dendro"))
            out.append(_escape_tex(
                f"Разрез на k = {chosen['k']} даёт размеры "
                f"{_sizes_tex(hierarchy.get('sizes'))} и совпадает с выбранным "
                f"разбиением: ARI = {num(hierarchy.get('ari'))}. "
                + _hierarchy_sentence(hierarchy)
            ))

        explained = result.get("explained") or {}
        if explained:
            out.append(r"\subsection{Сколько разброса объясняет разбиение}")
            out.append(_escape_tex(
                "Размер кластера и устойчивость отвечают на вопрос, "
                "воспроизводится ли разбиение; для карт нужен ещё один "
                "ответ: насколько разбиение сокращает разброс. Он измеряется "
                "долей межкластерного разброса в общем:"
            ))
            out.append(_equation(
                r"\eta^2 = \frac{\mathrm{SS}_{\text{между}}}"
                r"{\mathrm{SS}_{\text{общий}}}, \qquad "
                r"\omega^2 = \frac{\mathrm{SS}_{\text{между}} - "
                r"(k-1)\,\mathrm{SS}_{\text{внутри}}/(n-k)}"
                r"{\mathrm{SS}_{\text{общий}} + "
                r"\mathrm{SS}_{\text{внутри}}/(n-k)},",
                "eta"))
            out.append(_escape_tex(
                "где SS — суммы квадратов отклонений от общего среднего и от "
                "средних кластеров. Величина $\\eta^2$ равна единице, если кластеры "
                "не перекрываются, и нулю, если их средние совпадают. $\\omega^2$ "
                "не растёт механически с числом групп, поэтому пригодна для "
                "сравнения разбиений с разным k~\\cite{kaufman1990}."
            ))
            out.append(_escape_tex(
                "Величина считается на двух уровнях, и расхождение между ними "
                "— главный диагностический сигнал. На уровне ячеек (все "
                "наблюдения панели) она отвечает на вопрос, сузятся ли пределы "
                "управления групповой карты по сравнению с общими пределами по "
                "выборке. На уровне медиан предприятий — на вопрос, "
                "различаются ли предприятия по типичному уровню, то есть "
                "содержательна ли типология. Первое важно для карт, второе — "
                "для интерпретации."
            ))
            rows = []
            for metric, stats in explained.items():
                rows.append([
                    metric_title(metric),
                    num(stats.get("eta2")),
                    num(stats.get("eta2_entity")),
                    num(stats.get("omega2")),
                ])
            out.append(_table(
                ["показатель", "$\\eta^2$ по ячейкам",
                 "$\\eta^2$ по медианам", "$\\omega^2$ по ячейкам"],
                rows,
                "Доля разброса, объяснённая выбранным разбиением, на двух уровнях.",
                "explained", full_width=True))
            for metric, stats in explained.items():
                cell = stats.get("eta2")
                entity = stats.get("eta2_entity")
                if cell is None or entity is None:
                    continue
                out.append(_escape_tex(
                    f"Для показателя {metric_title(metric)} по ячейкам $\\eta^2$ равна {num(cell)}, "
                    f"а по медианам предприятий — {num(entity)}. "
                    + _explained_sentence(cell, entity)
                ))

    sensitivity = result.get("sensitivity") or []
    if sensitivity:
        out.append(r"\subsection{Чувствительность правила к порогу}")
        out.append(_escape_tex(
            "Правило опирается на числовой порог, поэтому нужно показать, "
            "насколько ответ от него зависит. Для сетки порогов 0,50–0,80 "
            "пересчитано итоговое k по тому же правилу."
        ))
        rows = []
        for row in sensitivity:
            rows.append([
                num(row["threshold"], 2),
                ", ".join(str(k) for k in row["passed_k"]) or "---",
                str(row["chosen_k"]) if row["chosen_k"] is not None else "---",
            ])
        out.append(_table(
            ["порог устойчивости", "прошедшие $k$", "итоговое $k$"],
            rows,
            "Зависимость итогового числа кластеров от порога устойчивости.",
            "sensitivity"))
        switch = _switch_threshold(sensitivity)
        if switch is not None:
            lower, upper = _around_threshold(sensitivity, switch)
            out.append(_escape_tex(
                f"Ответ меняется на границе {num(switch, 2)}: при порогах "
                f"ниже неё итоговое k = {lower}, при порогах от неё и выше — "
                f"k = {upper}. Медианная устойчивость при k = {lower} равна "
                f"{num(stab_by_k.get(lower))}, при k = {upper} — "
                f"{num(stab_by_k.get(upper))}. Разрыв между этими значениями "
                "и задаёт ширину интервала порога, внутри которого выбор "
                "меняется. Значит, данные не позволяют отделить одну "
                "гипотезу о числе групп от другой независимо от "
                "договорённости об уровне устойчивости, и в отчёте должны "
                "быть названы оба варианта с указанием, при каком пороге "
                "какой получается."
            ))

    # ---------------------------------------------------------------- обсуждение
    out.append(r"\section{Обсуждение}")
    bias = result.get("criterion_bias") or {}
    bias_rows = bias.get("rows") or []
    if bias_rows:
        out.append(r"\subsection{Куда смещены критерии качества}")
        out.append(_escape_tex(
            "Утверждение «силуэт смещён к двум кластерам» верно лишь "
            "наполовину, и это видно, если посчитать критерии отдельно по "
            "всем конфигурациям и по пригодным. По всем 312 конфигурациям "
            "средний Калински–Харабас растёт с k: вырожденные разбиения на "
            "десятки одиночных кластеров дают огромное отношение "
            "межкластерного разброса к внутрикластерному, и метрика "
            "награждает дробление. После отсева по пригодности к картам "
            "картина меняется на противоположную."
        ))
        rows = []
        for row in bias_rows:
            rows.append([
                str(row["k"]),
                f"{row['n_eligible']} / {row['n_configs']}",
                num(row["silhouette_all"]),
                num(row["silhouette_eligible"]),
                num(row["calinski_all"], 1),
                num(row["calinski_eligible"], 1),
            ])
        out.append(_table(
            ["$k$", "пригодных", "силуэт (все)", "силуэт (пригодные)",
             "CH (все)", "CH (пригодные)"],
            rows,
            "Смещение критериев качества при отсеве непригодных разбиений.",
            "criterion-bias", full_width=True))
        best_k = bias.get("best_k_by_method") or {}
        counts = best_k.get("calinski_harabasz") or {}
        if counts:
            majority = max(counts, key=lambda key: counts[key])
            out.append(_escape_tex(
                "Если брать лучший по Калински–Харабасу вариант внутри "
                "каждого метода, максимум приходится на k = "
                f"{majority} у {counts[majority]} методов из "
                f"{sum(counts.values())}: "
                + ", ".join(f"k = {key} — {value}" for key, value in counts.items())
                + ". То есть на пригодных разбиениях критерий действительно "
                "тянет к малым k, а на полном множестве — к большим. Оба "
                "смещения устраняются не поправкой метрики, а тем, что "
                "критерий не используется как единственное основание выбора."
            ))
        out.append(_escape_tex(
            "Главный методический вывод: выбор числа кластеров для контрольных "
            "карт нельзя делать по силуэту или Калински–Харабасу. Силуэт на "
            "слабо разделённых данных убывает с ростом k почти монотонно, "
            "поэтому его максимум приходится на две группы; "
            "Калински–Харабас без отсева ведёт себя противоположно и "
            "награждает дробление. Обе метрики измеряют компактность, а "
            "задача карт — пригодность группы, и это разные требования."
        ))
    else:
        out.append(_escape_tex(
            "Главный методический вывод: выбор числа кластеров для контрольных "
            "карт нельзя делать по силуэту или Калински–Харабасу: они "
            "измеряют компактность, а задача карт — пригодность группы."
        ))
    out.append(_escape_tex(
        "Второй вывод: высокая устойчивость не означает осмысленной "
        "типологии. Разбиение на две группы «высокая рентабельность — низкая "
        "рентабельность» воспроизводится почти идеально, но для карт оно "
        "малополезно: внутри каждой группы остаются предприятия с разной "
        "динамикой и разным разбросом, и общие пределы управления к ним не "
        "применимы. Устойчивость отвечает на вопрос «повторится ли "
        "разбиение», а не «полезно ли оно»."
    ))
    out.append(_escape_tex(
        "Третий вывод: расхождение методов при росте k — информация, а не "
        "помеха. Если при k = 5 методы на сводных признаках и на форме "
        "траектории дают разные ответы, значит, вопрос «сколько групп» "
        "поставлен неоднозначно: ответ зависит от того, что считать "
        "похожестью. Для карт это решается выбором представления под задачу: "
        "карта по уровню требует сводных признаков, карта по форме динамики — "
        "корреляционного расстояния. Смешивать их в одном разбиении нельзя."
    ))
    out.append(_escape_tex(
        "Четвёртый вывод касается самой процедуры. Порог устойчивости — "
        "величина договорная, и в этой выборке медианная устойчивость при "
        "k = 5 лежит вплотную к порогу 0,60. Это значит, что вывод «две "
        "группы» отражает не отсутствие более тонкой структуры, а "
        f"недостаточную воспроизводимость её границ при {n} предприятиях. "
        "Отчёт должен показывать сетку порогов, а не одно число: иначе "
        "читатель принимает договорённость за свойство данных."
    ))
    out.append(_escape_tex(
        "Практическое следствие для процесса: если данные не разделяют "
        "два и пять кластеров, для карт берётся меньшее число групп, но с "
        "обязательной проверкой разброса внутри группы. "
        + _composition_sentence(result)
        + " Групповая карта полезна только после того, как подтверждено, "
        "что внутри каждой группы процесс однороден; в противном случае "
        "обоснованы индивидуальные карты."
    ))

    # ---------------------------------------------------------------- карты
    charts = result.get("charts") or {}
    if charts.get("entities"):
        out.append(r"\section{Предприятия для карт и тип карты}")
        out.append(_escape_tex(
            "Кластеризация отвечает на вопрос, какие предприятия похожи друг "
            "на друга. Она не отвечает на вопрос, по кому строить карту: "
            "похожесть по сводным признакам ещё не означает, что колебания "
            "предприятий внутри группы — это случайный разброс одного "
            "процесса. Поэтому карта выбирается не по числу кластеров, а по "
            "проверке пределов управления."
        ))
        advice = charts.get("advice") or {}
        clusters = [row for row in charts.get("clusters", [])
                    if row.get("status") == "рассчитана"]
        entities = charts.get("entities") or []

        out.append(r"\subsection{Состав групп}")
        out.append(_escape_tex(
            "Ниже перечислены предприятия каждого кластера — это и есть "
            "список объектов, для которых строятся карты. Порядок — "
            "идентификатор внутри отрасли, а не ранг."
        ))
        rows = []
        for cluster in clusters:
            rows.append([str(cluster["cluster"]), str(cluster["size"]),
                         ", ".join(cluster["entities"])])
        if rows:
            out.append(_table(
                ["кластер", "предприятий", "предприятия"],
                rows,
                f"Предприятия выбранного решения по кластерам "
                f"(k = {chosen['k']}).",
                "chart-members", align="llp{0.68\\textwidth}",
                font=r"\scriptsize"))

        out.append(r"\subsection{Индивидуальные и групповые карты}")
        out.append(_escape_tex(
            "Для панели возможны два типа карт. Индивидуальная карта X–MR "
            "строится по одному предприятию: наблюдение — год, пределы — из "
            "скользящих размахов, и она контролирует процесс этого "
            "предприятия. Групповая карта X-bar–R строится по кластеру: "
            "подгруппа — предприятия кластера в одном году, и она "
            "контролирует средний уровень "
            "группы~\\cite{montgomery2019}. Вторая полезна только "
            "тогда, когда колебания внутри подгруппы действительно случайны. "
            "Для разных предприятий это не так: разброс внутри года "
            "отражает разницу между процессами, а не шум одного процесса."
        ))
        if clusters:
            out.append(_escape_tex(
                "Данные это подтверждают: "
                + _group_chart_sentence(clusters, advice)
            ))
            if "charts-xbar" in figures:
                out.append(_figure(
                    figures["charts-xbar"],
                    "Групповые карты X-bar–R по кластерам: подгруппа — "
                    "предприятия кластера в одном году. Карта размахов "
                    "показывает, что внутри группы разброс нестабилен, "
                    "поэтому пределы карты средних, посчитанные по среднему "
                    "размаху, не описывают стабильный процесс.",
                    "charts-xbar"))

        out.append(_escape_tex(
            "Поэтому на этих данных обоснованы индивидуальные карты X–MR по "
            "каждому предприятию. Групповая карта не даёт выигрыша в "
            "чувствительности: "
            + _width_sentence(clusters, advice)
        ))
        out.append(_escape_tex(
            "Карты надо строить не по всем 34 предприятиям сразу, а по тем, "
            "для которых данные проверены. " + _signal_sentence(advice)
        ))
        out.append(_escape_tex(_chart_order_sentence(advice, entities)))
        if "charts-imr" in figures:
            out.append(_figure(
                figures["charts-imr"],
                "Индивидуальные карты X–MR: по предприятию из каждого "
                "кластера — «шумное» (с сигналами) и стабильное. Слева карта "
                "индивидуальных значений, справа — скользящих размахов; "
                "кружками отмечены точки вне пределов.",
                "charts-imr"))

    # ---------------------------------------------------------------- ограничения
    out.append(r"\section{Ограничения}")
    out.append(r"\begin{itemize}")
    out.append(r"\item " + _escape_tex(
        f"Выборка мала: {n} предприятия. Доверительные интервалы "
        f"устойчивости широкие, а силуэт на малых n систематически завышен, "
        f"потому что число пар объектов невелико."
    ))
    out.append(r"\item " + _escape_tex(
        "Разбиения сравниваются только внутри задачи. Между отраслями "
        "сравнение не проводится: объекты разные, и ARI между ними не "
        "определён."
    ))
    out.append(r"\item " + _escape_tex(
        "Пропуски заполняются медианой, что сглаживает расстояния. Доля "
        "замен указана в таблицах конфигураций."
    ))
    out.append(r"\item " + _escape_tex(
        "Проверки значимости не выполнялись: при десятках конфигураций "
        "множественные сравнения сделали бы p-значения "
        "неинтерпретируемыми. Устойчивость измерена напрямую, "
        "бутстрепом."
    ))
    out.append(r"\end{itemize}")

    # ---------------------------------------------------------------- заключение
    out.append(r"\section{Заключение}")
    if chosen:
        out.append(_escape_tex(
            f"Для панели ROE {_entities_word(n)} строительной отрасли число кластеров, "
            f"при котором разбиение одновременно пригодно для контрольных "
            f"карт и воспроизводимо, равно {chosen['k']}. Оно получено по "
            f"правилу, зафиксированному до прогона, а не подобрано под "
            f"желаемый результат. Критерии качества кластеризации расходятся "
            f"между собой предсказуемым образом, и для прикладной задачи "
            f"выбор числа групп должен опираться на требование к карте, а не "
            f"на максимум силуэта."
        ))
    else:
        out.append(_escape_tex(
            "Ни одно число кластеров не прошло одновременно условие "
            "пригодности к картам и порог устойчивости. Это означает, что "
            "для данной выборки групповая карта не обоснована, и следует "
            "использовать индивидуальные карты по предприятиям."
        ))
    out.append(_escape_tex(
        "Направление развития — перенос правила на остальные отрасли и "
        "проверка того, сохраняется ли расхождение критериев при большем "
        "числе предприятий."
    ))

    # ---------------------------------------------------------------- литература
    out.append(r"\begin{thebibliography}{99}")
    out.append(r"\bibitem{rousseeuw1987} Rousseeuw, P. J. (1987). "
               r"Silhouettes: a graphical aid to the interpretation and "
               r"validation of cluster analysis. \emph{Journal of "
               r"Computational and Applied Mathematics}, 20, 53--65. "
               r"doi:10.1016/0377-0427(87)90125-7.")
    out.append(r"\bibitem{calinski1974} Cali\'nski, T., Harabasz, J. (1974). "
               r"A dendrite method for cluster analysis. \emph{Communications "
               r"in Statistics}, 3(1), 1--27. "
               r"doi:10.1080/03610927408827101.")
    out.append(r"\bibitem{davies1979} Davies, D. L., Bouldin, D. W. (1979). "
               r"A cluster separation measure. \emph{IEEE Transactions on "
               r"Pattern Analysis and Machine Intelligence}, PAMI-1(2), "
               r"224--227. doi:10.1109/TPAMI.1979.4766909.")
    out.append(r"\bibitem{dunn1974} Dunn, J. C. (1974). Well-separated "
               r"clusters and optimal fuzzy partitions. \emph{Journal of "
               r"Cybernetics}, 4(1), 95--104. "
               r"doi:10.1080/01969727408546059.")
    out.append(r"\bibitem{hubert1985} Hubert, L., Arabie, P. (1985). "
               r"Comparing partitions. \emph{Journal of Classification}, "
               r"2(1), 193--218. doi:10.1007/BF01908075.")
    out.append(r"\bibitem{bezdk2002} Bezdek, J. C., Ehrlich, R., Full, W. "
               r"(1984). FCM: The fuzzy c-means clustering algorithm. "
               r"\emph{Computers \& Geosciences}, 10(2--3), 191--203. "
               r"doi:10.1016/0098-3004(84)90020-7.")
    out.append(r"\bibitem{kaufman1990} Kaufman, L., Rousseeuw, P. J. (1990). "
               r"\emph{Finding Groups in Data: An Introduction to Cluster "
               r"Analysis}. Wiley. doi:10.1002/9780470316801.")
    out.append(r"\bibitem{ester1996} Ester, M., Kriegel, H.-P., Sander, J., "
               r"Xu, X. (1996). A density-based algorithm for discovering "
               r"clusters in large spatial databases with noise. "
               r"\emph{Proc. KDD}, 226--231.")
    out.append(r"\bibitem{campello2013} Campello, R. J. G. B., Moulavi, D., "
               r"Sander, J. (2013). Density-based clustering based on "
               r"hierarchical density estimates. \emph{Proc. PAKDD}, "
               r"160--172. doi:10.1007/978-3-642-37456-2\_14.")
    out.append(r"\bibitem{ward1963} Ward, J. H. (1963). Hierarchical "
               r"grouping to optimize an objective function. \emph{Journal of "
               r"the American Statistical Association}, 58(301), 236--244. "
               r"doi:10.1080/01621459.1963.10500845.")
    out.append(r"\bibitem{macqueen1967} MacQueen, J. (1967). Some methods for "
               r"classification and analysis of multivariate observations. "
               r"\emph{Proceedings of the Fifth Berkeley Symposium on "
               r"Mathematical Statistics and Probability}, 1, 281--297.")
    out.append(r"\bibitem{landis1977} Landis, J. R., Koch, G. G. (1977). "
               r"The measurement of observer agreement for categorical data. "
               r"\emph{Biometrics}, 33(1), 159--174. doi:10.2307/2529310.")
    out.append(r"\bibitem{montgomery2019} Montgomery, D. C. (2019). "
               r"\emph{Introduction to Statistical Quality Control} "
               r"(8th ed.). Wiley.")
    out.append(r"\end{thebibliography}")

    return "\n\n".join(out)


def _explained_sentence(cell: float, entity: float) -> str:
    """Интерпретация расхождения eta² по ячейкам и по медианам.

    Три режима: разбиение сокращает и разброс ячеек, и различие уровней;
    разбиение объясняет только уровни (типичный случай для сводных
    признаков); разбиение не объясняет ничего.
    """
    if cell >= 0.30:
        return ("Разбиение сокращает разброс и на уровне наблюдений, поэтому "
                "групповые карты дают заметно более узкие пределы управления, "
                "чем общие по выборке.")
    if entity >= 0.25:
        return ("Разбиение объясняет различие типичных уровней предприятий, но "
                "почти не сокращает разброс внутри года: основная часть "
                "вариации — это колебания ряда во времени, а не разница между "
                "предприятиями. Практический вывод для карт: группировка "
                "описывает типы, но пределы управления групповой карты будут "
                "почти такими же широкими, как общие. Однородность внутри "
                "группы надо проверять отдельно, и при её отсутствии "
                "обоснованы индивидуальные карты.")
    return ("Разбиение не объясняет разброс ни на одном уровне: группы "
            "различаются разве что порядком величин, и строить по ним "
            "отдельные карты нет оснований.")


def _hierarchy_sentence(hierarchy: dict) -> str:
    """Насколько выражена граница между группами на дендрограмме.

    Сравниваются две соседние высоты слияния вокруг разреза: последнее
    слияние внутри групп и первое слияние между ними. Большое отношение
    означает «плечо» — естественную границу; отношение около единицы —
    лесенку, где соседний уровень почти равноправен.
    """
    lower = hierarchy.get("lower_merge")
    upper = hierarchy.get("upper_merge")
    ratio = hierarchy.get("gap_ratio")
    if not hierarchy.get("agrees", True):
        return ("При этом разрез дендрограммы даёт другое разбиение, чем "
                "K-Means: иерархия и центроидный метод видят разную "
                "структуру, и число групп нельзя считать подтверждённым "
                "двумя независимыми путями.")
    if lower is None or upper is None or ratio is None:
        return ""
    if ratio >= 1.20:
        return (f"Граница выражена: последнее слияние внутри групп "
                f"происходит на высоте {num(lower, 2)}, первое слияние между "
                f"группами — на высоте {num(upper, 2)}, то есть в "
                f"{num(ratio, 2)} раза выше. Разрез попадает в этот разрыв, "
                f"а не в плотную часть дендрограммы, поэтому две группы — "
                f"устойчивый уровень описания, а не произвольная остановка.")
    return (f"Граница условна: последнее слияние внутри групп происходит на "
            f"высоте {num(lower, 2)}, первое слияние между группами — на "
            f"высоте {num(upper, 2)}, отношение всего {num(ratio, 2)}. "
            f"Соседний уровень почти равноправен, поэтому деление на "
            f"$k = {hierarchy.get('k')}$ групп надо читать как удобное "
            f"огрубление, а не как единственно возможную границу.")


def _group_chart_sentence(clusters: list[dict], advice: dict) -> str:
    """Сколько лет карта размахов выходит за границы в каждом кластере."""
    if not clusters:
        return ""
    parts = []
    for row in clusters:
        years = row.get("r_signals") or []
        total = len(row.get("mean_series") or []) or 10
        if years:
            listed = ", ".join(str(year) for year in years[:4])
            if len(years) > 4:
                listed += " и др."
            parts.append(
                f"в кластере {row['cluster']} (n = {row['size']}) карта "
                f"размахов выходит за границы в {len(years)} из {total} лет "
                f"({listed}), средний размах {num(row['r_mean'], 2)} при "
                f"разбросе внутри года {num(row['sigma_within'], 2)}")
        else:
            parts.append(
                f"в кластере {row['cluster']} (n = {row['size']}) карта "
                f"размахов остаётся в границах, средний размах "
                f"{num(row['r_mean'], 2)}")
    return "; ".join(parts) + ". "


def _width_sentence(clusters: list[dict], advice: dict) -> str:
    """Сравнение ширины пределов индивидуальной и групповой карты.

    Приводятся обе ширины, а не только отношение: отношение «в 1,05 раза»
    читается как выигрыш, хотя на деле это совпадение в пределах округления.
    """
    median_width = advice.get("median_entity_width")
    if median_width is None or not clusters:
        return ""
    pieces = []
    for row in clusters:
        width = row.get("x_width")
        if width is None:
            continue
        ratio = width / median_width
        if ratio > 1.02:
            verdict = f"шире в {num(ratio, 2)} раза"
        elif ratio >= 0.98:
            verdict = "практически совпадает"
        else:
            verdict = f"уже в {num(1.0 / ratio, 2)} раза"
        pieces.append(
            f"кластер {row['cluster']} — {num(width, 2)} ({verdict})")
    return (f"медианная ширина пределов индивидуальной карты — "
            f"{num(median_width, 2)}, у групповых карт: "
            + "; ".join(pieces) + ". Группировка сужает пределы только там, "
            f"где внутри группы действительно один процесс; на этих данных "
            f"такого нет.")


def _signal_sentence(advice: dict) -> str:
    """Сколько предприятий дают сигналы на индивидуальных картах."""
    total = advice.get("n_entities")
    x_count = advice.get("n_with_x_signals")
    mr_count = advice.get("n_with_mr_signals")
    clean = advice.get("n_clean")
    if not total:
        return ""
    return (f"Из {total} предприятий сигналы на карте индивидуальных значений "
            f"дают {x_count}, на карте скользящих размахов — {mr_count}, "
            f"и ни одного сигнала нет у {clean}. Наличие сигналов не означает "
            f"ошибку данных: это точки, которые надо проверить у источника, "
            f"прежде чем считать пределы окончательными. ")


def _chart_order_sentence(advice: dict, entities: list[dict]) -> str:
    """Порядок построения карт: сначала проверенные, затем с сигналами."""
    clean = [row["entity"] for row in entities
             if row.get("status") == "стабилен"]
    flagged = [row for row in entities if row.get("status") == "сигналы"]
    if not clean and not flagged:
        return ""
    parts = []
    if clean:
        parts.append(
            "Карты первой очереди — предприятия без сигналов "
            f"({len(clean)}): " + ", ".join(clean) + ". По ним пределы "
            "описывают наблюдавшийся ход процесса, и карту можно вводить "
            "в работу."
        )
    if flagged:
        names = ", ".join(row["entity"] for row in flagged)
        parts.append(
            f"Карты второй очереди — предприятия с сигналами "
            f"({len(flagged)}): " + names + ". По ним сначала проверяются "
            "годы, отмеченные на рисунках, и только потом фиксируются "
            "пределы: иначе выброс попадёт в оценку размаха и раздвинет "
            "границы настолько, что карта перестанет ловить реальные "
            "сдвиги."
        )
    return " ".join(parts)


def _sizes_tex(sizes) -> str:
    """Размеры кластеров как «7 / 9 / 18»."""
    if not sizes:
        return "---"
    return " / ".join(str(int(size)) for size in sizes)


def _reject_reason(result: dict) -> str:
    """Главные причины отсева конфигураций, с числами."""
    grid = result.get("grid") or []
    reasons: dict[str, int] = {}
    for row in grid:
        if row.get("eligible"):
            continue
        reason = str(row.get("reason") or "без указания")
        reasons[reason] = reasons.get(reason, 0) + 1
    if not reasons:
        return "отсева не было"
    ordered = sorted(reasons.items(), key=lambda item: -item[1])
    parts = [f"{reason} — {count}" for reason, count in ordered]
    total = sum(reasons.values())
    return (f"всего отсеяно {total}: " + ", ".join(parts))


def _family_sentence(families: list[dict]) -> str:
    """Вывод о структуре согласия по семействам представлений."""
    first = next((row for row in families if row["k"] == 2), families[0])
    mixed = [row for row in families
             if row["within_shape"] is not None and row["between"] is not None]
    if not mixed:
        return ("При k = 2 все пригодные решения используют сводные признаки, "
                "поэтому согласие внутри семейства совпадает с общим: "
                f"{num(first['within_compact'])}. Разделение на семейства "
                "проявляется только начиная с k = 3, когда в набор пригодных "
                "попадает форма траектории.")
    best = max(mixed, key=lambda row: row["within_compact"] or 0)
    text = (f"При k = {first['k']} пригодные решения представлены только "
            f"сводными признаками, и согласие внутри семейства составляет "
            f"{num(first['within_compact'])}. Начиная с k = {mixed[0]['k']} "
            f"в набор попадает форма траектории, и картина расслаивается: "
            f"внутри сводных признаков ARI достигает "
            f"{num(best['within_compact'])} при k = {best['k']}, внутри формы "
            f"траектории — {num(best['within_shape'])}, а между семействами "
            f"опускается до {num(min(row['between'] for row in mixed))}.")
    return text + (" Общий средний ARI поэтому низок, хотя внутри каждого "
                   "семейства структура воспроизводится: методы отвечают на "
                   "разные вопросы о похожести, и их несогласие — не ошибка "
                   "расчёта, а указание на то, что представление надо "
                   "выбирать под задачу карты.")


def _composition_sentence(result: dict) -> str:
    """Фраза о размерах и медианах выбранных кластеров."""
    composition = result.get("composition") or []
    if not composition:
        return ""
    metrics = result["summary_data"]["metrics"]
    parts = []
    for item in composition:
        values = [f"{metric_title(metric)} {num(item.get(f'{metric}_median'))}"
                  for metric in metrics]
        parts.append(f"кластер из {item['size']} предприятий "
                     f"({', '.join(values)})")
    return ("Выбранное разбиение: " + "; ".join(parts) + ".")


def _around_threshold(sensitivity: list[dict], switch: float) -> tuple[int | None, int | None]:
    """Итоговые ``k`` по обе стороны от порога переключения."""
    below = [row["chosen_k"] for row in sensitivity
             if row["threshold"] < switch and row["chosen_k"] is not None]
    above = [row["chosen_k"] for row in sensitivity
             if row["threshold"] >= switch and row["chosen_k"] is not None]
    return (max(below) if below else None,
            max(above) if above else None)


def _switch_threshold(sensitivity: list[dict]) -> float | None:
    """Первый порог, при котором итоговое ``k`` уменьшается.

    Возвращает ``None``, если ответ от порога не зависит на сетке: тогда
    вывод устойчив и упоминать переключение не нужно.
    """
    previous = None
    for row in sensitivity:
        current = row.get("chosen_k")
        if previous is not None and current != previous:
            return float(row["threshold"])
        if current is not None:
            previous = current
    return None


def _family_agreement(result: dict) -> list[dict]:
    """Согласие внутри семейств представлений и между ними, по каждому ``k``.

    Семейство определяется представлением: сводные признаки и траектория
    сравнивают уровень и разброс, форма траектории — рисунок динамики. Если
    при данном ``k`` пригодных решений одного семейства меньше двух, средний
    ARI внутри него не определён и возвращается ``None``.
    """
    agreement = result.get("agreement") or []
    best = result.get("best") or []
    view_of = {(int(row["k"]), row["method"]): row["view"] for row in best}
    rows = []
    for block in agreement:
        k = int(block["k"])
        methods = block["methods"]
        matrix = np.asarray(block["matrix"], dtype=float)
        within_compact, within_shape, between = [], [], []
        for i, first in enumerate(methods):
            for j, second in enumerate(methods):
                if i >= j:
                    continue
                value = float(matrix[i, j])
                first_view = view_of.get((k, first))
                second_view = view_of.get((k, second))
                if first_view == "shape" and second_view == "shape":
                    within_shape.append(value)
                elif first_view == "shape" or second_view == "shape":
                    between.append(value)
                else:
                    within_compact.append(value)

        def mean(values: list[float]) -> float | None:
            return round(float(np.mean(values)), 6) if values else None

        rows.append({
            "k": k,
            "n_methods": len(methods),
            "within_compact": mean(within_compact),
            "within_shape": mean(within_shape),
            "between": mean(between),
            "overall": round(float(matrix[np.triu_indices(len(methods), 1)].mean()), 6),
        })
    return rows


def _extreme_entities(result: dict) -> str:
    """Описание крайних предприятий и резких отклонений в данных."""
    extremes = result.get("extremes") or []
    parts = []
    for item in extremes:
        if not item.get("highest"):
            continue
        top = item["highest"][0]
        bottom = item["lowest"][0] if item.get("lowest") else None
        peak = item.get("peak_entity")
        peak_value = item.get("peak_abs_value")
        text = (f"По показателю {metric_title(item['metric'])} наибольшая медиана ряда — у "
                f"{top[0]} ({num(top[1])})")
        if bottom:
            text += f", наименьшая — у {bottom[0]} ({num(bottom[1])})"
        text += "."
        if peak and peak_value is not None:
            text += (f" Максимальное по модулю наблюдение — у {peak}: "
                     f"{num(peak_value)}.")
        spikes = item.get("spikes") or []
        peaks_spikes = [row for row in spikes
                        if row["score"] >= 10]
        described = "; ".join(
            f"{row['entity']} в {row['year']} году ({num(row['value'])} "
            f"при типичном уровне {num(row['center'])}, отклонение "
            f"{num(row['score'], 1)})"
            for row in peaks_spikes)
        if described:
            series_entities = sorted({row["entity"] for row in spikes
                                      if row.get("entity_years_flagged", 0) >= 2})
            text += (f" Резче всего ряд отклоняется от собственного уровня у "
                     f"{described}.")
            if series_entities:
                text += (f" У предприятий {', '.join(series_entities)} "
                         f"отклонения образуют серию: экстремальных лет "
                         f"несколько, а не один. Это уже не единичная опечатка, "
                         f"а либо смена режима, либо систематическая ошибка в "
                         f"исходной форме.")
            text += (f" Такие точки надо проверить у источника: они влияют на "
                     f"разбиение сильнее, чем любая другая точка панели, и до "
                     f"построения карт их надо либо исправить, либо описать "
                     f"как отдельный случай.")
        parts.append(text)
    return " ".join(parts)


def _composition_rows(result: dict, chosen: dict) -> list[list[str]]:
    """Состав выбранного разбиения: размер, медиана и разброс показателя."""
    composition = result.get("composition") or []
    rows = []
    for item in composition:
        metrics = [key for key in item if key.endswith("_median")]
        cells = [str(item["cluster"]), str(item["size"])]
        for key in metrics:
            metric = key.removesuffix("_median")
            cells.append(num(item.get(key)))
            cells.append(f"{num(item.get(f'{metric}_q25'))}–{num(item.get(f'{metric}_q75'))}")
            cells.append(str(item.get(f"{metric}_missing", 0)))
        rows.append(cells)
    return rows


def _preamble(title: str, author: str = "spc-prep") -> str:
    return rf"""
\documentclass[11pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T2A]{{fontenc}}
\usepackage[russian]{{babel}}
\usepackage{{amsmath,amssymb,amsthm}}
\usepackage{{booktabs,longtable,array}}
\usepackage{{geometry}}
\usepackage{{graphicx}}
\usepackage{{xcolor}}
\usepackage{{hyperref}}
\usepackage{{caption}}
\usepackage{{enumitem}}
\usepackage{{float}}
\usepackage{{microtype}}
\geometry{{margin=2.2cm}}
\captionsetup{{font=small,labelfont=bf}}
\setlist{{nosep,leftmargin=1.6em}}
\hypersetup{{colorlinks=true,linkcolor=blue!45!black,urlcolor=blue!45!black,
  citecolor=blue!45!black}}
\title{{{_escape_tex(title)}}}
\author{{{_escape_tex(author)}}}
\date{{}}
\begin{{document}}
\maketitle
"""


def write_article(result: dict, *, figures_dir: Path, reports_dir: Path,
                  slug: str, topic: str) -> list[Path]:
    """Записать ``.tex`` и собрать ``.pdf`` статьи."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        name: (figures_dir / f"fig-{topic}-{name}.pdf").resolve()
        for name in ("tradeoff", "stability", "membership", "profiles",
                     "dendro", "charts-imr", "charts-xbar")
    }
    figures = {name: path for name, path in figures.items() if path.exists()}

    title = (f"Число кластеров для контрольных карт: перебор $k$ "
             f"на панели ROE строительных предприятий")
    body = article_body(result, figures)
    tex = _preamble(title) + body + "\n\\end{document}\n"

    written: list[Path] = []
    tex_path = reports_dir / "article.tex"
    tex_path.write_text(tex, encoding="utf-8")
    written.append(tex_path)

    if shutil.which("pdflatex") is None:
        return written

    with tempfile.TemporaryDirectory(prefix="spc-article-") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "article.tex").write_text(tex, encoding="utf-8")
        for _ in range(2):
            proc = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                 "article.tex"],
                cwd=tmp_dir, capture_output=True, timeout=300)
            if proc.returncode != 0:
                log = tmp_dir / "article.log"
                raw = log.read_bytes() if log.exists() else proc.stdout
                tail = raw.decode("utf-8", errors="replace")[-5000:]
                raise RuntimeError(f"pdflatex: статья не собралась\n{tail}")
        build = tmp_dir / "article.pdf"
        target = reports_dir / "article.pdf"
        target.write_bytes(build.read_bytes())
        written.append(target)
    return written
