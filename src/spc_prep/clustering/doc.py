"""Единое представление отчёта и два рендерера: Markdown и PDF.

Отчёт собирается один раз как список блоков и печатается двумя способами:

- :meth:`Doc.to_markdown` — для чтения в репозитории;
- :meth:`Doc.to_pdf` — через LaTeX (``pdflatex``), с формулами и таблицами
  ``booktabs``.

Дублировать текст в двух форматах нельзя: числа, подписи и порядок разделов
должны совпадать, иначе PDF и Markdown начинают противоречить друг другу.
Поэтому оба рендерера работают из одного объекта :class:`Doc`.

Формулы записываются в LaTeX-разметке (``$...$`` и ``$$...$$``) — в Markdown
их понимает просмотрщик, в PDF их набирает LaTeX.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

#: Символы, которые надо экранировать в LaTeX вне формул.
_TEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

#: Unicode-символы, которых нет в T2A: заменяются математической разметкой.
_TEX_UNICODE = {
    "≥": r"$\ge$",
    "≤": r"$\le$",
    "≠": r"$\ne$",
    "≈": r"$\approx$",
    "→": r"$\to$",
    "×": r"$\times$",
    "·": r"$\cdot$",
    "−": r"$-$",
    "∞": r"$\infty$",
    "Σ": r"$\Sigma$",
    "μ": r"$\mu$",
    "σ": r"$\sigma$",
    "λ": r"$\lambda$",
    "π": r"$\pi$",
    "ε": r"$\varepsilon$",
    "γ": r"$\gamma$",
    "β": r"$\beta$",
    "α": r"$\alpha$",
    "τ": r"$\tau$",
    "ρ": r"$\rho$",
    "√": r"$\sqrt{\,}$",
    "²": r"$^2$",
    "₁": r"$_1$",
    "₂": r"$_2$",
    "ᵀ": r"$^{\top}$",
    "ᵢ": r"$_i$",
    "ⱼ": r"$_j$",
    "⁻": r"$^{-}$",
    "¹": r"$^1$",
    "³": r"$^3$",
    "Δ": r"$\Delta$",
    "δ": r"$\delta$",
    "χ": r"$\chi$",
    "η": r"$\eta$",
    "∈": r"$\in$",
    "∪": r"$\cup$",
    "∩": r"$\cap$",
    "≤ ": r"$\le$ ",
    "↔": r"$\leftrightarrow$",
    "⇒": r"$\Rightarrow$",
    "±": r"$\pm$",
    "½": r"$1/2$",
    "¼": r"$1/4$",
    "¾": r"$3/4$",
}
#: Прочие символы вне BMP и редкие знаки: удаляются, чтобы PDF собирался.
_TEX_DROP = set("\u200b\u200e\u200f\ufeff")


def _escape_tex(text: str) -> str:
    """Экранировать текст, не трогая содержимое ``$...$`` и ``\\cite{...}``.

    Ссылки на литературу собираются в тексте как ``\\cite{key}`` и
    ``~\\cite{key}`` (неразрывный пробел). Без исключения обратная косая
    черта превратилась бы в ``\\textbackslash{}``, а тильда — в видимый
    символ, и в PDF напечаталось бы имя команды вместо номера источника.
    """
    parts = re.split(r"(\$[^$]*\$|~?\\cite\{[^}]*\})", text)
    out = []
    for part in parts:
        if part.startswith("$") and part.endswith("$") and len(part) > 1:
            out.append(part)
        elif part.lstrip("~").startswith("\\cite{") and part.endswith("}"):
            out.append(part)
        else:
            escaped = "".join(_TEX_SPECIAL.get(ch, ch) for ch in part)
            escaped = "".join(_TEX_UNICODE.get(ch, ch) for ch in escaped)
            escaped = "".join(ch for ch in escaped if ch not in _TEX_DROP)
            # Последний рубеж: символы, которых нет в T2A и нет в таблице
            # замен, убираются, иначе pdflatex падает на всём отчёте.
            escaped = "".join(
                ch if ord(ch) < 0x2500 or ch in "─│" else ""
                for ch in escaped
            )
            out.append(escaped)
    return "".join(out)


@dataclass
class Doc:
    """Документ как последовательность блоков."""

    title: str
    subtitle: str = ""
    blocks: list[dict] = field(default_factory=list)

    # ------------------------------------------------------------------
    # наполнение
    # ------------------------------------------------------------------

    def h(self, level: int, text: str) -> "Doc":
        self.blocks.append({"kind": "heading", "level": level, "text": text})
        return self

    def p(self, text: str) -> "Doc":
        self.blocks.append({"kind": "para", "text": text})
        return self

    def bullets(self, items: list[str], ordered: bool = False) -> "Doc":
        self.blocks.append({"kind": "list", "items": items, "ordered": ordered})
        return self

    def table(self, headers: list[str], rows: list[list[str]], caption: str = "",
              align: str | None = None, small: bool = True) -> "Doc":
        self.blocks.append({
            "kind": "table",
            "headers": headers,
            "rows": rows,
            "caption": caption,
            "align": align,
            "small": small,
        })
        return self

    def figure(self, path: Path | str, caption: str, width: float = 0.9,
               pdf: Path | str | None = None) -> "Doc":
        """Вставить рисунок.

        ``path`` — путь для Markdown (обычно относительно отчёта), ``pdf`` —
        абсолютный путь к PDF-версии для LaTeX: ``pdflatex`` собирается во
        временном каталоге, поэтому относительный путь там не разрешится.
        Если ``pdf`` не задан, используется ``path`` с расширением ``.pdf``.
        """
        self.blocks.append({
            "kind": "figure",
            "path": str(path),
            "pdf": str(pdf) if pdf is not None else None,
            "caption": caption,
            "width": width,
        })
        return self

    def math(self, latex: str, caption: str = "") -> "Doc":
        self.blocks.append({"kind": "math", "latex": latex, "caption": caption})
        return self

    def code(self, text: str) -> "Doc":
        self.blocks.append({"kind": "code", "text": text})
        return self

    def pagebreak(self) -> "Doc":
        self.blocks.append({"kind": "pagebreak"})
        return self

    # ------------------------------------------------------------------
    # Markdown
    # ------------------------------------------------------------------

    def to_markdown(self) -> str:
        lines = [f"# {self.title}", ""]
        if self.subtitle:
            lines += [self.subtitle, ""]
        for block in self.blocks:
            kind = block["kind"]
            if kind == "heading":
                lines += [f"{'#' * (block['level'] + 1)} {block['text']}", ""]
            elif kind == "para":
                lines += [block["text"], ""]
            elif kind == "list":
                marker = "1." if block["ordered"] else "-"
                lines += [f"{marker} {item}" for item in block["items"]] + [""]
            elif kind == "table":
                if block["caption"]:
                    lines += [f"**{block['caption']}**", ""]
                lines.append("| " + " | ".join(block["headers"]) + " |")
                lines.append("|" + "|".join(["---"] * len(block["headers"])) + "|")
                for row in block["rows"]:
                    lines.append("| " + " | ".join(str(c) for c in row) + " |")
                lines.append("")
            elif kind == "figure":
                lines += [f"![{block['caption']}]({block['path']})", "",
                          f"*{block['caption']}*", ""]
            elif kind == "math":
                lines += ["$$", block["latex"], "$$", ""]
                if block["caption"]:
                    lines += [f"*{block['caption']}*", ""]
            elif kind == "code":
                lines += ["```", block["text"], "```", ""]
            elif kind == "pagebreak":
                lines += ["---", ""]
        return "\n".join(lines).rstrip() + "\n"

    def write_markdown(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_markdown(), encoding="utf-8")
        return path

    # ------------------------------------------------------------------
    # LaTeX / PDF
    # ------------------------------------------------------------------

    def to_latex(self) -> str:
        body: list[str] = []
        table_index = 0
        figure_index = 0
        for block in self.blocks:
            kind = block["kind"]
            if kind == "heading":
                command = {1: "section", 2: "subsection", 3: "subsubsection"}.get(
                    block["level"], "paragraph")
                body.append(f"\\{command}*{{{_escape_tex(block['text'])}}}")
            elif kind == "para":
                body.append(_escape_tex(block["text"]) + "\n")
            elif kind == "list":
                env = "enumerate" if block["ordered"] else "itemize"
                body.append(f"\\begin{{{env}}}")
                body += [f"\\item {_escape_tex(item)}" for item in block["items"]]
                body.append(f"\\end{{{env}}}")
            elif kind == "table":
                table_index += 1
                body.append(self._latex_table(block, table_index))
            elif kind == "figure":
                figure_index += 1
                body.append(self._latex_figure(block, figure_index))
            elif kind == "math":
                block_text = "\\begin{equation*}\n" + block["latex"] + "\n\\end{equation*}"
                body.append(block_text)
                if block["caption"]:
                    body.append(f"\\begin{{center}}\\footnotesize {_escape_tex(block['caption'])}"
                                "\\end{center}")
            elif kind == "code":
                body.append("\\begin{verbatim}")
                body.append(block["text"])
                body.append("\\end{verbatim}")
            elif kind == "pagebreak":
                body.append("\\clearpage")
        return "\n\n".join(body)

    @staticmethod
    def _latex_table(block: dict, index: int) -> str:
        headers = block["headers"]
        align = block["align"]
        if not align:
            align = "l" + "r" * (len(headers) - 1)
        # Выравнивание задаётся строкой вручную; если число колонок не совпало
        # с числом заголовков, LaTeX падает с «Extra alignment tab». Приводим
        # строку к длине заголовков, чтобы отчёт всегда собирался.
        align = _fix_align(align, len(headers))
        size = "\\footnotesize" if block["small"] else "\\small"
        lines = [
            "\\begin{table}[htbp]",
            "\\centering",
            size,
        ]
        if block["caption"]:
            lines.append(f"\\caption{{{_escape_tex(block['caption'])}}}")
        lines.append(f"\\begin{{tabular}}{{{align}}}")
        lines.append("\\toprule")
        lines.append(" & ".join(_escape_tex(str(h)) for h in headers) + r" \\")
        lines.append("\\midrule")
        for row in block["rows"]:
            cells = [_escape_tex(str(c)) for c in row]
            lines.append(" & ".join(cells) + r" \\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        if block["caption"]:
            lines.append(f"\\label{{tab:{index}}}")
        lines.append("\\end{table}")
        return "\n".join(lines)

    @staticmethod
    def _latex_figure(block: dict, index: int) -> str:
        # Абсолютный путь к PDF (``pdf``) нужен, потому что pdflatex работает
        # во временном каталоге: относительный путь из Markdown там не найдётся.
        if block.get("pdf"):
            path = Path(block["pdf"])
        else:
            path = Path(block["path"]).with_suffix(".pdf").resolve()
        lines = [
            "\\begin{figure}[htbp]",
            "\\centering",
            f"\\includegraphics[width={block['width']}\\textwidth]{{{path}}}",
        ]
        if block["caption"]:
            lines.append(f"\\caption{{{_escape_tex(block['caption'])}}}")
            lines.append(f"\\label{{fig:{index}}}")
        lines.append("\\end{figure}")
        return "\n".join(lines)

    # ------------------------------------------------------------------

    def to_pdf(self, path: Path, *, timeout: int = 300) -> Path:
        """Собрать PDF через ``pdflatex``; вернуть путь.

        Компиляция в временном каталоге: артефакты (``.aux``, ``.log``)
        не засоряют репозиторий.
        """
        if shutil.which("pdflatex") is None:
            raise RuntimeError("pdflatex не найден; PDF-рендер недоступен")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.title:
            raise ValueError("у документа должен быть заголовок")
        preamble = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T2A]{fontenc}
\usepackage[russian]{babel}
\usepackage{amsmath,amssymb}
\usepackage{booktabs,longtable,array}
\usepackage{geometry}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{hyperref}
\usepackage{caption}
\usepackage{enumitem}
\usepackage{float}
\usepackage{microtype}
\geometry{margin=2.0cm}
\captionsetup{font=small,labelfont=bf}
\setlist{nosep,leftmargin=1.4em}
\title{%s}
\author{spc-prep}
\date{}
\begin{document}
\maketitle
%s
\end{document}
""" % (_escape_tex(self.title), self.to_latex())

        with tempfile.TemporaryDirectory(prefix="spc-cluster-tex-") as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "report.tex").write_text(preamble, encoding="utf-8")
            for _ in range(2):
                proc = subprocess.run(
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                     "report.tex"],
                    cwd=tmp_dir,
                    capture_output=True,
                    timeout=timeout,
                )
                if proc.returncode != 0:
                    log = (tmp_dir / "report.log")
                    raw = log.read_bytes() if log.exists() else proc.stdout
                    tail = raw.decode("utf-8", errors="replace")[-4000:]
                    raise RuntimeError(f"pdflatex: сборка {path.name} не удалась\n{tail}")
            build = tmp_dir / "report.pdf"
            if not build.exists():
                raise RuntimeError(f"pdflatex: {path.name} не создан")
            path.write_bytes(build.read_bytes())
        return path


def figure_paths(stem: Path) -> tuple[Path, Path]:
    """Пара путей ``.pdf`` и ``.png`` для графика."""
    return stem.with_suffix(".pdf"), stem.with_suffix(".png")


def _fix_align(align: str, n_columns: int) -> str:
    """Привести строку выравнивания к ровно ``n_columns`` колонкам.

    Поддерживаются спецификаторы ``l``, ``c``, ``r``, ``p{...}`` и ``@{}``.
    Лишние колонки отбрасываются, недостающие дополняются ``l``.
    """
    specs: list[str] = []
    i = 0
    while i < len(align):
        ch = align[i]
        if ch in "lcr":
            specs.append(ch)
            i += 1
        elif ch == "p" and i + 1 < len(align) and align[i + 1] == "{":
            depth = 0
            j = i + 1
            while j < len(align):
                if align[j] == "{":
                    depth += 1
                elif align[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            specs.append(align[i:j + 1])
            i = j + 1
        elif ch == "@" and i + 1 < len(align) and align[i + 1] == "{":
            depth = 0
            j = i + 1
            while j < len(align):
                if align[j] == "{":
                    depth += 1
                elif align[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            i = j + 1  # @{} на число колонок не влияет
        elif ch in "| ":
            i += 1
        else:
            i += 1
    if len(specs) > n_columns:
        specs = specs[:n_columns]
    while len(specs) < n_columns:
        specs.append("l")
    return "".join(specs)
