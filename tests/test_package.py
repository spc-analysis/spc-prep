"""Пакет собирается и импортируется."""

from spc_prep import __version__


def test_версия_задана() -> None:
    assert __version__ == "0.1.0"
