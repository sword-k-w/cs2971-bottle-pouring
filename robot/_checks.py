"""Structural checks shared by immutable device messages."""

from math import isfinite


def text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {name}")


def finite(value: float, name: str) -> None:
    if type(value) not in (float, int) or not isfinite(value):
        raise ValueError(f"Expected finite {name}")


def index(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected nonnegative integer {name}")


def vector(values: tuple[float, ...], size: int, name: str) -> None:
    if not isinstance(values, tuple) or len(values) != size:
        raise ValueError(f"Expected {size} values for {name}")
    for value in values:
        finite(value, name)


def flag(value: bool | None, name: str) -> None:
    if value is not None and type(value) is not bool:
        raise ValueError(f"Expected boolean or unknown {name}")
