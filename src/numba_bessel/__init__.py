from importlib.metadata import version
from typing import Any

from ._cpu import (
    besseli,
    besseli_all,
    besselj,
    besselj_all,
    besselk,
    besselk_all,
    bessely,
    bessely_all,
)
from ._kernels import NUMERICAL_FAILURE, OK, OUT_OF_DOMAIN, RANGE_ERROR, SINGULAR, I, J, K, Y

__version__ = version("numba-bessel")
__all__ = [
    "NUMERICAL_FAILURE",
    "OK",
    "OUT_OF_DOMAIN",
    "RANGE_ERROR",
    "SINGULAR",
    "I",
    "J",
    "K",
    "Y",
    "besseli",
    "besseli_all",
    "besselj",
    "besselj_all",
    "besselk",
    "besselk_all",
    "bessely",
    "bessely_all",
]


def __getattr__(name: str) -> Any:
    if name == "bessel_cuda":
        from ._cuda import bessel_cuda

        return bessel_cuda
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
