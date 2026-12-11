from importlib.metadata import version

from ._constants import NUMERICAL_FAILURE, OK, OUT_OF_DOMAIN, RANGE_ERROR, SINGULAR
from ._main import (
    iv,
    iv_all,
    ivp,
    ivp_all,
    jv,
    jv_all,
    jvp,
    jvp_all,
    kv,
    kv_all,
    kvp,
    kvp_all,
    yv,
    yv_all,
    yvp,
    yvp_all,
)

__version__ = version("numba-bessel")
__all__ = [
    "NUMERICAL_FAILURE",
    "OK",
    "OUT_OF_DOMAIN",
    "RANGE_ERROR",
    "SINGULAR",
    "iv",
    "iv_all",
    "ivp",
    "ivp_all",
    "jv",
    "jv_all",
    "jvp",
    "jvp_all",
    "kv",
    "kv_all",
    "kvp",
    "kvp_all",
    "yv",
    "yv_all",
    "yvp",
    "yvp_all",
]
