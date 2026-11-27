# numba-bessel

<p align="center">
  <a href="https://github.com/34j/numba-bessel/actions/workflows/ci.yml?query=branch%3Amain">
    <img src="https://img.shields.io/github/actions/workflow/status/34j/numba-bessel/ci.yml?branch=main&label=CI&logo=github&style=flat-square" alt="CI Status" >
  </a>
  <a href="https://numba-bessel.readthedocs.io">
    <img src="https://img.shields.io/readthedocs/numba-bessel.svg?logo=read-the-docs&logoColor=fff&style=flat-square" alt="Documentation Status">
  </a>
</p>
<p align="center">
  <a href="https://codecov.io/gh/34j/numba-bessel">
    <img src="https://img.shields.io/codecov/c/github/34j/numba-bessel.svg?logo=codecov&logoColor=fff&style=flat-square" alt="Test coverage percentage">
  </a>
  <a href="https://github.com/astral-sh/uv">
    <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv">
  </a>
  <a href="https://github.com/astral-sh/ruff">
    <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff">
  </a>
  <a href="https://github.com/j178/prek">
    <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/j178/prek/master/docs/assets/badge-v0.json" alt="prek">
  </a>
</p>
<p align="center">
  <a href="https://pypi.org/project/numba-bessel/">
    <img src="https://img.shields.io/pypi/v/numba-bessel.svg?logo=python&logoColor=fff&style=flat-square" alt="PyPI Version">
  </a>
  <img src="https://img.shields.io/pypi/pyversions/numba-bessel.svg?style=flat-square&logo=python&amp;logoColor=fff" alt="Supported Python versions">
  <img src="https://img.shields.io/pypi/l/numba-bessel.svg?style=flat-square" alt="License">
</p>

---

**Documentation**: <a href="https://numba-bessel.readthedocs.io" target="_blank">https://numba-bessel.readthedocs.io </a>

**Source Code**: <a href="https://github.com/34j/numba-bessel" target="_blank">https://github.com/34j/numba-bessel </a>

---

Bessel functions in numba / numba-cuda-mlir

## Installation

Install this via pip (or your favourite package manager):

```shell
pip install numba-bessel
```

## Supported inputs

Compute principal-sheet complex `J`, `Y`, `I`, and `K` across all finite
binary64 `z`, exact split orders `ν + n` (`0 ≤ ν < 1`, nonnegative native
integer shift `n` up to `uint64` max), and arbitrary allocatable nonnegative
sequence lengths `n_end`. Both single-value `(nu, z, n=0)` and sequence
`*_all(nu, z, n_end)` CPU `numba.njit` functions are provided alongside the
CUDA-MLIR batch kernel `bessel_cuda(..., first=0)`.

Both signed-zero sides of the negative-real cut (`complex(x, ±0.0)`) are
supported. Invalid inputs report `OUT_OF_DOMAIN`; origin singularities report
`SINGULAR`; representable-range exits report `RANGE_ERROR` (overflow) or
`NUMERICAL_FAILURE` (underflow / unresolved evaluation), filling failed rows
with complex NaNs (`nan+nanj`).

See the [usage guide](https://github.com/34j/numba-bessel/blob/main/docs/usage.md),
[full-range architecture and qualification](https://github.com/34j/numba-bessel/blob/main/docs/full-range.md),
[literature findings](https://github.com/34j/numba-bessel/blob/main/docs/findings.md),
and [mathematical derivation](https://github.com/34j/numba-bessel/blob/main/docs/algorithm.md).
