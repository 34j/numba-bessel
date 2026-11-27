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

Compute complex `J`, `Y`, `I`, and `K` at orders `ν+n` for `0 ≤ ν < 1`,
integer `0 ≤ n ≤ 8`, and `¼ ≤ max(|Re z|, |Im z|) ≤ 2.5`. Calls outside
that domain report a failure status. Both signed-zero sides of the
negative-real cut are supported.

See the [usage guide](https://github.com/34j/numba-bessel/blob/main/docs/usage.md),
[literature findings](https://github.com/34j/numba-bessel/blob/main/docs/findings.md),
and [mathematical derivation](https://github.com/34j/numba-bessel/blob/main/docs/algorithm.md).
