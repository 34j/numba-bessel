import csv
import json
import subprocess  # noqa: S404
import sys

import pytest


def test_package_import_avoids_cli_deps():
    code = (
        "import importlib.util, sys, numba_bessel\n"
        "bad = {'numba_bessel.cli', 'cyclopts', 'seaborn', 'jax', 'pandas', 'matplotlib'}\n"
        "assert not (bad & set(sys.modules)), bad & set(sys.modules)\n"
        "if importlib.util.find_spec('cyclopts') is not None:\n"
        "    import numba_bessel.cli\n"
        "    heavy = {'seaborn', 'jax', 'pandas', 'matplotlib', 'numba_cuda_mlir'}\n"
        "    assert not (heavy & set(sys.modules)), heavy & set(sys.modules)\n"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_cli_registers_benchmark_commands():
    pytest.importorskip("cyclopts")
    from numba_bessel.cli import app

    assert "benchmark" in app._commands
    assert "benchmark-plot" in app._commands


def test_benchmark_plot_generates_png(tmp_path):
    pytest.importorskip("cyclopts")
    pytest.importorskip("seaborn")
    from numba_bessel.cli import benchmark_plot

    csv_path = tmp_path / "results.csv"
    rows = []
    samples = {
        "scipy.special (CPU)": 600.0,
        "jax.scipy.special (CUDA)": 200.0,
        "numba-bessel (CPU)": 30.0,
        "numba-bessel (CUDA)": 10.0,
    }
    for family in ("J", "Y", "I", "K"):
        for backend, ms in samples.items():
            rows.extend(
                {
                    "family": family,
                    "backend": backend,
                    "repeat": rep,
                    "time_ms": ms,
                    "n_entries": 32768,
                    "n_orders": 32,
                    "throughput_mevals_s": (32768 * 32) / (ms * 1e3),
                }
                for rep in range(3)
            )

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)

    (tmp_path / "metadata.json").write_text(
        json.dumps({
            "n_entries": 32768,
            "n_orders": 32,
            "repeats": 3,
            "cpu_name": "Test CPU",
            "cpu_threads": 16,
            "gpu_name": "Test GPU",
        }),
        encoding="utf-8",
    )

    benchmark_plot(input_dir=tmp_path)
    out_png = tmp_path / "benchmark.png"
    assert out_png.is_file() and out_png.stat().st_size > 1024
