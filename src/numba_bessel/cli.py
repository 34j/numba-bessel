from importlib import import_module
from pathlib import Path
from typing import Any, cast

_cyclopts = cast("Any", import_module("cyclopts"))

app = _cyclopts.App(
    name="numba-bessel",
    help="Benchmark and plotting CLI for numba-bessel.",
)


@app.command
def benchmark(
    output_dir: Path = Path("benchmark"),
    n_entries: int = 32768,
    n_orders: int = 32,
    repeats: int = 10,
    seed: int = 0,
) -> None:
    """Run complex Bessel sequence benchmarks across SciPy, JAX CUDA, and numba-bessel.

    Args:
        output_dir: Directory where ``results.csv`` and ``metadata.json`` are saved.
        n_entries: Number of complex sample points per family.
        n_orders: Number of consecutive integer orders starting from zero.
        repeats: Number of steady-state timing repetitions per backend.
        seed: Random seed for generating the complex sample inputs.

    Raises:
        RuntimeError: If no CUDA GPU is available or accuracy diverges from SciPy.

    """
    import csv
    import json
    import os
    import platform
    import sys
    import time
    from collections.abc import Callable
    from importlib.metadata import version
    from types import SimpleNamespace

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    import numpy as np

    import numba_bessel as nb

    array_namespace = import_module("array_api_compat").array_namespace
    sp_special = cast("Any", import_module("scipy.special"))
    cuda = cast("Any", import_module("numba_cuda_mlir.cuda"))
    jax = cast("Any", import_module("jax"))
    jnp = cast("Any", import_module("jax.numpy"))
    jax_special = cast("Any", import_module("jax.scipy.special"))

    jax.config.update("jax_enable_x64", True)  # noqa: FBT003
    gpu_devices = jax.devices("gpu")
    if not gpu_devices or not cuda.is_available():
        raise RuntimeError("A CUDA GPU is required to run all 4 benchmark backends.")

    def _make_cuda_namespace() -> Any:
        np_api = cast("Any", array_namespace(np.empty(0)))

        class CudaArray:
            def __init__(self, dev: Any) -> None:
                self._dev = dev

            @property
            def dtype(self) -> Any:
                return self._dev.dtype

            @property
            def shape(self) -> tuple[int, ...]:
                return tuple(self._dev.shape)

            @property
            def device(self) -> str:
                return "cuda:0"

            @property
            def __cuda_array_interface__(self) -> dict[str, Any]:  # noqa: PLW3201
                return cast("dict[str, Any]", self._dev.__cuda_array_interface__)

            def __array_namespace__(self, api_version: Any = None) -> Any:  # noqa: PLW3201
                del api_version
                return cuda_ns

            def to_host(self) -> np.ndarray:
                return np.asarray(self._dev.copy_to_host())

        def _host(x: Any) -> Any:
            return x._dev.copy_to_host() if isinstance(x, CudaArray) else x

        def _broadcast(*arrs: Any) -> tuple[Any, ...]:
            if len(arrs) == 1:
                return (arrs[0],)
            return tuple(
                CudaArray(cuda.to_device(np.ascontiguousarray(a)))
                for a in np.broadcast_arrays(*[_host(x) for x in arrs])
            )

        def _reshape(x: Any, shape: tuple[int, ...]) -> Any:
            if x.shape == shape:
                return x
            return CudaArray(x._dev.reshape(shape))

        cuda_ns = SimpleNamespace(
            __name__="benchmark_cuda_ns",
            float64=np_api.float64,
            complex128=np_api.complex128,
            int32=np_api.int32,
            int64=np_api.int64,
            uint64=np_api.uint64,
            bool=np_api.bool,
            isdtype=np_api.isdtype,
            asarray=lambda x, dtype=None, device=None, copy=None: CudaArray(  # noqa: ARG005
                cuda.to_device(np.asarray(_host(x), dtype=dtype, copy=copy))
            ),
            empty=lambda shape, dtype=None, device=None: CudaArray(  # noqa: ARG005
                cuda.device_array(shape, dtype=np.dtype(dtype))
            ),
            full=lambda shape, fill_value, dtype=None, device=None: CudaArray(  # noqa: ARG005
                cuda.to_device(np.full(shape, fill_value, dtype=dtype))
            ),
            zeros=lambda shape, dtype=None, device=None: CudaArray(  # noqa: ARG005
                cuda.to_device(np.zeros(shape, dtype=dtype))
            ),
            broadcast_arrays=_broadcast,
            reshape=_reshape,
            astype=lambda x, dtype, copy=True: CudaArray(  # noqa: ARG005
                cuda.to_device(np.asarray(_host(x), dtype=dtype))
            ),
        )
        return cuda_ns

    def _to_numpy(arr: Any) -> np.ndarray:
        if hasattr(arr, "to_host"):
            return np.asarray(arr.to_host())
        return np.asarray(arr)

    def _make_jax_evaluator(jfn: Any, z_dev: Any, orders: int) -> Callable[[], Any]:
        compiled = [jax.jit(lambda z, _n=order: jfn(_n, z)) for order in range(orders)]

        def _run() -> Any:
            res = jnp.stack([fn(z_dev) for fn in compiled], axis=-1)
            res.block_until_ready()
            return res

        return _run

    def _make_scipy_evaluator(
        sfn: Any, nu_grid: np.ndarray, z_col: np.ndarray
    ) -> Callable[[], Any]:
        return lambda: sfn(nu_grid, z_col)

    def _make_nb_cpu_evaluator(nfn: Any, z_host: np.ndarray, orders: int) -> Callable[[], Any]:
        return lambda: nfn(0.0, z_host, orders)

    def _make_nb_cuda_evaluator(nfn: Any, z_dev: Any, orders: int) -> Callable[[], Any]:
        def _run() -> Any:
            out = nfn(0.0, z_dev, orders)
            cuda.synchronize()
            return out

        return _run

    def _time_backend(
        family_name: str,
        backend_name: str,
        fn: Callable[[], Any],
        ref_arr: np.ndarray,
        num_repeats: int,
    ) -> list[float]:
        warmup = _to_numpy(fn())
        if warmup.shape != ref_arr.shape or not np.all(np.isfinite(warmup)):
            raise RuntimeError(
                f"{family_name}/{backend_name} returned unexpected shape or non-finite values"
            )
        rel_err = float(
            np.max(np.abs(warmup - ref_arr) / np.maximum(np.abs(ref_arr), 1e-300)),
        )
        if rel_err >= 1e-10:
            raise RuntimeError(
                f"{family_name}/{backend_name} max relative error {rel_err:.3e} >= 1e-10"
            )
        times_ms: list[float] = []
        for _ in range(num_repeats):
            t0 = time.perf_counter()
            fn()
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1e3)
        return times_ms

    cuda_ns = _make_cuda_namespace()

    rng = np.random.default_rng(seed)
    radii = rng.uniform(0.5, 20.0, n_entries)
    angles = rng.uniform(-np.pi, np.pi, n_entries)
    z_np = (radii * np.exp(1j * angles)).astype(np.complex128)
    nu_row = np.arange(n_orders, dtype=np.float64)[None, :]
    z_col = z_np[:, None]

    z_jax = jax.device_put(z_np)
    z_jax.block_until_ready()
    z_nb_gpu = cuda_ns.asarray(z_np)
    cuda.synchronize()

    families = (
        ("J", sp_special.jv, jax_special.jn, nb.jv_all),
        ("Y", sp_special.yv, jax_special.yn, nb.yv_all),
        ("I", sp_special.iv, jax_special.iv, nb.iv_all),
        ("K", sp_special.kv, jax_special.kn, nb.kv_all),
    )

    records: list[dict[str, Any]] = []
    medians: dict[str, dict[str, float]] = {}

    for family_name, sp_fn, jax_fn, nb_fn in families:
        ref = np.asarray(sp_fn(nu_row, z_col))
        evaluators = (
            ("scipy.special (CPU)", _make_scipy_evaluator(sp_fn, nu_row, z_col)),
            ("jax.scipy.special (CUDA)", _make_jax_evaluator(jax_fn, z_jax, n_orders)),
            ("numba-bessel (CPU)", _make_nb_cpu_evaluator(nb_fn, z_np, n_orders)),
            ("numba-bessel (CUDA)", _make_nb_cuda_evaluator(nb_fn, z_nb_gpu, n_orders)),
        )
        fam_medians: dict[str, float] = {}
        for backend_name, runner in evaluators:
            samples_ms = _time_backend(family_name, backend_name, runner, ref, repeats)
            med_ms = float(np.median(samples_ms))
            fam_medians[backend_name] = med_ms
            for rep_idx, ms in enumerate(samples_ms):
                records.append({
                    "family": family_name,
                    "backend": backend_name,
                    "repeat": rep_idx,
                    "time_ms": ms,
                    "n_entries": n_entries,
                    "n_orders": n_orders,
                    "throughput_mevals_s": (n_entries * n_orders) / (ms * 1e3),
                })
        medians[family_name] = fam_medians
        sys.stdout.write(
            f"{family_name}: "
            + ", ".join(f"{name}={val:.3f} ms" for name, val in fam_medians.items())
            + "\n",
        )
        sys.stdout.flush()

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "family",
                "backend",
                "repeat",
                "time_ms",
                "n_entries",
                "n_orders",
                "throughput_mevals_s",
            ],
        )
        writer.writeheader()
        writer.writerows(records)

    def _get_cpu_name() -> str:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        return platform.processor() or platform.machine()

    raw_dev = cuda.get_current_device().name
    gpu_name = raw_dev.decode() if isinstance(raw_dev, bytes) else str(raw_dev)
    meta = {
        "n_entries": n_entries,
        "n_orders": n_orders,
        "nu_start": 0,
        "repeats": repeats,
        "seed": seed,
        "cpu_name": _get_cpu_name(),
        "cpu_threads": os.cpu_count() or 1,
        "gpu_name": gpu_name,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "backends": [
            "scipy.special (CPU)",
            "jax.scipy.special (CUDA)",
            "numba-bessel (CPU)",
            "numba-bessel (CUDA)",
        ],
        "versions": {
            "numba_bessel": version("numba-bessel"),
            "scipy": version("scipy"),
            "jax": version("jax"),
            "numba_cuda_mlir": version("numba-cuda-mlir"),
        },
        "medians_ms": medians,
    }
    meta_path = output_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


@app.command
def benchmark_plot(
    input_dir: Path = Path("benchmark"),
    output_path: Path | None = None,
) -> None:
    """Plot benchmark comparison bars across backends and Bessel families."""
    import json

    matplotlib = cast("Any", import_module("matplotlib"))
    matplotlib.use("Agg")
    plt = cast("Any", import_module("matplotlib.pyplot"))
    pd = cast("Any", import_module("pandas"))
    sns = cast("Any", import_module("seaborn"))

    def _fmt_ms(val: float) -> str:
        if val < 0.1:
            return f"{val:.3f}"
        if val < 10.0:
            return f"{val:.2f}"
        if val < 100.0:
            return f"{val:.1f}"
        return f"{val:,.0f}"

    csv_path = input_dir / "results.csv"
    df = pd.read_csv(csv_path)

    meta: dict[str, Any] = {}
    meta_path = input_dir / "metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    n_entries = int(meta.get("n_entries", df["n_entries"].iloc[0]))
    n_orders = int(meta.get("n_orders", df["n_orders"].iloc[0]))
    repeats = int(meta.get("repeats", df["repeat"].nunique()))
    cpu_name = str(meta.get("cpu_name", ""))
    cpu_threads = int(meta.get("cpu_threads", 0))
    gpu_name = str(meta.get("gpu_name", ""))

    families = ["J", "Y", "I", "K"]
    backends = [
        "scipy.special (CPU)",
        "jax.scipy.special (CUDA)",
        "numba-bessel (CPU)",
        "numba-bessel (CUDA)",
    ]
    palette = {
        "scipy.special (CPU)": "#6c757d",
        "jax.scipy.special (CUDA)": "#4c72b0",
        "numba-bessel (CPU)": "#dd8452",
        "numba-bessel (CUDA)": "#55a868",
    }

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=180)
    sns.barplot(
        data=df,
        x="family",
        y="time_ms",
        hue="backend",
        order=families,
        hue_order=backends,
        palette=palette,
        estimator="median",
        errorbar=None,
        ax=ax,
    )
    ax.set_yscale("log")
    ax.set_xlabel(f"Bessel Function Family (consecutive integer orders $\\nu = 0..{n_orders - 1}$)")
    ax.set_ylabel("Steady-State Median Runtime (ms, log scale, lower is faster)")

    total_evals = n_entries * n_orders
    fig.suptitle(
        f"Complex Bessel Sequence Benchmark (J, Y, I, K | complex128 | "
        f"{n_entries:,} points $\\times$ {n_orders} orders = {total_evals:,} evaluations)",
        y=0.975,
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.922,
        f"Steady-state median wall time over {repeats} repeats "
        f"(JIT compilation excluded; orders $\\nu = 0..{n_orders - 1}$, "
        "$|z| \\in [0.5, 20]$, $\\arg z \\in [-\\pi, \\pi]$)",
        ha="center",
        va="top",
        fontsize=9.5,
        color="#333333",
    )
    hw_parts: list[str] = []
    if cpu_name:
        hw_parts.append(
            f"CPU: {cpu_name} ({cpu_threads} threads)" if cpu_threads > 0 else f"CPU: {cpu_name}"
        )
    if gpu_name:
        hw_parts.append(f"GPU: {gpu_name}")
    if hw_parts:
        fig.text(
            0.5,
            0.880,
            "  |  ".join(hw_parts),
            ha="center",
            va="top",
            fontsize=9,
            color="#555555",
        )

    for container in ax.containers:
        labels = [_fmt_ms(float(bar.get_height())) for bar in container]
        ax.bar_label(container, labels=labels, padding=3, fontsize=7.5)

    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min, y_max * 2.1)
    ax.legend(
        title=None,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=True,
        fontsize=9.5,
    )

    out_file = output_path if output_path is not None else input_dir / "benchmark.png"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(top=0.77, bottom=0.11, left=0.09, right=0.98)
    fig.savefig(out_file, dpi=180, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
