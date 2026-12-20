#!/usr/bin/env python3
"""Reproducible TensorForge benchmarks: unfused vs fused vs INT8 vs NumPy vs PyTorch (CPU).

Writes raw per-sample timings, a summary CSV, markdown tables, machine info and
PNG charts to benchmarks/results/. Every number comes from running this script.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import tensorforge as tf  # noqa: E402
from tensorforge import nn  # noqa: E402

RESULTS = ROOT / "benchmarks" / "results"
COLORS = {"tf_naive": "#b0b0b0", "tf_tiled": "#8c96c6", "tf_simd_omp": "#1f77b4", "tf_unfused": "#6baed6",
          "tf_fused": "#08519c", "tf_int8": "#238b45", "numpy": "#fd8d3c", "torch": "#d62728",
          "tf_fp32": "#08519c"}

summary: list[dict] = []
raw: list[dict] = []


def measure(fn, min_time: float, min_reps: int = 5, max_reps: int = 400, warmup: int = 3) -> list[float]:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    start = time.perf_counter()
    while len(samples) < min_reps or (time.perf_counter() - start < min_time and len(samples) < max_reps):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return samples


def record(bench: str, variant: str, size: str, samples: list[float], flops: float | None = None, **extra) -> dict:
    ms = np.array(samples) * 1e3
    row = {"benchmark": bench, "variant": variant, "size": size, "median_ms": float(np.median(ms)),
           "p10_ms": float(np.percentile(ms, 10)), "p90_ms": float(np.percentile(ms, 90)), "samples": len(ms)}
    if flops:
        row["gflops"] = flops / (row["median_ms"] / 1e3) / 1e9
    row.update(extra)
    summary.append(row)
    for i, v in enumerate(ms):
        raw.append({"benchmark": bench, "variant": variant, "size": size, "sample": i, "ms": float(v)})
    print(f"  {bench:<12} {variant:<12} {size:<14} {row['median_ms']:9.3f} ms"
          + (f"  {row['gflops']:7.1f} GFLOPS" if flops else ""), flush=True)
    return row


def machine_info() -> dict:
    cpu = ""
    flags: set[str] = set()
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name") and not cpu:
            cpu = line.split(":", 1)[1].strip()
        if line.startswith("flags") and not flags:
            flags = set(line.split(":", 1)[1].split())
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        if subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip():
            commit += "+uncommitted"
    except OSError:
        commit = ""
    return {"cpu": cpu, "logical_cores": os.cpu_count(), "simd_flags": sorted(flags & {"avx", "avx2", "fma", "avx512f", "avx512_vnni", "avx_vnni"}),
            "platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
            "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "tensorforge": tf.__version__,
            "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS", ""), "git_commit": commit,
            "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def bench_gemm(args) -> None:
    print("GEMM")
    for n in args.gemm_sizes:
        a, b = tf.randn([n, n]), tf.randn([n, n])
        an, bn = a.numpy(), b.numpy()
        at, bt = torch.from_numpy(an), torch.from_numpy(bn)
        flops = 2.0 * n ** 3
        cases = [("tf_simd_omp", lambda: tf.matmul(a, b, tf.GemmBackend.simd_omp)), ("tf_tiled", lambda: tf.matmul(a, b, tf.GemmBackend.tiled)),
                 ("numpy", lambda: an @ bn), ("torch", lambda: torch.mm(at, bt))]
        if n <= 512:
            cases.insert(1, ("tf_naive", lambda: tf.matmul(a, b, tf.GemmBackend.naive)))
        for variant, fn in cases:
            record("gemm", variant, f"{n}x{n}", measure(fn, args.min_time, min_reps=3, max_reps=100), flops)


def bench_mlp(args) -> None:
    print("MLP inference (784-512-512-10)")
    tf.manual_seed(0)
    dims = [784, 512, 512, 10]
    layers = []
    for i in range(3):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < 2:
            layers.append(nn.ReLU())
    model = nn.Sequential(*layers)
    linears = [m for m in layers if isinstance(m, nn.Linear)]
    qmodel = tf.quantize_model(model)
    weights = [(m.weight.numpy().copy(), m.bias.numpy().copy()) for m in linears]
    torch_model = torch.nn.Sequential(*[
        torch.nn.Linear(dims[i], dims[i + 1]) if j % 2 == 0 else torch.nn.ReLU()
        for i in range(3) for j in range(2 if i < 2 else 1)])
    with torch.no_grad():
        for tl, (w, b) in zip([m for m in torch_model if isinstance(m, torch.nn.Linear)], weights):
            tl.weight.copy_(torch.from_numpy(w))
            tl.bias.copy_(torch.from_numpy(b))

    def numpy_forward(x):
        for i, (w, b) in enumerate(weights):
            x = x @ w.T + b
            if i < 2:
                x = np.maximum(x, 0)
        return x

    for batch in args.mlp_batches:
        x = tf.randn([batch, dims[0]])
        xn, xt = x.numpy(), torch.from_numpy(x.numpy())
        compiled = tf.compile(lambda t: model(t))
        with tf.no_grad():
            reference = model(x).numpy()
        diffs = {"tf_fused": np.abs(compiled(x).numpy() - reference).max(),
                 "tf_int8": np.abs(qmodel(x).numpy() - reference).max(),
                 "numpy": np.abs(numpy_forward(xn) - reference).max(),
                 "torch": np.abs(torch_model(xt).detach().numpy() - reference).max()}
        flops = 2.0 * batch * sum(dims[i] * dims[i + 1] for i in range(3))

        def unfused():
            with tf.no_grad():
                return model(x)

        def int8():
            with tf.no_grad():
                return qmodel(x)

        def torch_run():
            with torch.inference_mode():
                return torch_model(xt)

        for variant, fn in [("tf_unfused", unfused), ("tf_fused", lambda: compiled(x)), ("tf_int8", int8),
                            ("numpy", lambda: numpy_forward(xn)), ("torch", torch_run)]:
            record("mlp", variant, f"batch={batch}", measure(fn, args.min_time), flops, max_abs_diff_vs_fp32=float(diffs.get(variant, 0.0)))


def bench_elementwise(args) -> None:
    print("Elementwise chain relu(a*b + a)*2 - b")
    for n in args.elementwise_sizes:
        a, b = tf.randn([n, n]), tf.randn([n, n])
        an, bn = a.numpy(), b.numpy()
        at, bt = torch.from_numpy(an), torch.from_numpy(bn)

        def eager():
            return tf.relu(a * b + a) * 2.0 - b

        compiled = tf.compile(lambda p, q: tf.relu(p * q + p) * 2.0 - q)
        np.testing.assert_allclose(compiled(a, b).numpy(), eager().numpy(), atol=1e-5)
        for variant, fn in [("tf_unfused", eager), ("tf_fused", lambda: compiled(a, b)),
                            ("numpy", lambda: np.maximum(an * bn + an, 0) * 2.0 - bn),
                            ("torch", lambda: torch.relu(at * bt + at) * 2.0 - bt)]:
            record("elementwise", variant, f"{n}x{n}", measure(fn, args.min_time))


def bench_mnist_accuracy(args) -> None:
    print("INT8 accuracy on real MNIST (784-128-10 MLP)")
    from tensorforge import optim
    from tensorforge.data import DataLoader, load_mnist

    try:
        train, test = load_mnist(args.mnist_dir, True), load_mnist(args.mnist_dir, False)
    except Exception as exc:  # noqa: BLE001 - offline machines simply skip this section
        print(f"  skipped (MNIST unavailable: {str(exc).splitlines()[0]})")
        return
    tf.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    opt, loss_fn = optim.AdamW(model.parameters(), lr=2e-3), nn.CrossEntropyLoss()
    for _ in range(args.mnist_epochs):
        for x, y in DataLoader(train, 64, shuffle=True):
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()

    def accuracy(m):
        with tf.no_grad():
            return sum(tf.count_equal(tf.argmax(m(x)), y) for x, y in DataLoader(test, 500)) / len(test)

    fp32 = accuracy(model)
    rows = [("tf_fp32", "fp32", model), ("tf_int8", "int8_per_channel", tf.quantize_model(model)),
            ("tf_int8", "int8_per_tensor", tf.quantize_model(model, per_channel=False))]
    for variant, tag, m in rows:
        acc = accuracy(m)
        summary.append({"benchmark": "mnist_accuracy", "variant": variant, "size": tag, "accuracy": acc,
                        "accuracy_drop_vs_fp32": fp32 - acc, "epochs": args.mnist_epochs})
        print(f"  {tag:<18} test accuracy {acc:.4f} (drop {fp32 - acc:+.4f})", flush=True)


def bench_minigpt(args) -> None:
    ckpt = Path(args.checkpoint) if args.checkpoint else None
    if not ckpt or not ckpt.exists() or not args.text or not Path(args.text).exists():
        print("Mini-GPT FP32 vs INT8: skipped (needs --checkpoint and --text; see README)")
        return
    print("Mini-GPT FP32 vs INT8")
    from tensorforge.data import CharTokenizer
    from tensorforge.models import MiniGPT

    state = tf.load(ckpt)
    cfg = state["config"]
    text = Path(args.text).read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    data = tok.encode(text)
    val = data[int(0.9 * data.shape[0]):].contiguous()
    model = MiniGPT(cfg["vocab"], cfg["block"], cfg["layers"], cfg["heads"], cfg["embd"])
    model.load_state_dict(state["model"])
    qmodel = tf.quantize_model(model)
    loss_fn = nn.CrossEntropyLoss()

    def val_loss(m, batches=args.val_batches):
        tf.manual_seed(123)
        total = 0.0
        with tf.no_grad():
            for _ in range(batches):
                starts = tf.randint(0, val.shape[0] - cfg["block"] - 1, [16])
                x, y = tf.gather_windows(val, starts, cfg["block"]), tf.gather_windows(val, starts, cfg["block"], 1)
                total += loss_fn(m(x), y).item()
        return total / batches

    fp_loss, q_loss = val_loss(model), val_loss(qmodel)
    linear_params = sum(p.numel() for p in model.parameters() if p.ndim == 2 and p is not model.tok.weight and p is not model.pos.weight)
    x = tf.randint(0, cfg["vocab"], [8, cfg["block"]])
    tokens = 8 * cfg["block"]
    for variant, m, loss in [("tf_fp32", model, fp_loss), ("tf_int8", qmodel, q_loss)]:
        def fwd(m=m):
            with tf.no_grad():
                return m(x)

        row = record("minigpt", variant, f"batch=8,T={cfg['block']}", measure(fwd, args.min_time), val_loss=loss,
                     val_perplexity=float(np.exp(loss)), linear_weight_bytes=linear_params * (4 if variant == "tf_fp32" else 1))
        row["tokens_per_sec"] = tokens / (row["median_ms"] / 1e3)
        print(f"     val loss {loss:.4f} (ppl {np.exp(loss):.3f}), {row['tokens_per_sec']:,.0f} tok/s")


def grouped_bars(ax, groups: list[str], variants: list[str], values: dict, errs: dict, ylabel: str, log: bool = False) -> None:
    width = 0.8 / len(variants)
    for i, v in enumerate(variants):
        xs = np.arange(len(groups)) + (i - (len(variants) - 1) / 2) * width
        ys = [values.get((g, v), np.nan) for g in groups]
        es = np.array([errs.get((g, v), (0, 0)) for g in groups]).T
        ax.bar(xs, ys, width, label=v, color=COLORS.get(v), yerr=es if errs else None, capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(np.arange(len(groups)), groups)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)


def chart(bench: str, key: str, ylabel: str, title: str, filename: str, log: bool = False) -> None:
    rows = [r for r in summary if r["benchmark"] == bench and key in r]
    if not rows:
        return
    groups = list(dict.fromkeys(r["size"] for r in rows))
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    values = {(r["size"], r["variant"]): r[key] for r in rows}
    errs = {}
    if key == "median_ms":
        errs = {(r["size"], r["variant"]): (r["median_ms"] - r["p10_ms"], r["p90_ms"] - r["median_ms"]) for r in rows}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    grouped_bars(ax, groups, variants, values, errs, ylabel, log)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(RESULTS / filename, dpi=140)
    plt.close(fig)


def chart_cpp_gemm() -> None:
    path = RESULTS / "gemm.csv"
    if not path.exists():
        return
    lines = path.read_text().splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("name,")), None)
    if start is None:
        return
    values, errs = {}, {}
    for row in csv.DictReader(lines[start:]):
        m = re.match(r"gemm/(\w+)/(\d+)/", row["name"].strip('"'))
        if m:
            values[(f"{m[2]}x{m[2]}", m[1])] = float(row["GFLOPS"])
    groups = sorted({g for g, _ in values}, key=lambda g: int(g.split("x")[0]))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    grouped_bars(ax, groups, ["naive", "tiled", "simd_omp"], values, {}, "GFLOPS (higher is better)", log=True)
    for patch_set in ax.containers:
        ax.bar_label(patch_set, fmt="%.1f", fontsize=7, padding=1)
    ax.set_title("C++ GEMM backends (Google Benchmark, single precision)")
    fig.tight_layout()
    fig.savefig(RESULTS / "gemm_cpp_gflops.png", dpi=140)
    plt.close(fig)


def chart_training() -> None:
    path = RESULTS / "minigpt_train_log.csv"
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open()))
    steps = [int(r["step"]) for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    a1.plot(steps, [float(r["train_loss"]) for r in rows], label="train", marker="o", ms=3)
    a1.plot(steps, [float(r["val_loss"]) for r in rows], label="val", marker="s", ms=3)
    a1.set_xlabel("step")
    a1.set_ylabel("cross-entropy (nats/char)")
    a1.set_title("Mini-GPT loss curve")
    a1.legend()
    a1.grid(alpha=0.3)
    a2.plot(steps, [float(r["tokens_per_sec"]) for r in rows], color="#238b45", marker="o", ms=3)
    a2.set_xlabel("step")
    a2.set_ylabel("tokens / second")
    a2.set_title("Training throughput")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "minigpt_training.png", dpi=140)
    plt.close(fig)


def cpp_gemm_table() -> str:
    path = RESULTS / "gemm.csv"
    if not path.exists():
        return ""
    lines = path.read_text().splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("name,")), None)
    if start is None:
        return ""
    out = ["**gemm_cpp** (Google Benchmark, `benchmarks/bench_gemm.cpp`)", "", "| size | backend | time ms | GFLOPS |", "|---|---|---|---|"]
    for row in csv.DictReader(lines[start:]):
        m = re.match(r"gemm/(\w+)/(\d+)/", row["name"].strip('"'))
        if m:
            out.append(f"| {m[2]}x{m[2]} | {m[1]} | {float(row['real_time']):.3f} | {float(row['GFLOPS']):.1f} |")
    return "\n".join(out) + "\n"


def markdown_tables() -> str:
    def table(bench: str, cols: list[tuple[str, str]], extra_note: str = "") -> str:
        rows = [r for r in summary if r["benchmark"] == bench]
        if not rows:
            return ""
        out = [f"**{bench}**{extra_note}", "", "| size | variant | " + " | ".join(h for h, _ in cols) + " |", "|---|---|" + "---|" * len(cols)]
        for r in rows:
            def fmt(key: str) -> str:
                if key not in r:
                    return ""
                digits = 4 if key.startswith("accuracy") else 3 if ("ms" in key or key in ("val_loss", "val_perplexity", "max_abs_diff_vs_fp32")) else 1
                return format(r[key], f".{digits}f")

            out.append(f"| {r['size']} | {r['variant']} | " + " | ".join(fmt(k) for _, k in cols) + " |")
        return "\n".join(out) + "\n"

    parts = [cpp_gemm_table(), table("gemm", [("median ms", "median_ms"), ("GFLOPS", "gflops")]),
             table("mlp", [("median ms", "median_ms"), ("p10 ms", "p10_ms"), ("p90 ms", "p90_ms"), ("max abs diff vs FP32", "max_abs_diff_vs_fp32")]),
             table("elementwise", [("median ms", "median_ms"), ("p10 ms", "p10_ms"), ("p90 ms", "p90_ms")]),
             table("mnist_accuracy", [("test accuracy", "accuracy"), ("drop vs FP32", "accuracy_drop_vs_fp32")]),
             table("minigpt", [("median ms", "median_ms"), ("val loss", "val_loss"), ("val ppl", "val_perplexity"), ("tokens/s", "tokens_per_sec")])]
    return "\n".join(p for p in parts if p)


def main() -> int:
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="small sizes and short timings (CI smoke test)")
    parser.add_argument("--min-time", type=float, default=0.5, help="seconds of sampling per variant")
    parser.add_argument("--checkpoint", default="", help="Mini-GPT checkpoint from examples/train_minigpt.py --checkpoint")
    parser.add_argument("--text", default="", help="corpus the checkpoint was trained on (for validation loss)")
    parser.add_argument("--val-batches", type=int, default=40)
    parser.add_argument("--mnist-dir", default="data/mnist")
    parser.add_argument("--mnist-epochs", type=int, default=2)
    parser.add_argument("--skip-mnist", action="store_true")
    parser.add_argument("--out", default=str(RESULTS))
    parser.add_argument("--replot", action="store_true", help="redraw charts and tables from the saved CSVs without measuring")
    args = parser.parse_args()
    args.gemm_sizes, args.mlp_batches, args.elementwise_sizes = [256, 512, 1024, 2048], [1, 32, 256], [256, 1024]
    if args.quick:
        args.min_time, args.gemm_sizes, args.mlp_batches, args.elementwise_sizes = 0.02, [64, 128], [1, 16], [128]
        args.val_batches, args.mnist_epochs, args.skip_mnist = 2, 1, True
    RESULTS = Path(args.out)
    RESULTS.mkdir(parents=True, exist_ok=True)

    if args.replot:
        for row in csv.DictReader(open(RESULTS / "bench_vs_pytorch.csv")):
            summary.append({k: (float(v) if k not in ("benchmark", "variant", "size") else v) for k, v in row.items() if v != ""})
    else:
        info = machine_info()
        print(json.dumps(info, indent=1))
        bench_gemm(args)
        bench_mlp(args)
        bench_elementwise(args)
        if not args.skip_mnist:
            bench_mnist_accuracy(args)
        bench_minigpt(args)

        (RESULTS / "machine.json").write_text(json.dumps(info, indent=2) + "\n")
        fields = sorted({k for r in summary for k in r}, key=lambda k: (k not in ("benchmark", "variant", "size"), k))
        with open(RESULTS / "bench_vs_pytorch.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(summary)
        with open(RESULTS / "bench_vs_pytorch_raw.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["benchmark", "variant", "size", "sample", "ms"])
            writer.writeheader()
            writer.writerows(raw)
    (RESULTS / "summary.md").write_text(markdown_tables())

    chart("gemm", "gflops", "GFLOPS (higher is better)", "Square float32 GEMM, single machine", "gemm_gflops.png", log=True)
    chart("mlp", "median_ms", "latency, ms (lower is better)", "MLP 784-512-512-10 inference", "mlp_latency.png", log=True)
    chart("elementwise", "median_ms", "latency, ms (lower is better)", "relu(a*b + a)*2 - b", "elementwise_latency.png")
    chart("minigpt", "median_ms", "latency, ms (lower is better)", "Mini-GPT forward, FP32 vs INT8", "minigpt_int8_latency.png")
    chart_cpp_gemm()
    chart_training()
    print(f"wrote results to {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
