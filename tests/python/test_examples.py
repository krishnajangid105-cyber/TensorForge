import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_train_mnist_synthetic_smoke():
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "train_mnist.py"), "--synthetic", "--epochs", "2", "--min-accuracy", "0.9"],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "epoch 2" in result.stdout


def test_train_mnist_mlp_synthetic():
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "train_mnist.py"), "--synthetic", "--model", "mlp", "--epochs", "2",
         "--min-accuracy", "0.9"],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def run_minigpt(*extra):
    return subprocess.run([sys.executable, str(ROOT / "examples" / "train_minigpt.py"), *extra], capture_output=True, text=True, timeout=300)


def test_train_minigpt_quick_logs_checkpoints_and_resumes(tmp_path):
    log, ckpt = tmp_path / "log.csv", tmp_path / "model.ckpt"
    first = run_minigpt("--quick", "--log", str(log), "--checkpoint", str(ckpt), "--generate", "40")
    assert first.returncode == 0, first.stdout + first.stderr
    assert "--- sample ---" in first.stdout and ckpt.exists()
    rows = log.read_text().strip().splitlines()
    assert rows[0] == "step,train_loss,val_loss,lr,tokens_seen,tokens_per_sec" and len(rows) == 3

    resumed = run_minigpt("--quick", "--steps", "60", "--log", str(log), "--checkpoint", str(ckpt), "--resume", str(ckpt))
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert "start_step=40" in resumed.stdout
    assert len(log.read_text().strip().splitlines()) == 4 and "step    60" in resumed.stdout


def test_benchmark_script_quick_mode(tmp_path):
    import pytest

    pytest.importorskip("matplotlib")
    result = subprocess.run([sys.executable, str(ROOT / "benchmarks" / "bench_vs_pytorch.py"), "--quick", "--out", str(tmp_path)],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    for name in ("bench_vs_pytorch.csv", "bench_vs_pytorch_raw.csv", "machine.json", "summary.md", "gemm_gflops.png", "mlp_latency.png"):
        assert (tmp_path / name).stat().st_size > 0, name
    assert "tf_fused" in (tmp_path / "summary.md").read_text()
