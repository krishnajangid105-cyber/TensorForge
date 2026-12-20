"""Train a small CNN or MLP on MNIST (or an offline synthetic stand-in) with TensorForge."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import tensorforge as tf  # noqa: E402
from tensorforge import nn, optim  # noqa: E402
from tensorforge.data import DataLoader, TensorDataset, load_mnist, synthetic_mnist  # noqa: E402


def build_model(kind: str) -> nn.Module:
    if kind == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    return nn.Sequential(
        nn.Conv2D(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2D(2),
        nn.Conv2D(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2D(2),
        nn.Flatten(), nn.Linear(16 * 7 * 7, 10),
    )


def evaluate(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct = total = 0
    with tf.no_grad():
        for x, y in loader:
            correct += tf.count_equal(tf.argmax(model(x)), y)
            total += y.shape[0]
    model.train()
    return correct / total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="use a tiny generated dataset instead of downloading MNIST")
    parser.add_argument("--model", choices=["cnn", "mlp"], default="cnn")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--limit", type=int, default=0, help="use only the first N training samples")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", default="data/mnist")
    parser.add_argument("--min-accuracy", type=float, default=0.0, help="exit non-zero if final test accuracy is lower")
    args = parser.parse_args()

    tf.manual_seed(args.seed)
    if args.synthetic:
        train_set, test_set = synthetic_mnist()
    else:
        train_set, test_set = load_mnist(args.data_dir, True), load_mnist(args.data_dir, False)
    if args.limit:
        train_set = TensorDataset(*train_set.batch(slice(0, args.limit)))

    model = build_model(args.model)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True)
    test_loader = DataLoader(test_set, 256)
    print(f"model={args.model} params={model.num_parameters():,} train={len(train_set)} test={len(test_set)}")

    accuracy = 0.0
    for epoch in range(1, args.epochs + 1):
        start, running, batches = time.perf_counter(), 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item()
            batches += 1
        accuracy = evaluate(model, test_loader)
        print(f"epoch {epoch}: loss={running / batches:.4f} test_acc={accuracy:.4f} time={time.perf_counter() - start:.1f}s")

    if accuracy < args.min_accuracy:
        print(f"FAIL: accuracy {accuracy:.4f} below required {args.min_accuracy:.4f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
