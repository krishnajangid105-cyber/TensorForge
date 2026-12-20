"""Train a character-level Mini-GPT on TinyShakespeare with TensorForge.

Runs out of the box on the bundled sample; use --download for the full corpus.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import tensorforge as tf  # noqa: E402
from tensorforge import nn, optim  # noqa: E402
from tensorforge.data import CharTokenizer  # noqa: E402
from tensorforge.models import MiniGPT  # noqa: E402

SAMPLE = ROOT / "examples" / "data" / "tinyshakespeare_sample.txt"
FULL_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load_text(args) -> str:
    if args.data:
        return Path(args.data).read_text(encoding="utf-8")
    if args.download:
        target = Path(args.data_dir) / "tinyshakespeare.txt"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(urllib.request.urlopen(FULL_URL, timeout=60).read())
        return target.read_text(encoding="utf-8")
    return SAMPLE.read_text(encoding="utf-8")


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def get_batch(data: tf.Tensor, batch_size: int, block_size: int):
    starts = tf.randint(0, data.shape[0] - block_size - 1, [batch_size])
    return tf.gather_windows(data, starts, block_size), tf.gather_windows(data, starts, block_size, 1)


def estimate_loss(model, loss_fn, data, args) -> float:
    model.eval()
    total = 0.0
    with tf.no_grad():
        for _ in range(args.eval_batches):
            x, y = get_batch(data, args.batch_size, args.block_size)
            total += loss_fn(model(x), y).item()
    model.train()
    return total / args.eval_batches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="path to a UTF-8 text corpus")
    parser.add_argument("--download", action="store_true", help="fetch the full TinyShakespeare corpus")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--embd", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--log", default="", help="CSV file for the loss curve and throughput")
    parser.add_argument("--checkpoint", default="", help="save model + optimizer state here")
    parser.add_argument("--resume", default="", help="continue from a checkpoint written by --checkpoint")
    parser.add_argument("--time-budget", type=float, default=0.0, help="stop (and checkpoint) after this many seconds")
    parser.add_argument("--generate", type=int, default=0, help="sample this many characters at the end")
    parser.add_argument("--quick", action="store_true", help="tiny smoke-test configuration")
    if "--quick" in sys.argv[1:]:  # presets change defaults only, so explicit flags still win
        parser.set_defaults(steps=40, layers=2, embd=64, block_size=32, batch_size=16, eval_interval=20,
                            eval_batches=2, warmup=5)
    args = parser.parse_args()

    tf.manual_seed(args.seed)
    text = load_text(args)
    tokenizer = CharTokenizer(text)
    data = tokenizer.encode(text)
    split = int(0.9 * data.shape[0])
    train_data, val_data = data[:split].contiguous(), data[split:].contiguous()

    model = MiniGPT(tokenizer.vocab_size, args.block_size, args.layers, args.heads, args.embd)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()
    start_step = 0
    if args.resume:
        state = tf.load(args.resume)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optim"])
        start_step = state["step"]
    print(f"params={model.num_parameters():,} vocab={tokenizer.vocab_size} chars={data.shape[0]:,} "
          f"layers={args.layers} embd={args.embd} block={args.block_size} batch={args.batch_size} start_step={start_step}")

    log = None
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        fresh = not (args.resume and Path(args.log).exists())
        log = open(args.log, "a" if not fresh else "w")
        if fresh:
            log.write("step,train_loss,val_loss,lr,tokens_seen,tokens_per_sec\n")

    tokens_per_step = args.batch_size * args.block_size
    began = time.perf_counter()
    window_start, window_tokens = began, 0
    step = start_step
    for step in range(start_step, args.steps):
        optimizer.lr = lr_at(step, args)
        x, y = get_batch(train_data, args.batch_size, args.block_size)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optim.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        window_tokens += tokens_per_step

        last = step + 1 == args.steps
        out_of_time = args.time_budget and time.perf_counter() - began > args.time_budget
        if (step + 1) % args.eval_interval == 0 or last or out_of_time:
            now = time.perf_counter()
            rate = window_tokens / (now - window_start)
            val = estimate_loss(model, loss_fn, val_data, args)
            print(f"step {step + 1:5d} | train {loss.item():.4f} | val {val:.4f} | lr {optimizer.lr:.2e} | {rate:,.0f} tok/s")
            if log:
                log.write(f"{step + 1},{loss.item():.6f},{val:.6f},{optimizer.lr:.6e},{(step + 1) * tokens_per_step},{rate:.1f}\n")
                log.flush()
            window_start, window_tokens = time.perf_counter(), 0
        if out_of_time:
            step += 1
            break
    else:
        step = args.steps

    if args.checkpoint:
        tf.save({"model": model.state_dict(), "optim": optimizer.state_dict(), "step": step,
                 "config": {"vocab": tokenizer.vocab_size, "block": args.block_size, "layers": args.layers,
                            "heads": args.heads, "embd": args.embd, "chars": "".join(tokenizer.chars)}}, args.checkpoint)
        print(f"saved checkpoint at step {step} -> {args.checkpoint}")
    if args.generate:
        prompt = tf.zeros([1, 1], dtype=tf.int32)
        print("--- sample ---")
        print(tokenizer.decode(model.generate(prompt, args.generate, 0.8)[0]))
    if log:
        log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
