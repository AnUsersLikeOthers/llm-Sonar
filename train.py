from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from sonar.model import SonarModel


def make_batch(
    data: bytes, seq_len: int, batch_size: int, rng: random.Random
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError("the corpus is too small for the requested sequence length")
    starts = [rng.randint(0, max_start) for _ in range(batch_size)]
    x = torch.tensor(
        [list(data[start : start + seq_len]) for start in starts],
        dtype=torch.long,
    )
    y = torch.tensor(
        [list(data[start + 1 : start + seq_len + 1]) for start in starts],
        dtype=torch.long,
    )
    return x, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.txt"))
    parser.add_argument(
        "--output", type=Path, default=Path("checkpoints/sonar.pt")
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=125)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = args.corpus.read_bytes()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = SonarModel(max_seq_len=args.seq_len)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    model.train()

    for step in range(1, args.steps + 1):
        x, y = make_batch(data, args.seq_len, args.batch_size, rng)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"step {step}/{args.steps} - loss {loss.item():.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": model.get_config(),
            "state_dict": model.state_dict(),
            "parameter_count": model.parameter_count(),
        },
        args.output,
    )
    print(f"parameters: {model.parameter_count()}")
    print(f"checkpoint: {args.output}")


if __name__ == "__main__":
    main()
