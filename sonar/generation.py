from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import SonarModel


def encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def decode(tokens: list[int]) -> str:
    return bytes(tokens).decode("utf-8", errors="replace")


@torch.no_grad()
def generate(
    model: SonarModel,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 0,
) -> str:
    model.eval()
    prompt_tokens = encode(prompt) or [10]
    generated = list(prompt_tokens[-model.max_seq_len :])
    new_tokens = []
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(max_new_tokens):
        idx = torch.tensor(
            [generated[-model.max_seq_len :]], dtype=torch.long, device="cpu"
        )
        logits = model(idx)[:, -1, :]
        if temperature <= 0:
            next_token = int(torch.argmax(logits, dim=-1).item())
        else:
            logits = logits / temperature
            if top_k > 0:
                k = min(top_k, logits.size(-1))
                threshold = torch.topk(logits, k).values[:, -1].unsqueeze(-1)
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            probabilities = F.softmax(logits, dim=-1)
            next_token = int(
                torch.multinomial(probabilities, 1, generator=generator).item()
            )
        generated.append(next_token)
        new_tokens.append(next_token)
    return decode(prompt_tokens + new_tokens)
