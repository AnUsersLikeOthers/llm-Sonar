import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

try:
    from .model import TinyGPT
except ImportError:
    from model import TinyGPT


BASE_DIR = Path(__file__).resolve().parent
_CACHE = None


def resolve_path(value):
    path = Path(value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def load_config():
    config_path = BASE_DIR / "config.json"
    if not config_path.is_file():
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_resources():
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    config = load_config()
    tokenizer_path = resolve_path(config.get("tokenizer_path", "tokenizer.json"))
    model_path = resolve_path(config.get("model_path", "radar_model.pt"))

    missing = [str(path) for path in (tokenizer_path, model_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Fichier(s) manquant(s) : " + ", ".join(missing))

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    checkpoint = torch.load(str(model_path), map_location="cpu")

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model_config = checkpoint["model_config"]
        state_dict = checkpoint["state_dict"]
    else:
        model_config = {
            "vocab_size": max(int(config.get("vocab_size", 4096)), tokenizer.get_vocab_size()),
            "context_length": int(config.get("context_length", 128)),
            "d_model": int(config.get("d_model", 128)),
            "n_heads": int(config.get("n_heads", 4)),
            "n_layers": int(config.get("n_layers", 4)),
            "ff_dim": int(config.get("ff_dim", 512)),
            "dropout": float(config.get("dropout", 0.1)),
        }
        state_dict = checkpoint

    model = TinyGPT(**model_config)
    model.load_state_dict(state_dict)
    model.eval()
    _CACHE = (model, tokenizer, int(model_config["context_length"]))
    return _CACHE


def generate(prompt: str, max_tokens: int = 200) -> str:
    if max_tokens < 0:
        raise ValueError("max_tokens doit être positif ou nul.")

    try:
        model, tokenizer, context_length = load_resources()
    except FileNotFoundError as exc:
        message = f"RADAR indisponible : {exc}"
        print(message)
        return message

    if max_tokens == 0:
        return ""

    context_ids = tokenizer.encode(prompt).ids
    if not context_ids:
        context_ids = [tokenizer.token_to_id("<bos>") or 0]
    generated_ids = []

    for _ in range(max_tokens):
        input_ids = torch.tensor(
            context_ids[-context_length:], dtype=torch.long
        ).unsqueeze(0)
        with torch.no_grad():
            logits, _ = model(input_ids)
        vocab_size = tokenizer.get_vocab_size()
        next_logits = logits[0, -1, :vocab_size] / 0.8
        probabilities = torch.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probabilities, num_samples=1).item()
        generated_ids.append(next_id)
        context_ids.append(next_id)

    return tokenizer.decode(generated_ids)
