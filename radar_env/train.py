import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

try:
    from .model import TinyGPT
except ImportError:
    from model import TinyGPT


BASE_DIR = Path(__file__).resolve().parent


def resolve_path(value):
    path = Path(value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def get_batch(data, batch_size, context_length):
    if len(data) < 2:
        raise ValueError("Il faut au moins deux tokens pour créer un batch.")
    max_context = min(context_length, len(data) - 1)
    max_start = len(data) - max_context - 1
    indices = torch.randint(0, max_start + 1, (batch_size,)).tolist()
    x = torch.stack([data[index : index + max_context] for index in indices])
    y = torch.stack([data[index + 1 : index + max_context + 1] for index in indices])
    return x, y


@torch.no_grad()
def evaluate(model, data, batch_size, context_length):
    model.eval()
    total_loss = 0.0
    batches = 20
    for _ in range(batches):
        x, y = get_batch(data, batch_size, context_length)
        _, loss = model(x, y)
        total_loss += loss.item()
    return total_loss / batches


def main():
    with (BASE_DIR / "config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    tokenizer_path = resolve_path(config["tokenizer_path"])
    corpus_path = resolve_path(config["corpus_path"])
    model_path = resolve_path(config["model_path"])

    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Tokenizer introuvable : {tokenizer_path}")
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus introuvable : {corpus_path}")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    text = corpus_path.read_text(encoding="utf-8")
    token_ids = tokenizer.encode(text).ids
    if len(token_ids) < 4:
        raise ValueError("Le corpus est trop court pour faire une séparation train/validation.")

    data = torch.tensor(token_ids, dtype=torch.long)
    split = int(len(data) * 0.9)
    split = max(2, min(split, len(data) - 2))
    train_data = data[:split]
    val_data = data[split:]

    context_length = int(config["context_length"])
    batch_size = int(config["batch_size"])
    vocab_size = max(int(config["vocab_size"]), tokenizer.get_vocab_size())
    model_config = {
        "vocab_size": vocab_size,
        "context_length": context_length,
        "d_model": int(config["d_model"]),
        "n_heads": int(config["n_heads"]),
        "n_layers": int(config["n_layers"]),
        "ff_dim": int(config["ff_dim"]),
        "dropout": float(config["dropout"]),
    }

    torch.manual_seed(42)
    model = TinyGPT(**model_config)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Nombre de paramètres : {parameter_count:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]))
    epochs = int(config["epochs"])
    steps_per_epoch = max(1, min(100, len(train_data) // batch_size))

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for _ in range(steps_per_epoch):
            x, y = get_batch(train_data, batch_size, context_length)
            _, loss = model(x, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        train_loss = total_loss / steps_per_epoch
        val_loss = evaluate(model, val_data, batch_size, context_length)
        print(
            f"Époque {epoch + 1}/{epochs} - "
            f"train loss: {train_loss:.4f} - val loss: {val_loss:.4f}"
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_config": model_config,
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, model_path)
    print(f"Modèle sauvegardé : {model_path}")


if __name__ == "__main__":
    main()
