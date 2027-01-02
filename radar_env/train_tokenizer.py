import json
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, trainers


BASE_DIR = Path(__file__).resolve().parent


def resolve_path(value):
    path = Path(value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def main():
    with (BASE_DIR / "config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    corpus_path = resolve_path(config["corpus_path"])
    tokenizer_path = resolve_path(config["tokenizer_path"])
    vocab_size = int(config["vocab_size"])

    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus introuvable : {corpus_path}")

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"],
    )
    tokenizer.train([str(corpus_path)], trainer)

    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(tokenizer_path))
    print(f"Tokenizer sauvegardé : {tokenizer_path}")
    print(f"Taille du vocabulaire : {tokenizer.get_vocab_size()}")


if __name__ == "__main__":
    main()
