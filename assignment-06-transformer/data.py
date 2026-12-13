"""Fetch the official WikiText-2 raw splits and train the assignment tokenizer."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DATASET = "Salesforce/wikitext"
CONFIG = "wikitext-2-raw-v1"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
PARQUET_URLS = {
    "train": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/refs%2Fconvert%2Fparquet/wikitext-2-raw-v1/train/0000.parquet",
    "validation": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/refs%2Fconvert%2Fparquet/wikitext-2-raw-v1/validation/0000.parquet",
}
VOCAB_SIZE = 8192
SPECIAL_TOKENS: list[str] = []


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    subprocess.run(
        ["curl", "--fail", "--location", "--retry", "3", "--max-time", "180", "--output", str(temporary), url],
        check=True,
    )
    temporary.replace(target)


def fetch_splits() -> dict[str, Path]:
    paths = {}
    for split in ("train", "validation"):
        path = RAW / f"{split}.parquet"
        if not path.exists():
            download(PARQUET_URLS[split], path)
        # Read the file now so a proxy page or incomplete transfer fails early.
        parquet = pq.ParquetFile(path)
        if "text" not in parquet.schema.names:
            raise ValueError(f"Unexpected {split} schema: {parquet.schema}")
        paths[split] = path
    return paths


def text_batches(path: Path, batch_size: int = 1024):
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=["text"], use_threads=False):
        for text in batch.column(0).to_pylist():
            # Preserve line boundaries and blank lines from the raw corpus.
            yield text if text.endswith("\n") else text + "\n"


def train_tokenizer(train_path: Path) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )
    tokenizer.train_from_iterator(text_batches(train_path), trainer=trainer, length=pq.ParquetFile(train_path).metadata.num_rows)
    if tokenizer.get_vocab_size() != VOCAB_SIZE:
        raise RuntimeError(f"Expected an {VOCAB_SIZE}-entry tokenizer, got {tokenizer.get_vocab_size()}")
    tokenizer_path = PROCESSED / "tokenizer.json"
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(tokenizer_path))
    return tokenizer


def encode_split(tokenizer: Tokenizer, split: str, path: Path) -> dict[str, int | str]:
    ids_path = PROCESSED / f"{split}.npy"
    # Encode in bounded batches; append line records into a fixed, flattened stream.
    encoded_chunks = []
    token_count = row_count = 0
    for batch in list_batch(text_batches(path)):
        for encoding in tokenizer.encode_batch(batch, add_special_tokens=False):
            arr = np.asarray(encoding.ids, dtype=np.uint32)
            encoded_chunks.append(arr)
            token_count += int(arr.size)
            row_count += 1
    tokens = np.concatenate(encoded_chunks) if encoded_chunks else np.empty(0, dtype=np.uint32)
    np.save(ids_path, tokens, allow_pickle=False)
    return {
        "split": split,
        "source_sha256": sha256(path),
        "encoded_sha256": sha256(ids_path),
        "rows": row_count,
        "tokens": token_count,
        "file": ids_path.name,
    }


def list_batch(items, batch_size: int = 1024):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def prepare(force: bool = False) -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    paths = fetch_splits()
    tokenizer_path = PROCESSED / "tokenizer.json"
    if force or not tokenizer_path.exists():
        tokenizer = train_tokenizer(paths["train"])
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        if tokenizer.get_vocab_size() != VOCAB_SIZE:
            raise ValueError("Existing tokenizer does not have vocabulary size 8192; use --force")
    metadata = {
        "dataset": DATASET,
        "config": CONFIG,
        "dataset_revision": REVISION,
        "tokenizer": {"algorithm": "byte-level BPE", "vocab_size": VOCAB_SIZE, "special_tokens": SPECIAL_TOKENS},
        "sequence_length": 256,
        "splits": {split: encode_split(tokenizer, split, paths[split]) for split in paths},
    }
    (PROCESSED / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Retrain tokenizer and re-encode splits")
    prepare(parser.parse_args().force)
