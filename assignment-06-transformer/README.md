# Assignment 6 · Tiny language model

The project trains a two-layer decoder-only Transformer on WikiText-2 and compares optimizer settings, learning-rate schedules, and rotary position embeddings.

## Environment

- Python 3.12
- PyTorch, tokenizers, NumPy, PyArrow, and Matplotlib as pinned in requirements.txt
- Apple MPS is used when available; otherwise training runs on CPU

## Run

    python -m pip install -r requirements.txt
    python data.py
    python train.py

data.py downloads the WikiText-2 raw training and validation splits, fits a byte-level BPE tokenizer on the training split, and writes processed token arrays locally. train.py saves experiment records, figures, and model checkpoints. Downloaded data and model weights are excluded from Git. The existing JSON records, figures, and report are included.
