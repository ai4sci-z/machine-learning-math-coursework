"""Train and compare all eight assignment-6 model configurations."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from model import TinyLM

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SEED = 2601210142
CONTEXT = 256
BATCH_SIZE = 4
WEIGHT_DECAY = 0.1
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@dataclass(frozen=True)
class Run:
    name: str
    optimizer: str = "adamw"
    schedule: str = "cosine"
    learning_rate: float = 1e-3
    rope: bool = True


RUNS = [
    Run("adamw_lr_0.0003", learning_rate=3e-4),
    Run("adamw_lr_0.001", learning_rate=1e-3),
    Run("adamw_lr_0.003", learning_rate=3e-3),
    Run("sgd_lr_0.001", optimizer="sgd", learning_rate=1e-3),
    Run("sgd_lr_0.003", optimizer="sgd", learning_rate=3e-3),
    Run("sgd_lr_0.01", optimizer="sgd", learning_rate=1e-2),
    Run("adamw_wsd", schedule="wsd", learning_rate=1e-3),
    Run("adamw_no_rope", learning_rate=1e-3, rope=False),
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def load_windows(split: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    tokens = np.load(DATA / f"{split}.npy", allow_pickle=False, mmap_mode="r")
    sequences = (tokens.size - 1) // CONTEXT
    if sequences < 4:
        raise ValueError(f"{split} has too few tokens for 4 x {CONTEXT} sequences")
    stop = sequences * CONTEXT
    # Overlapping target slice preserves next-token alignment across each window.
    x = torch.from_numpy(np.array(tokens[:stop], dtype=np.int64).reshape(sequences, CONTEXT).copy()).to(device)
    y = torch.from_numpy(np.array(tokens[1 : stop + 1], dtype=np.int64).reshape(sequences, CONTEXT).copy()).to(device)
    return x, y, sequences * CONTEXT


def lr_at(run: Run, update: int, updates: int) -> float:
    warmup = max(1, math.ceil(0.05 * updates))
    if update < warmup:
        return run.learning_rate * (update + 1) / warmup
    if run.schedule == "wsd":
        stable_end = min(updates - 1, max(warmup, math.floor(0.80 * updates)))
        if update <= stable_end:
            return run.learning_rate
        span = max(1, updates - 1 - stable_end)
        progress = (update - stable_end) / span
    elif run.schedule == "cosine":
        span = max(1, updates - 1 - warmup)
        progress = (update - warmup) / span
    else:
        raise ValueError(f"Unknown learning-rate schedule {run.schedule}")
    progress = min(1.0, max(0.0, progress))
    return run.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: TinyLM, x: torch.Tensor, y: torch.Tensor) -> float:
    was_training = model.training
    model.eval()
    total_loss = torch.zeros((), dtype=torch.float32, device=x.device)
    total_tokens = 0
    for start in range(0, x.size(0), BATCH_SIZE):
        xb, yb = x[start : start + BATCH_SIZE], y[start : start + BATCH_SIZE]
        if xb.size(0) == 0:
            continue
        logits = model(xb)
        # Sum first, then divide by the exact number of next-token targets.
        total_loss += F.cross_entropy(logits.flatten(0, 1).float(), yb.flatten(), reduction="sum")
        total_tokens += yb.numel()
    model.train(was_training)
    return (total_loss / total_tokens).item()


def checkpoint_path(name: str) -> Path:
    return RESULTS / "checkpoints" / f"{name}.pt"


def train_one(run: Run, train_x: torch.Tensor, train_y: torch.Tensor,
              val_x: torch.Tensor, val_y: torch.Tensor, *, resume: bool = True,
              force: bool = False) -> dict:
    result_path = RESULTS / f"{run.name}.json"
    if result_path.exists() and not force:
        cached = json.loads(result_path.read_text())
        if cached.get("config") == asdict(run) and cached.get("seed") == SEED:
            print(f"[skip] {run.name}: complete result already exists", flush=True)
            return cached

    seed_everything(SEED)
    model = TinyLM(use_rope=run.rope).to(DEVICE)
    if run.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=run.learning_rate, betas=(0.9, 0.95), eps=1e-8,
            weight_decay=WEIGHT_DECAY,
        )
    elif run.optimizer == "sgd":
        # Decoupled weight decay is applied below to match the assignment's
        # explicit all-parameter decay rule for both optimizer families.
        optimizer = torch.optim.SGD(model.parameters(), lr=run.learning_rate, momentum=0.9, weight_decay=0.0)
    else:
        raise ValueError(run.optimizer)

    # Drop only the trailing incomplete group so every optimizer step has the
    # required global batch of exactly four sequences.
    usable_sequences = (train_x.size(0) // BATCH_SIZE) * BATCH_SIZE
    updates = usable_sequences // BATCH_SIZE
    order = np.random.default_rng(SEED).permutation(train_x.size(0))
    history: list[dict[str, float | int]] = []
    start_update = 0
    path = checkpoint_path(run.name)
    if resume and path.exists():
        state = torch.load(path, map_location=DEVICE, weights_only=False)
        if state.get("config") == asdict(run) and state.get("seed") == SEED:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            order = state["order"]
            history = state["history"]
            start_update = state["next_update"]
            print(f"[resume] {run.name}: update {start_update}/{updates}", flush=True)

    model.train()
    loss_sum = torch.zeros((), device=DEVICE, dtype=torch.float32)
    token_sum = 0
    checkpoint_every = max(1, updates // 10)
    began = time.perf_counter()
    for update in range(start_update, updates):
        lo, hi = update * BATCH_SIZE, (update + 1) * BATCH_SIZE
        indices = torch.as_tensor(order[lo:hi], dtype=torch.long, device=DEVICE)
        xb, yb = train_x.index_select(0, indices), train_y.index_select(0, indices)
        lr = lr_at(run, update, updates)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(logits.flatten(0, 1).float(), yb.flatten())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss in {run.name} at update {update}")
        loss.backward()
        # The assignment requests no specific clipping; none is applied.
        if run.optimizer == "sgd":
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.mul_(1.0 - lr * WEIGHT_DECAY)
        optimizer.step()
        loss_sum += loss.detach() * yb.numel()
        token_sum += yb.numel()

        should_log = (update + 1) % checkpoint_every == 0 or update + 1 == updates
        if should_log:
            validation_loss = evaluate(model, val_x, val_y)
            train_loss = (loss_sum / max(1, token_sum)).item()
            history.append({
                "update": update + 1,
                "train_tokens": min((update + 1) * BATCH_SIZE, len(order)) * CONTEXT,
                "train_ce": train_loss,
                "validation_ce": validation_loss,
                "learning_rate": lr,
            })
            loss_sum.zero_()
            token_sum = 0
            model.train()
            checkpoint = {
                "config": asdict(run), "seed": SEED, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "order": order,
                "next_update": update + 1, "history": history,
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".pt.part")
            torch.save(checkpoint, temporary)
            temporary.replace(path)
            print(
                f"[{run.name}] {update + 1:>5}/{updates} "
                f"train CE={train_loss:.4f} valid CE={validation_loss:.4f} "
                f"lr={lr:.2e} tokens={history[-1]['train_tokens']:,}",
                flush=True,
            )

    final_train = history[-1]["train_ce"]
    final_val = history[-1]["validation_ce"]
    elapsed = time.perf_counter() - began
    result = {
        "name": run.name, "config": asdict(run), "seed": SEED,
        "device": str(DEVICE), "precision": "float32", "updates": updates,
        "torch_version": torch.__version__, "parameter_counts": model.parameter_counts(),
        "train_sequences": usable_sequences, "train_tokens": usable_sequences * CONTEXT,
        "validation_sequences": val_x.size(0), "validation_tokens": val_y.numel(),
        "weight_decay": WEIGHT_DECAY, "gradient_clipping": "none",
        "weight_initialization": "Normal(0, 0.02) for embeddings and linear weights; RMSNorm scale=1",
        "history": history, "final_train_ce": final_train,
        "final_validation_ce": final_val, "elapsed_seconds": elapsed,
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    # Keep a compact inference checkpoint for the attention visualization.
    inference_path = RESULTS / f"{run.name}_model.pt"
    temporary_model = inference_path.with_suffix(".pt.part")
    torch.save({"model": model.state_dict(), "config": asdict(run), "seed": SEED}, temporary_model)
    temporary_model.replace(inference_path)
    return result


def plot_comparisons(results: dict[str, dict]) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": ["PingFang SC", "Arial", "DejaVu Sans"], "font.size": 12})

    def plotted_history(result: dict) -> list[dict]:
        """Use complete, comparable logging intervals for the loss curves."""
        history = result["history"]
        if len(history) >= 3:
            final_interval = history[-1]["update"] - history[-2]["update"]
            regular_interval = history[-2]["update"] - history[-3]["update"]
            if final_interval < regular_interval / 2:
                return history[:-1]
        return history

    base, wsd = results["adamw_lr_0.001"], results["adamw_wsd"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5), constrained_layout=True)
    for key, label, color in (("adamw_lr_0.001", "预热 + 余弦衰减", "#2864a5"), ("adamw_wsd", "预热 + WSD", "#e07a2d")):
        for ax, metric, title in zip(axes, ("train_ce", "validation_ce"), ("训练交叉熵", "验证交叉熵")):
            points = plotted_history(results[key])
            ax.plot([p["train_tokens"] for p in points], [p[metric] for p in points], marker="o", ms=2.5, lw=1.8, label=label, color=color)
            ax.set(title=title, xlabel="累计训练 token 数", ylabel="交叉熵（nats/token）")
            ax.grid(alpha=0.25)
            ax.legend(frameon=False, fontsize=10)
    fig.savefig(FIGURES / "schedule_comparison.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    colors = {"adamw": "#2864a5", "sgd": "#e07a2d"}
    for name, result in results.items():
        if not name.startswith(("adamw_lr_", "sgd_lr_")):
            continue
        optimizer_name = result["config"]["optimizer"]
        label = f"{optimizer_name.upper()}, peak LR={result['config']['learning_rate']:g}"
        for ax, metric, title in zip(axes, ("train_ce", "validation_ce"), ("训练交叉熵", "验证交叉熵")):
            points = plotted_history(result)
            ax.plot([p["train_tokens"] for p in points], [p[metric] for p in points], lw=1.5, label=label, color=colors[optimizer_name], alpha=0.55 if optimizer_name == "adamw" else 0.8)
            ax.set(title=title, xlabel="累计训练 token 数", ylabel="交叉熵（nats/token）")
            ax.grid(alpha=0.25)
    axes[1].legend(fontsize=9, frameon=False, ncol=2)
    fig.savefig(FIGURES / "optimizer_comparison.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5), constrained_layout=True)
    for name, label, color in (("adamw_lr_0.001", "使用 RoPE", "#2864a5"), ("adamw_no_rope", "移除 RoPE", "#e07a2d")):
        for ax, metric, title in zip(axes, ("train_ce", "validation_ce"), ("训练交叉熵", "验证交叉熵")):
            points = plotted_history(results[name])
            ax.plot([p["train_tokens"] for p in points], [p[metric] for p in points], marker="o", ms=2.5, lw=1.8, label=label, color=color)
            ax.set(title=title, xlabel="累计训练 token 数", ylabel="交叉熵（nats/token）")
            ax.grid(alpha=0.25)
            ax.legend(frameon=False)
    fig.savefig(FIGURES / "rope_comparison.png", dpi=200)
    plt.close(fig)


def plot_attention(model: TinyLM, tokenizer_path: Path, sample_tokens: list[int]) -> None:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    # Use whole, printable tokens so every matrix row and column can be read
    # directly from its label without splitting words or showing broken bytes.
    ids = None
    labels = None
    punctuation = {".", ",", ":", ";", "!", "?", "(", ")", "-", "--"}
    for start in range(max(0, len(sample_tokens) - 10 + 1)):
        candidate = sample_tokens[start : start + 10]
        candidate_labels = []
        for token_id in candidate:
            decoded = tokenizer.decode([token_id], skip_special_tokens=False)
            if "\ufffd" in decoded or "\n" in decoded or "\t" in decoded or not decoded.strip():
                break
            candidate_labels.append(decoded.strip())
        if len(candidate_labels) == 10:
            raw = [tokenizer.decode([token_id], skip_special_tokens=False) for token_id in candidate]
            starts_cleanly = raw[0][:1].isspace() or candidate_labels[0] in punctuation
            has_no_subword_continuations = all(
                item[:1].isspace() or label in punctuation
                for item, label in zip(raw[1:], candidate_labels[1:])
            )
            if not (starts_cleanly and has_no_subword_continuations):
                continue
            ids, labels = candidate, candidate_labels
            break
    if ids is None or labels is None:
        raise ValueError("Could not find 10 consecutive whole tokens with readable labels")
    sample = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    model.eval()
    with torch.no_grad():
        _, weights = model(sample, attention=(1, 0))
    matrix = weights[0].float().cpu().numpy()
    fig, ax = plt.subplots(figsize=(5.7, 5.0), constrained_layout=True)
    image = ax.imshow(matrix, cmap="magma", origin="upper", vmin=0, vmax=max(0.05, float(np.percentile(matrix, 99.5))), interpolation="nearest", aspect="auto")
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks, labels, rotation=45, ha="right", fontsize=11)
    ax.set_yticks(ticks, labels, fontsize=11)
    ax.set(xlabel="键 / 输入 token", ylabel="查询 token")
    fig.colorbar(image, ax=ax, label="注意力权重")
    fig.savefig(FIGURES / "attention_map.png", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="Run only named configurations")
    parser.add_argument("--no-resume", action="store_true", help="Ignore incomplete run checkpoints")
    parser.add_argument("--force", action="store_true", help="Rerun selected configurations from initialization")
    parser.add_argument("--plot-only", action="store_true", help="Rebuild figures from completed run JSON")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        results = {run.name: json.loads((RESULTS / f"{run.name}.json").read_text()) for run in RUNS}
    else:
        if not torch.backends.mps.is_available():
            print("MPS unavailable; using CPU", flush=True)
        print(f"Device: {DEVICE}; PyTorch {torch.__version__}; MPS={torch.backends.mps.is_available()}", flush=True)
        train_x, train_y, train_tokens = load_windows("train", DEVICE)
        val_x, val_y, val_tokens = load_windows("validation", DEVICE)
        print(f"Training: {train_x.size(0):,} sequences / {train_tokens:,} targets; validation: {val_x.size(0):,} sequences / {val_tokens:,} targets", flush=True)
        selected = [run for run in RUNS if args.only is None or run.name in args.only]
        unknown = set(args.only or ()) - {run.name for run in RUNS}
        if unknown:
            raise ValueError(f"Unknown run(s): {sorted(unknown)}")
        results = {}
        for run in selected:
            results[run.name] = train_one(
                run, train_x, train_y, val_x, val_y,
                resume=not args.no_resume and not args.force,
                force=args.force,
            )
        # Plot only after all configurations exist; during partial runs curves
        # can be rebuilt explicitly with --plot-only once every run is complete.
        complete = {run.name: json.loads((RESULTS / f"{run.name}.json").read_text()) for run in RUNS if (RESULTS / f"{run.name}.json").exists()}
        if len(complete) == len(RUNS):
            results = complete
    if len(results) == len(RUNS):
        plot_comparisons(results)
        base_model = TinyLM(use_rope=True).to(DEVICE)
        state = torch.load(RESULTS / "adamw_lr_0.001_model.pt", map_location=DEVICE, weights_only=False)
        base_model.load_state_dict(state["model"])
        tokens = np.load(DATA / "train.npy", allow_pickle=False, mmap_mode="r")
        sample_ids = tokens[:5000].astype(np.int64).tolist()
        plot_attention(base_model, DATA / "tokenizer.json", sample_ids)
        summary = {
            "seed": SEED, "device": str(DEVICE), "torch_version": torch.__version__,
            "mps_available": torch.backends.mps.is_available(), "runs": results,
        }
        summary_path = RESULTS / "summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        print(f"Saved summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
