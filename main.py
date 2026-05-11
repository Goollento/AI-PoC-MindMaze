"""End-to-end PoC: 4-class motor-imagery EEG classification with EEGNet.

Pipeline:
  1) Load data (BCI Competition IV 2a via MOABB, or synthetic fallback).
  2) Preprocess: 8-30 Hz band-pass, resample to 250 Hz, artifact clipping,
     per-trial z-scoring.
  3) Train EEGNet with leave-one-subject-out cross-validation.
  4) Report accuracy, Cohen's kappa, confusion matrix.
  5) Plot training curves, prediction examples, Grad-CAM saliency,
     and learned spatial-filter channel importance.

Run:
  python main.py --synthetic      # offline, ~2-3 min on CPU
  python main.py --real           # downloads BCI IV 2a on first run

Outputs are written to ./outputs/.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering for CI / scripts
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from src.data import CLASS_NAMES, get_dataset, preprocess
from src.eegnet import EEGNet
from src.interpret import gradcam_temporal, spatial_filter_importance
from src.train import subject_wise_cv, train_one_fold

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("mindm-poc")

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)


def plot_history(history: dict, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("Loss")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    ax[1].plot(history["train_acc"], label="train")
    ax[1].plot(history["val_acc"], label="val")
    ax[1].set_title("Accuracy")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylim(0, 1)
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax, cbar=False,
    )
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_gradcam_examples(model: EEGNet, X: np.ndarray, y: np.ndarray,
                          sfreq: float, channel_names: list,
                          path: Path) -> None:
    """Plot 4 trials (one per class), overlaying Grad-CAM saliency on
    the most discriminative-looking channel for that class."""
    device = next(model.parameters()).device
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    t = np.arange(X.shape[-1]) / sfreq

    for cls in range(4):
        # Find a correctly-classified trial of this class for a more
        # informative visualisation.
        idx_candidates = np.where(y == cls)[0]
        if len(idx_candidates) == 0:
            continue
        chosen = idx_candidates[0]
        for cand in idx_candidates[:20]:
            with torch.no_grad():
                xb = torch.from_numpy(X[cand:cand+1]).float().to(device)
                pred = int(model(xb).argmax(1).item())
            if pred == cls:
                chosen = cand
                break

        x_one = torch.from_numpy(X[chosen:chosen+1]).float().to(device)
        cam = gradcam_temporal(model, x_one, target_class=cls)

        # Channel index with the largest spatial-filter weight for any kernel
        ch_importance = spatial_filter_importance(model, channel_names)
        ch = int(np.argmax(ch_importance))

        ax = axes[cls]
        signal = X[chosen, ch]
        ax.plot(t, signal, color="#1f4d8a", lw=0.8, label=f"{channel_names[ch]}")
        # Overlay CAM as filled background
        ax2 = ax.twinx()
        ax2.fill_between(t, 0, cam, color="#e07b00", alpha=0.25)
        ax2.set_ylim(0, 1)
        ax2.set_yticks([])
        ax.set_title(f"class={CLASS_NAMES[cls]}  (trial #{chosen}, channel {channel_names[ch]})")
        ax.set_ylabel("uV (z-scored)")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Grad-CAM temporal saliency overlaid on EEG", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_channel_importance(importance: np.ndarray, channel_names: list,
                            path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.5))
    order = np.argsort(importance)[::-1]
    ax.bar(range(len(importance)), importance[order], color="#1f4d8a")
    ax.set_xticks(range(len(importance)))
    ax.set_xticklabels([channel_names[i] for i in order], rotation=45, ha="right")
    ax.set_ylabel("normalized L2 weight")
    ax.set_title("Channel importance (depthwise spatial filter weights)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true",
                        help="Use BCI IV 2a via MOABB (requires download).")
    parser.add_argument("--synthetic", action="store_true",
                        help="Force synthetic dataset (default if --real omitted).")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-subjects", type=int, default=None,
                        help="Limit number of CV folds (for quick smoke tests).")
    parser.add_argument("--single-fold", action="store_true",
                        help="Train one fold only (fast).")
    args = parser.parse_args()

    use_real = args.real and not args.synthetic
    logger.info("Loading dataset (real=%s)...", use_real)
    ds = get_dataset(use_real=use_real)
    logger.info("Raw shape: X=%s y=%s subjects=%s sfreq=%.1f",
                ds.X.shape, ds.y.shape, ds.unique_subjects.tolist(), ds.sfreq)

    logger.info("Preprocessing (8-30 Hz, resample to 250 Hz, clip, z-score)...")
    X, sfreq = preprocess(ds.X, sfreq_in=ds.sfreq, target_sfreq=250.0)
    ds.X = X
    ds.sfreq = sfreq
    logger.info("Preprocessed shape: %s @ %.1f Hz", ds.X.shape, ds.sfreq)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    if args.single_fold:
        subj = int(ds.unique_subjects[0])
        logger.info("Single-fold mode: test subject = %d", subj)
        fold = train_one_fold(
            ds, test_subject=subj, epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr, device=device,
        )
        folds = [fold]
    else:
        subjects = ds.unique_subjects.tolist()
        if args.max_subjects is not None:
            subjects = subjects[: args.max_subjects]
        # Run CV by iterating ourselves so we can honour --max-subjects.
        folds = []
        for subj in subjects:
            fold = train_one_fold(
                ds, test_subject=int(subj), epochs=args.epochs,
                batch_size=args.batch_size, lr=args.lr, device=device,
            )
            logger.info("subject %d  acc=%.3f  kappa=%.3f",
                        subj, fold.test_acc, fold.test_kappa)
            folds.append(fold)

    # Aggregate metrics
    accs = np.array([f.test_acc for f in folds])
    kappas = np.array([f.test_kappa for f in folds])
    cm_sum = sum(f.confusion for f in folds)
    print("\n=== Subject-wise CV summary ===")
    for f in folds:
        print(f"  subject {f.test_subject:>2}  acc={f.test_acc:.3f}  "
              f"kappa={f.test_kappa:.3f}")
    print(f"  ----  mean acc={accs.mean():.3f} +/- {accs.std():.3f}  "
          f"mean kappa={kappas.mean():.3f} +/- {kappas.std():.3f}")

    # Save artefacts
    plot_history(folds[0].history, OUT / "training_history_fold0.png")
    plot_confusion(cm_sum, OUT / "confusion_matrix_pooled.png",
                   title=f"Pooled CV confusion  (acc={accs.mean():.2f}, "
                         f"kappa={kappas.mean():.2f})")

    # Re-train one final model on all-but-one subject for visualisation
    last_subj = int(ds.unique_subjects[-1])
    logger.info("Training final model for interpretability (test subj=%d)...",
                last_subj)
    final_fold = train_one_fold(
        ds, test_subject=last_subj, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, device=device,
    )
    # Re-instantiate model and load weights aren't stored on the fold result;
    # instead we re-train -- a small price for a clean public API. For a real
    # production loop we would persist checkpoints.

    # Build a fresh model and replay training to get a model we can probe
    model = EEGNet(n_classes=4, n_channels=ds.n_channels,
                   n_samples=ds.n_samples).to(device)
    # quick fit on the same data for visualisation only (kept short)
    from src.train import _to_loader  # type: ignore
    X_train = ds.X[ds.subjects != last_subj]
    y_train = ds.y[ds.subjects != last_subj]
    loader = _to_loader(X_train, y_train, args.batch_size, True, device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = torch.nn.CrossEntropyLoss()
    model.train()
    for _ in range(min(20, args.epochs)):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad()
            crit(model(xb), yb).backward()
            optim.step()
    model.eval()

    test_idx = np.where(ds.subjects == last_subj)[0]
    plot_gradcam_examples(
        model, ds.X[test_idx], ds.y[test_idx],
        sfreq=ds.sfreq, channel_names=ds.channel_names,
        path=OUT / "gradcam_examples.png",
    )

    importance = spatial_filter_importance(model, ds.channel_names)
    plot_channel_importance(importance, ds.channel_names,
                             OUT / "channel_importance.png")

    print(f"\nArtefacts saved to: {OUT.resolve()}")
    print("  - training_history_fold0.png")
    print("  - confusion_matrix_pooled.png")
    print("  - gradcam_examples.png")
    print("  - channel_importance.png")


if __name__ == "__main__":
    main()
