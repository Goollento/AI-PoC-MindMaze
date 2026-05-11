"""Training loop with subject-wise cross-validation.

Why subject-wise CV?
  Trials from the same subject share strong individual EEG signatures
  (electrode placement, anatomy, noise). Mixing them across train/test leaks
  identity into the model and inflates accuracy. The honest BCI benchmark
  splits *by subject*: train on N-1 subjects, test on the held-out one.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from .data import EEGDataset
from .eegnet import EEGNet

logger = logging.getLogger(__name__)


@dataclass
class FoldResult:
    test_subject: int
    test_acc: float
    test_kappa: float
    confusion: np.ndarray
    history: dict = field(default_factory=dict)


def _to_loader(X: np.ndarray, y: np.ndarray, batch_size: int,
               shuffle: bool, device: torch.device) -> DataLoader:
    tx = torch.from_numpy(X.astype(np.float32))
    ty = torch.from_numpy(y.astype(np.int64))
    ds = TensorDataset(tx, ty)
    # pin_memory speeds host->GPU copies; harmless on CPU
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                       num_workers=0, pin_memory=(device.type == "cuda"))


def train_one_fold(ds: EEGDataset,
                   test_subject: int,
                   val_subject: Optional[int] = None,
                   epochs: int = 80,
                   batch_size: int = 64,
                   lr: float = 1e-3,
                   weight_decay: float = 1e-4,
                   device: Optional[torch.device] = None,
                   seed: int = 0) -> FoldResult:
    """Train EEGNet on (subjects \\ {test, val}), evaluate on `test_subject`."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    np.random.seed(seed)

    test_mask = ds.subjects == test_subject
    if val_subject is None:
        # Use 15% of training trials as validation (random, but seeded).
        rng = np.random.default_rng(seed)
        train_mask = ~test_mask
        train_idx = np.where(train_mask)[0]
        rng.shuffle(train_idx)
        n_val = max(1, int(0.15 * len(train_idx)))
        val_idx = train_idx[:n_val]
        train_idx = train_idx[n_val:]
        X_train, y_train = ds.X[train_idx], ds.y[train_idx]
        X_val, y_val = ds.X[val_idx], ds.y[val_idx]
    else:
        val_mask = ds.subjects == val_subject
        train_mask = ~(test_mask | val_mask)
        X_train, y_train = ds.X[train_mask], ds.y[train_mask]
        X_val, y_val = ds.X[val_mask], ds.y[val_mask]

    X_test, y_test = ds.X[test_mask], ds.y[test_mask]

    train_loader = _to_loader(X_train, y_train, batch_size, True, device)
    val_loader = _to_loader(X_val, y_val, batch_size, False, device)
    test_loader = _to_loader(X_test, y_test, batch_size, False, device)

    model = EEGNet(
        n_classes=4,
        n_channels=ds.n_channels,
        n_samples=ds.n_samples,
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=lr,
                               weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)
    criterion = torch.nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": []}
    best_val_acc = -1.0
    best_state = None

    for epoch in range(epochs):
        # ---- train ----
        model.train()
        n, correct, loss_sum = 0, 0, 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optim.step()
            loss_sum += loss.item() * xb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
            n += xb.size(0)
        sched.step()
        history["train_loss"].append(loss_sum / n)
        history["train_acc"].append(correct / n)

        # ---- val ----
        model.eval()
        n, correct, loss_sum = 0, 0, 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                loss_sum += loss.item() * xb.size(0)
                correct += (logits.argmax(1) == yb).sum().item()
                n += xb.size(0)
        val_loss = loss_sum / max(n, 1)
        val_acc = correct / max(n, 1)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

    # ---- test on best checkpoint ----
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            preds.append(model(xb).argmax(1).cpu().numpy())
            trues.append(yb.numpy())
    preds = np.concatenate(preds) if preds else np.array([], dtype=np.int64)
    trues = np.concatenate(trues) if trues else np.array([], dtype=np.int64)
    acc = float((preds == trues).mean()) if len(trues) else float("nan")
    kappa = float(cohen_kappa_score(trues, preds)) if len(trues) else float("nan")
    cm = confusion_matrix(trues, preds, labels=list(range(4)))

    return FoldResult(
        test_subject=test_subject,
        test_acc=acc,
        test_kappa=kappa,
        confusion=cm,
        history=history,
    )


def subject_wise_cv(ds: EEGDataset, **kwargs) -> list[FoldResult]:
    """Leave-One-Subject-Out cross-validation."""
    results = []
    for subj in ds.unique_subjects:
        t0 = time.time()
        fold = train_one_fold(ds, test_subject=int(subj), **kwargs)
        dt = time.time() - t0
        logger.info("subject %d  acc=%.3f  kappa=%.3f  (%.1fs)",
                     subj, fold.test_acc, fold.test_kappa, dt)
        results.append(fold)
    return results
