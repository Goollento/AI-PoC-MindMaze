"""Data loading and preprocessing for 4-class motor imagery.

Two data backends are provided:

1. `load_moabb_bcic_iv_2a` — loads BCI Competition IV 2a via MOABB/MNE.
   Requires internet access on first run; MOABB caches the data locally.
2. `make_synthetic_mi` — generates physiologically-plausible synthetic EEG
   for 4 motor imagery classes (left hand, right hand, feet/stop, tongue).
   Used as a fallback so the PoC always runs, even offline.

Preprocessing pipeline (applied to both backends):
  * band-pass filter 8-30 Hz (mu+beta — motor imagery rhythms)
  * resample to 250 Hz
  * artifact clipping at +/- 6 standard deviations per channel
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, filtfilt, resample_poly

logger = logging.getLogger(__name__)

# 4 motor imagery classes as used in BCI Competition IV 2a
CLASS_NAMES = ["left_hand", "right_hand", "feet", "tongue"]
N_CLASSES = len(CLASS_NAMES)


@dataclass
class EEGDataset:
    """Container for a multi-subject EEG dataset.

    X: (n_trials, n_channels, n_samples) float32
    y: (n_trials,) int64 in [0, N_CLASSES)
    subjects: (n_trials,) int — subject id per trial
    sfreq: sampling frequency in Hz
    channel_names: list of channel labels
    """

    X: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    sfreq: float
    channel_names: list

    def __post_init__(self):
        assert self.X.ndim == 3
        assert self.X.shape[0] == self.y.shape[0] == self.subjects.shape[0]
        assert self.X.shape[1] == len(self.channel_names)

    @property
    def n_channels(self) -> int:
        return self.X.shape[1]

    @property
    def n_samples(self) -> int:
        return self.X.shape[2]

    @property
    def unique_subjects(self) -> np.ndarray:
        return np.unique(self.subjects)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def bandpass_filter(x: np.ndarray, sfreq: float, low: float = 8.0,
                    high: float = 30.0, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter applied along the last axis."""
    nyq = 0.5 * sfreq
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, x, axis=-1).astype(np.float32)


def resample_signal(x: np.ndarray, sfreq_in: float,
                    sfreq_out: float = 250.0) -> np.ndarray:
    """Polyphase resampling along the last axis."""
    if abs(sfreq_in - sfreq_out) < 1e-6:
        return x.astype(np.float32)
    # Reduce ratio for numerical stability
    from math import gcd
    s_in = int(round(sfreq_in))
    s_out = int(round(sfreq_out))
    g = gcd(s_in, s_out)
    return resample_poly(x, s_out // g, s_in // g, axis=-1).astype(np.float32)


def clip_artifacts(x: np.ndarray, n_std: float = 6.0) -> np.ndarray:
    """Per-channel clipping at +/- n_std * sigma. Simple, effective baseline."""
    # x: (trials, channels, samples) — compute std per channel across all trials
    sigma = x.reshape(x.shape[0], x.shape[1], -1).std(axis=(0, 2), keepdims=True)
    sigma = np.where(sigma == 0, 1.0, sigma)
    limit = n_std * sigma
    return np.clip(x, -limit, limit).astype(np.float32)


def preprocess(X: np.ndarray, sfreq_in: float,
               target_sfreq: float = 250.0,
               band: tuple = (8.0, 30.0)) -> tuple[np.ndarray, float]:
    """Run the full preprocessing pipeline; returns (X_out, sfreq_out)."""
    X = bandpass_filter(X, sfreq_in, low=band[0], high=band[1])
    X = resample_signal(X, sfreq_in, target_sfreq)
    X = clip_artifacts(X, n_std=6.0)
    # Per-trial standardization (zero mean, unit variance per channel)
    mean = X.mean(axis=-1, keepdims=True)
    std = X.std(axis=-1, keepdims=True)
    std = np.where(std == 0, 1.0, std)
    X = (X - mean) / std
    return X.astype(np.float32), target_sfreq


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

def _band_limited_noise(n_samples: int, sfreq: float, low: float, high: float,
                        rng: np.random.Generator) -> np.ndarray:
    """Generate Gaussian noise band-limited to [low, high] Hz via FFT shaping."""
    noise = rng.standard_normal(n_samples)
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sfreq)
    mask = (freqs >= low) & (freqs <= high)
    spec = spec * mask
    return np.fft.irfft(spec, n=n_samples).astype(np.float32)


def make_synthetic_mi(n_subjects: int = 9,
                      n_trials_per_class: int = 72,
                      n_channels: int = 22,
                      trial_seconds: float = 4.0,
                      sfreq: float = 250.0,
                      seed: int = 42) -> EEGDataset:
    """Generate a realistic synthetic motor-imagery dataset.

    Each motor-imagery class is associated with event-related desynchronisation
    (ERD) — a *decrease* in mu (8-13 Hz) and beta (13-30 Hz) power — over
    specific sensorimotor channels:

      * left_hand  -> stronger ERD over right-hemisphere motor cortex (C4)
      * right_hand -> stronger ERD over left-hemisphere motor cortex (C3)
      * feet       -> ERD around central midline (Cz)
      * tongue     -> ERD over inferior frontal / pre-motor area (FC1/FC2)

    We model this with band-limited mu+beta oscillations whose amplitude is
    attenuated on the corresponding channels for ~1.5 s in the middle of the
    trial, on top of broadband background EEG (1/f-like) and white noise.
    Subject-specific gain and per-trial jitter are added to keep
    subject-wise generalisation non-trivial.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(trial_seconds * sfreq)

    # 22 channels approximating the BCIC IV 2a montage (front -> back)
    channel_names = [
        "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP3", "CP1", "CPz", "CP2", "CP4",
        "P1", "Pz", "P2", "POz",
    ][:n_channels]

    # Channel weights (where ERD is strongest) per class.
    # Higher weight => stronger amplitude *reduction* during the imagery window.
    erd_map = {
        "left_hand":  {"C4": 1.0, "C6": 0.6, "CP4": 0.6, "FC4": 0.4},
        "right_hand": {"C3": 1.0, "C5": 0.6, "CP3": 0.6, "FC3": 0.4},
        "feet":       {"Cz": 1.0, "C1": 0.5, "C2": 0.5, "CPz": 0.7, "FCz": 0.5},
        "tongue":     {"FC1": 0.8, "FC2": 0.8, "FCz": 0.6, "Fz": 0.5},
    }

    # Time window where ERD occurs (seconds from trial onset)
    erd_start_s, erd_end_s = 1.0, 3.0
    t = np.arange(n_samples) / sfreq
    erd_window = ((t >= erd_start_s) & (t <= erd_end_s)).astype(np.float32)
    # Smooth the on/off edges
    from scipy.signal import windows
    smooth = np.convolve(erd_window, windows.hann(int(0.2 * sfreq)),
                          mode="same")
    smooth /= max(smooth.max(), 1e-6)

    all_X, all_y, all_subj = [], [], []

    for subj in range(1, n_subjects + 1):
        subj_gain = rng.uniform(0.8, 1.2)
        subj_noise = rng.uniform(0.8, 1.3)
        # subject-specific channel biases (electrode impedance variability)
        ch_bias = rng.uniform(0.85, 1.15, size=n_channels).astype(np.float32)

        for cls_idx, cls in enumerate(CLASS_NAMES):
            erd_weights = np.zeros(n_channels, dtype=np.float32)
            for ch_name, w in erd_map[cls].items():
                if ch_name in channel_names:
                    erd_weights[channel_names.index(ch_name)] = w

            for _ in range(n_trials_per_class):
                trial = np.zeros((n_channels, n_samples), dtype=np.float32)

                # Per-channel background
                for c in range(n_channels):
                    # 1/f-like background outside the motor bands
                    bg = _band_limited_noise(n_samples, sfreq, 1.0, 7.0, rng)
                    # mu rhythm (8-13 Hz) — modulated by ERD
                    mu = _band_limited_noise(n_samples, sfreq, 8.0, 13.0, rng)
                    # beta rhythm (13-30 Hz) — weaker ERD
                    beta = _band_limited_noise(n_samples, sfreq, 13.0, 30.0, rng)

                    # ERD: attenuate mu/beta during the imagery window.
                    # Strong, deterministic-ish attenuation so the class
                    # signature survives subject-wise generalisation and
                    # per-trial z-scoring.
                    erd_strength = erd_weights[c] * rng.uniform(0.85, 0.98)
                    mu_env = 1.0 - erd_strength * smooth
                    beta_env = 1.0 - 0.7 * erd_strength * smooth
                    mu = mu * mu_env
                    beta = beta * beta_env

                    # white sensor noise (kept low so the ERD signature is
                    # learnable in a few epochs on a laptop)
                    wn = subj_noise * 0.15 * rng.standard_normal(n_samples)

                    trial[c] = ch_bias[c] * subj_gain * (
                        0.6 * bg + 2.0 * mu + 1.4 * beta
                    ) + wn

                all_X.append(trial)
                all_y.append(cls_idx)
                all_subj.append(subj)

    X = np.stack(all_X, axis=0).astype(np.float32)
    y = np.asarray(all_y, dtype=np.int64)
    subjects = np.asarray(all_subj, dtype=np.int64)

    # Shuffle within dataset to mix classes/subjects in order
    idx = rng.permutation(len(X))
    return EEGDataset(
        X=X[idx],
        y=y[idx],
        subjects=subjects[idx],
        sfreq=sfreq,
        channel_names=list(channel_names),
    )


# ---------------------------------------------------------------------------
# Real data loader (MOABB / BCI Competition IV 2a)
# ---------------------------------------------------------------------------

def load_moabb_bcic_iv_2a(subjects: Optional[list] = None,
                          tmin: float = 0.5, tmax: float = 4.5,
                          target_sfreq: float = 250.0) -> EEGDataset:
    """Load BCI Competition IV 2a (4-class motor imagery) via MOABB.

    Returns an EEGDataset already band-pass filtered (8-30 Hz) and resampled
    to `target_sfreq`. Requires `moabb` and `mne` to be installed and a working
    internet connection on first call (MOABB caches data afterwards).

    The dataset has 9 subjects, 22 EEG channels, 4 classes:
        1: left_hand, 2: right_hand, 3: feet, 4: tongue.
    """
    try:
        from moabb.datasets import BNCI2014_001
        from moabb.paradigms import MotorImagery
    except ImportError as e:
        raise ImportError(
            "MOABB is required for the real-data path. "
            "Install with `pip install moabb mne` or use make_synthetic_mi()."
        ) from e

    dataset = BNCI2014_001()
    if subjects is not None:
        dataset.subject_list = list(subjects)

    paradigm = MotorImagery(
        n_classes=4,
        fmin=8.0, fmax=30.0,
        tmin=tmin, tmax=tmax,
        resample=target_sfreq,
    )

    X, labels, meta = paradigm.get_data(dataset=dataset,
                                        subjects=dataset.subject_list)
    # labels are strings like "left_hand" — map to indices
    label_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
    # Some MOABB versions use "feet" / "tongue" / "left_hand" / "right_hand"
    y = np.asarray([label_to_idx[str(l)] for l in labels], dtype=np.int64)
    subj = np.asarray(meta["subject"].values, dtype=np.int64)

    # Channel names — query one raw to recover them
    try:
        ch_names = paradigm.datasets[0] if False else None  # not used directly
        info = dataset.get_data(subjects=[dataset.subject_list[0]])
        # navigate the nested dict to one Raw
        first_subj = next(iter(info.values()))
        first_sess = next(iter(first_subj.values()))
        first_run = next(iter(first_sess.values()))
        ch_names = first_run.ch_names[: X.shape[1]]
    except Exception:  # noqa: BLE001
        ch_names = [f"EEG{i:02d}" for i in range(X.shape[1])]

    return EEGDataset(
        X=X.astype(np.float32),
        y=y,
        subjects=subj,
        sfreq=target_sfreq,
        channel_names=list(ch_names),
    )


def get_dataset(use_real: bool = False, **kwargs) -> EEGDataset:
    """Top-level loader. Falls back to synthetic data if real load fails."""
    if use_real:
        try:
            ds = load_moabb_bcic_iv_2a(**kwargs)
            logger.info("Loaded BCI Competition IV 2a via MOABB.")
            return ds
        except Exception as e:  # noqa: BLE001
            logger.warning("MOABB load failed (%s) — falling back to synthetic.",
                           e)
    return make_synthetic_mi()
