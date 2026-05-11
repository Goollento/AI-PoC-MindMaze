# EEG Motor-Imagery Classification — PoC for MindMaze

A compact, reproducible proof-of-concept of a **brain-computer interface (BCI)**
pipeline that decodes four imagined movements — left hand, right hand, feet,
and tongue — from raw EEG using **EEGNet** (Lawhern et al., 2018) in PyTorch.

The project is shaped around the kind of work MindMaze does in
neurorehabilitation and VR/exoskeleton-assisted motor recovery: turning
imagined limb movements into device commands, with a strong emphasis on
**subject-wise generalisation**, **low-latency inference**, and
**model interpretability**.

---

## Goals

- Demonstrate an end-to-end EEG decoding pipeline (load → preprocess → train → evaluate → interpret).
- Use methodology that survives external scrutiny: **leave-one-subject-out
  cross-validation** to estimate cold-start accuracy on an unseen patient,
  and **Cohen's κ** alongside accuracy to discount chance agreement.
- Provide **interpretability** (Grad-CAM temporal saliency + learned spatial
  filter weights) so a clinician can sanity-check that the model relies on
  physiologically plausible features (mu/beta event-related desynchronisation
  over sensorimotor cortex).
- Stay **runnable offline** — the data layer falls back to a realistic
  synthetic dataset when MOABB / the public BCI-IV-2a download is unavailable.

---

## Repository layout

```
.
├── main.py                 # End-to-end script (CLI), writes figures to outputs/
├── notebook.ipynb          # Same pipeline as an exploratory notebook
├── requirements.txt
├── src/
│   ├── data.py             # MOABB loader + synthetic MI generator + preprocessing
│   ├── eegnet.py           # EEGNet implementation in PyTorch
│   ├── train.py            # Subject-wise CV training loop
│   └── interpret.py        # Grad-CAM + spatial-filter importance
└── README.md
```

---

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

If you only need the synthetic-data path, `moabb` is optional and can be
omitted.

---

## Dataset

**Primary target:** [BCI Competition IV — Dataset 2a](https://www.bbci.de/competition/iv/#dataset2a)
(also known as `BNCI2014-001` in MOABB). It contains 9 subjects, 22 EEG
channels, 4 motor-imagery classes (left hand, right hand, feet, tongue), 288
trials per subject per session.

The loader in [src/data.py](src/data.py) uses MOABB's `BNCI2014_001` /
`MotorImagery` paradigm and caches the data locally on first run:

```python
from src.data import get_dataset
ds = get_dataset(use_real=True)
```

If the download or the dependency is unavailable, the same call transparently
falls back to a **synthetic dataset** that reproduces the macro-structure of
real motor imagery:

- 9 simulated subjects, 22 channels, 4 classes, 4-second trials @ 250 Hz.
- Event-related desynchronisation (ERD) in the mu (8–13 Hz) and beta (13–30 Hz)
  bands during the imagery window (1–3 s post-cue).
- ERD is localised to the channels you would expect (`C4` for left hand, `C3`
  for right hand, `Cz` for feet, fronto-central for tongue), on top of 1/f-like
  background EEG and white sensor noise.
- Per-subject gain and per-channel impedance jitter so subject-wise CV is
  non-trivial.

To force one path or the other:

```bash
python main.py --real         # MOABB download (or fail and warn)
python main.py --synthetic    # offline, deterministic
```

---

## Preprocessing

Applied identically to real and synthetic data:

1. **Band-pass 8–30 Hz** (zero-phase Butterworth, order 4) — retains the mu
   and beta rhythms that carry motor-imagery information.
2. **Resample to 250 Hz** — standard BCI rate.
3. **Artifact clipping** at ±6 σ per channel — a simple, robust baseline for
   transient saturations and large blinks.
4. **Per-trial z-scoring** per channel — removes amplitude drift between
   trials.

---

## Model

**EEGNet** (`F1=8, D=2, F2=16`, temporal kernel 64 ≈ 250 ms at 250 Hz),
implemented from scratch in PyTorch in [src/eegnet.py](src/eegnet.py). The
architecture has three blocks:

1. *Temporal convolution* — learns frequency filters along time.
2. *Depthwise spatial convolution* — one learned spatial filter per temporal
   kernel; this is the layer whose weights we visualise for channel importance.
3. *Separable convolution* + average pooling for compact feature mixing.

The model is small (~3k–10k parameters depending on input length), trains in
minutes on a laptop CPU, and runs in well under 1 ms per trial at inference —
appropriate for closed-loop neurorehabilitation.

---

## Evaluation protocol

**Leave-one-subject-out (LOSO) cross-validation.** For each subject `S`, we
train on every other subject and test on `S`. Within the training subjects,
15% of trials are held out as a validation set, used only for early-stopping
checkpoint selection.

Trials are **never** shared across train/test by subject — mixing them
inflates accuracy and produces models that fail on new patients.

Per fold we report:

- **Accuracy** (4-class).
- **Cohen's κ** — corrects for chance agreement, the standard metric in
  BCI competitions.
- **Confusion matrix** — pooled across folds.

---

## Running

End-to-end script:

```bash
python main.py --synthetic --epochs 60
```

This writes the following to `outputs/`:

- `training_history_fold0.png` — train/val loss and accuracy per epoch.
- `confusion_matrix_pooled.png` — 4×4 confusion summed across folds.
- `gradcam_examples.png` — one trial per class, with temporal Grad-CAM
  saliency overlaid on the most discriminative channel.
- `channel_importance.png` — global channel importance from the depthwise
  spatial filter weights.

Or run the notebook for a step-by-step walkthrough:

```bash
jupyter notebook notebook.ipynb
```

---

## Interpretability

Two complementary views:

- **Temporal Grad-CAM** (per trial). For a given prediction, we compute the
  class-discriminative saliency across the last EEGNet feature map and
  upsample it to the input time axis. This shows *when* the model committed
  to a class.
- **Spatial-filter weight magnitudes** (global). EEGNet's depthwise spatial
  conv learns one weight per `(kernel × channel)`. The L2 norm across kernels
  gives a single channel-importance score. For motor imagery, we expect
  central electrodes (C3 / Cz / C4) to dominate — a quick sanity check that
  the model is acting on neural signal rather than artifacts.

---

## Relevance to MindMaze

The same decoding stack maps cleanly onto MindMaze's product space:

- **Exoskeleton control.** The 4-class output is a natural fit for discrete
  command vocabularies (open/close grip, left/right wrist rotation). Temporal
  smoothing (HMM or simple debouncing over EEGNet logits) yields stable
  actuator commands.
- **VR-assisted motor rehabilitation.** EEGNet's inference cost (<1 ms on
  CPU) keeps the closed-loop perception-action latency well within the
  100–200 ms window that matters for embodiment and motor learning.
- **Per-patient calibration.** LOSO accuracy is the cold-start floor. A
  short (5–10 min) calibration session and fine-tuning of the final block
  typically gives a large per-patient boost — straightforward to add to
  this scaffold.
- **Clinical trust.** Interpretability is not optional for medical devices:
  Grad-CAM + spatial-weight maps let a clinician verify that the model is
  using neural features (mu/beta ERD over motor cortex) rather than EMG
  contamination or eye-blink artifacts.

I also recognise the engineering constraints implicit in this domain:
**low and predictable latency**, **robustness across patients and sessions**,
and **explanations a clinician can act on** — these shaped the architectural
and methodological choices throughout.

---

## References

- Lawhern, V. J. et al. (2018). *EEGNet: a compact convolutional neural network
  for EEG-based brain-computer interfaces.* J. Neural Eng. 15(5).
  <https://arxiv.org/abs/1611.08024>
- Brunner, C. et al. (2008). *BCI Competition 2008 — Graz dataset A (2a).*
  <https://www.bbci.de/competition/iv/desc_2a.pdf>
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual explanations from deep
  networks via gradient-based localization.* ICCV.
- MOABB — Mother of all BCI Benchmarks. <https://github.com/NeuroTechX/moabb>
- MNE-Python. <https://mne.tools>

---

## License

MIT — see source comments. The BCI Competition IV 2a dataset is distributed
under its own license; please check the dataset homepage before redistributing.
