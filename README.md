<h1 align="center">eeg-arena-rs: A Fast, Leak-Proof Rust EEG Benchmarking Engine</h1>

<p align="center"><em>Audited, hardware-agnostic EEG preprocessing, split verification, and linear probing in pure Rust — with a thin Python/PyTorch bridge</em></p>

<p align="center">
  <a href="#-integrity-guarantees"><img alt="AUDIT_GUARANTEES" src="https://img.shields.io/badge/INTEGRITY__GATES-10%20P0%20Guards-2D6A4F?style=flat-square"></a>
  <a href="#-workspace-architecture"><img alt="CRATES" src="https://img.shields.io/badge/Workspace-7%20Rust%20Crates-CE422B?style=flat-square&logo=rust&logoColor=white"></a>
  <a href="#-supported-datasets--native-ingestion"><img alt="DATASETS" src="https://img.shields.io/badge/Datasets-25%20%2868%20Tasks%29-1D3557?style=flat-square"></a>
  <a href="#-verified-parity--benchmarks"><img alt="PARITY" src="https://img.shields.io/badge/sklearn%2FSciPy%20Parity-%3C1e--15-0A7EA4?style=flat-square"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-6C757D?style=flat-square"></a>
</p>

<p align="center">
  <a href="#-quick-start"><img alt="Zero HPC Dependencies" src="https://img.shields.io/badge/Deployment-Laptop%20%7C%20Workstation%20%7C%20Server-5B8C5A?style=flat-square"></a>
  <a href="#-model-interface--python-bridge"><img alt="Python Bridge" src="https://img.shields.io/badge/Bridge-C--ABI%20%2B%20NumPy%20%2B%20PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"></a>
  <a href="#-integrity-guarantees"><img alt="Upstream Reference" src="https://img.shields.io/badge/Audited%20Against-OrangeP0P%2Feeg--arena%20v0.2.1-495057?style=flat-square"></a>
</p>

---

## 🧠 Overview

`eeg-arena-rs` is a clean-room, high-throughput Rust rewrite of the core EEG benchmarking engine originally pioneered by [`OrangeP0P/eeg-arena`](https://github.com/OrangeP0P/eeg-arena) (`v0.2.1`, commit `6bbbe192`).

Instead of rewriting dozens of PyTorch foundation models in Rust, `eeg-arena-rs` puts the **entire raw-ingestion, format-decoding, DSP, split-integrity, duplicate-detection, and evaluation stack** into seven lean, zero-warning Rust crates, while keeping a thin, zero-copy C-ABI / Python bridge (`python/eeg_arena_rs/`) to feed any PyTorch EEG foundation model or custom feature extractor on any machine (laptop, local workstation, or server — **100% scheduler- and cluster-agnostic**).

## ✨ Highlights

- **Pure-Rust raw format readers (zero C-lib / MNE bloat):** Native readers for **EDF / EDF+ / 24-bit BioSemi BDF**, **GDF v1.25/1.99/2.xx** (with Mode 1 & Mode 3 event tables), **MATLAB Level-5 `.mat`** (uncompressed & zlib-compressed structs/cells/matrices), **BrainVision (`.vhdr`/`.vmrk`/`.eeg`)**, **CSV/TSV**, and **NumPy `.npy`**.
- **Native ingestion recipes for all 25 EEG-Arena datasets (`68` tasks):** Clean declarative registry and end-to-end pure-Rust ingestion (`eeg-arena catalog`, `eeg-arena ingest`) covering all 22 Protocol-I datasets + 3 extended clinical/sleep/emotion benchmarks — fixing every documented P0/P1 upstream corruption bug structurally.
- **Leak-proof by construction:** Cryptographic BLAKE3 subject-disjoint `StratifiedGroupKFold` (`CS`), `LOSO`, and guard-gap temporal blocked `WS` splits — with hard runtime errors on single-class folds, subject collisions, or duplicate waveforms.
- **Physically verified EEG storage (`.eegbin`):** Explicit `V | mV | uV | 0.1uV | nV` unit contracts, mandatory pre-filter BioSemi CAR, automated RMS & inter-subject spread gates, always-flat channel quarantine, verified RAS 10-05/10-20 3D coordinates, and atomic manifest writes (zero CSV concurrency races).
- **Pure-Rust deterministic DSP (`arena-dsp`):** Per-trial / per-segment zero-phase 4th-order Butterworth SOS `filtfilt`, dataset-owned Nyquist-safe `50 Hz` vs `60 Hz` line-noise notch, anti-aliased Kaiser-sinc resampling, and per-window QC telemetry.
- **Fast multi-threaded linear probing (`arena-probe`):** Rayon-parallel warm-start L-BFGS (`LogisticRegression`) and closed-form Ridge with `10⁻¹⁶` metric parity against `scikit-learn`/`SciPy` and **2.1×–3.7×** wall-clock speedup on large `[20,000 × 4,096 × 5]` multi-class EEG feature matrices.
- **Zero-bloat public stream verification:** `scripts/stream_verify_public.py` streams 1–2 real raw files per public PhysioNet dataset into a temp folder, runs `eeg-arena ingest` + `eeg-arena audit`, and deletes the temp files immediately.

---

## 🛡️ Integrity Guarantees

Every critical failure mode found during a systematic code-and-data audit of upstream `eeg-arena v0.2.1` (`6bbbe192`) is prevented structurally by `eeg-arena-rs`:

| Upstream Failure Mode (`v0.2.1`) | `eeg-arena-rs` Compile-/Runtime Guarantee | Crate |
| :--- | :--- | :--- |
| **`10⁸×` unit scaling spread** (`labram.py` blind `×1e4`; heuristic breaks on `mV`/ADC) & `8,514×` inter-subject BioSemi RMS spread | Strongly typed `V \| mV \| uV` ingest contract, canonical `µV` storage, `[0.5, 500] µV` median RMS gate, and `100×` inter-subject RMS spread hard guard | `arena-core` |
| **Off-by-one `tmax` (`200*s + 1`)** appending 199 trailing fake zeros (up to `49.8%` dead padding) | Strict half-open framing `T = round(sfreq * window_sec)` + automated MNE `+1` detector/stripper | `arena-core` |
| **Silent channel drops** (`bcic_iv_2a` `22 → 5`), `Pz/POz/P2` swap, & **inverted `combined_montage.json`** (`>20 cm` error) | Verified RAS 10-05/10-20/10-10 3D coordinates (`C3.x < 0 < C4.x`, `Oz.y < Fpz.y`), strict alias normalization, `channel_system="all"` support, loud unmapped-channel policy | `arena-core` |
| **In-place event-ID cascade** (`bcic_iv_2a` `A04T`), **label fabrication** (`bcic_iv_2b`), & **phantom classes** (`HGD` 0 `tongue` epochs) | Pure non-mutating exact-match `remap_events_pure` + hard `EmptyClassInSchema` failure if any declared class has 0 samples | `arena-core` |
| **Alphabetical `cs` splits** producing 100% single-class `val`/`test` (e.g., MigraineDB Fold 4 `kappa = NaN`) & **subject ID collisions** (Issue #1: `"1"` vs `"10..14"`) | BLAKE3-seeded `StratifiedGroupKFold` across all 5 folds, boundary-exact subject parsers, and hard `MissingClassInSplit` guard on every fold | `arena-splits` |
| **Global-shuffle `ws` leakage** across 50%-overlapping sliding windows & **seed-coupled splits** | Automated consecutive tail-to-head overlap detector in `audit` + contiguous per-subject temporal/session blocks with configurable guard gap + split seed decoupled from training seed | `arena-splits` |
| **Exact / cross-subject duplicates** (`52.6%` dups, identical nights, contradictory-label pairs) & **100% flat channels** | Mandatory BLAKE3 exact + normalized fingerprint duplicate gate (flags & drops both halves of contradictory-label duplicates, catches whole-recording duplicates) + `always_flat_channels` quarantine | `arena-splits`, `arena-core` |
| **Global `50 Hz` notch on `60 Hz` US data** & trial-boundary FIR bleed | Per-segment zero-phase 4th-order Butterworth SOS `filtfilt` + spectral auto-detected `50 Hz` vs `60 Hz` notch + Kaiser-sinc resampler | `arena-dsp` |
| **CSV concurrency races** & slow single-thread CPU linear probes | Atomic PID-temp + `fsync` + rename `.meta.json` & `.eegbin` mmap store + Rayon multi-threaded warm-start L-BFGS (`arena-probe`) | `arena-io`, `arena-probe` |

---

## 🏗️ Workspace Architecture

```text
eeg-arena-rs/
├── Cargo.toml                     # Workspace manifest (Rust 2021, LTO release profile)
├── crates/
│   ├── arena-core/                # Units, exact framing, verified RAS 10-05/10-20 channels,
│   │                              # pure event remapper, per-window QC schema, .eegbin manifest
│   ├── arena-dsp/                 # Zero-phase Butterworth SOS filtfilt, auto 50/60 Hz notch,
│   │                              # Kaiser-sinc resampler, per-window QC telemetry
│   ├── arena-splits/              # BLAKE3 SplitRng, boundary-exact subject parser, duplicate gate,
│   │                              # stratified 5-fold CS, LOSO, guard-gap blocked WS
│   ├── arena-probe/               # Train-only StandardScaler, Rayon warm-start L-BFGS & Ridge,
│   │                              # BalAcc/AUROC/F1/Kappa/r/R²/RMSE, 95% CIs, exact Wilcoxon
│   ├── arena-io/                  # Pure-Rust EDF/EDF+/BDF, GDF, MAT5, BrainVision, CSV/TSV & NPY
│   │                              # readers, zero-copy .eegbin mmap store, FeatureExtractor, C-ABI FFI
│   ├── arena-datasets/            # Declarative registry & pure-Rust ingestion recipes for all 25
│   │                              # EEG-Arena datasets (22 Protocol-I + 3 Extended = 68 tasks)
│   └── arena-cli/                 # `eeg-arena` binary: catalog, ingest, audit, preprocess, split, probe, bench
├── python/
│   └── eeg_arena_rs/
│       ├── bridge.py              # Zero-copy mmap loader & C-ABI wrapper for PyTorch / NumPy
│       └── convert_hdf5.py        # Dual-mode (`compat` | `clean`) HDF5 -> .eegbin converter
└── scripts/
    ├── stream_verify_public.py    # Zero-bloat stream-1-subject -> ingest -> audit -> delete verifier
    └── verify_sklearn_parity.py   # Automated parity & speed suite vs scikit-learn / SciPy
```

---

## 🚀 Quick Start

### Step 1: 🛠️ Build & Test (Any macOS / Linux / Workstation)

Requires Rust `1.80+` (`rustup`). No GPU, no HDF5 C libraries, and no job scheduler are required to compile and run the full Rust workspace:

```bash
git clone https://github.com/thepiglab/eeg-arena-rs.git
cd eeg-arena-rs

# Build optimized release binary & C-ABI shared library
cargo build --release

# Run all unit & end-to-end integration tests (50 tests, 0 warnings)
cargo test --release
```

### Step 2: 📚 Inspect Dataset Catalog & Ingest Raw Datasets (Pure Rust)

List all 25 supported datasets (68 tasks) or ingest raw `.edf`/`.bdf`/`.gdf`/`.mat`/`.vhdr`/`.csv` directories directly into verified `.eegbin` stores:

```bash
# 1. Inspect the full 25-dataset catalog (or inspect a single dataset's tasks & fixed bugs)
./target/release/eeg-arena catalog
./target/release/eeg-arena catalog --dataset bcic_iv_2b

# 2a. Ingest any of the 25 datasets cleanly from raw files (fixes units, channels, events, dedup)
./target/release/eeg-arena ingest \
  --dataset bcic_iv_2a \
  --raw-dir /path/to/raw/bcic_iv_2a \
  --out ./clean_store \
  --task motor_imagery_left_right_foot_tongue_4class --strict

# 2b. Or stream-verify public PhysioNet datasets (downloads 1 subject, audits, deletes immediately!)
python3 scripts/stream_verify_public.py --binary ./target/release/eeg-arena --datasets all

# 2c. Or convert an existing legacy HDF5 cache in clean mode
python3 python/eeg_arena_rs/convert_hdf5.py \
  --input /path/to/cache.hdf5 \
  --output-dir ./clean_store \
  --mode clean --fix-units

# 3. Run the full integrity & leakage audit (checksum, units, flat channels, overlap, duplicates, channels)
./target/release/eeg-arena audit ./clean_store/bcic_iv_2a__motor_imagery_left_right_foot_tongue_4class.meta.json
```

---

## 📦 Supported Datasets & Native Ingestion

`arena-datasets` provides clean, leak-proof pure-Rust ingestion recipes for **all 22 Protocol-I datasets + 3 Extended datasets (`68` tasks total)** — run `eeg-arena catalog [--json]` for full official URLs, licensing, and task specs:

| Tier | Dataset IDs | Formats | Key Upstream Bugs Fixed Structurally |
| :--- | :--- | :--- | :--- |
| **Motor Imagery (Proto-I)** | `bcic_iv_1`, `bcic_iv_2a`, `bcic_iv_2b`, `figshare_largemi`, `figshare_meng2019`, `figshare_shudb`, `figshare_stroke`, `other_highgammadataset`, `other_openbmi`, `physionet_eegmmidb` | `.gdf`+`.mat`, `.mat`, `.edf`, `.vhdr` | `bcic_iv_2b` 64.6% cue-vs-feedback fabrication & `*02T` drops; `bcic_iv_2a` `A04T` cascade, `22→5` drop & `Pz/P2/POz` swap; `bcic_iv_1` `0.1uV` & 59ch (`CFC/CCP`); HGD Issue #1 (`1` vs `10..14`) & `"rest"` 4th class; SHUDB 52.6% `.mat`+`.edf` dups; Stroke flat-ch NaNs & `sub-04≡sub-05`; Meng2019 60 Hz & 49 Hz notch bug; OpenBMI seam FIR bleed |
| **ERP / Cognitive / Affective / Audio (Proto-I)** | `kaggle_inria`, `other_faced`, `physionet_eegmat`, `physionet_erpbci`, `zenodo_dtu`, `zenodo_kul` | `.csv`, `.edf`, `.mat`, `.npy` | `erpbci` 100% CS run-as-subject leak, missing Row 2 `"GHIJKL"` & multi-char `#Tgt*`; `kaggle_inria` `10⁷×` scale & 49.8% zero-pad (`T=200`); `faced` `1.4×10⁸×` scale, 33s FIR bleed & final-seg drop; `eegmat`/`dtu`/`kul` 94%–100% 50%-overlap `ws` leak |
| **Sleep & Clinical (Proto-I)** | `other_migrainedb`, `physionet_capslpdb`, `physionet_hmcsleepstaging`, `physionet_ucddb`, `tuh_eeg_events`, `tuh_eeg_slowing` | `.bdf`, `.edf`/`.rec` + `.txt`/`.csv` | `migrainedb` BioSemi pre-filter CAR killing `8,514×` RMS spread & stratified CS killing Fold 4 single-class; `capslpdb` `rbd10≡rbd11` quarantine; `ucddb` Jaeger-Toennies `dim='NV'` `1 mV` calibration; `tuev` `eval/` patient IDs + `.rec` dedup + cross-class dup quarantine; `tusl` per-channel conflict merge & non-overlapping 5s |
| **Extended Benchmarks** | `physionet_chbmit`, `physionet_sleepedfx`, `other_seed` | `.edf`, `.mat` | `chbmit` key-based summary parser recovering all 16 `chb24` seizures + `chb21→chb01` & `chb17a/b/c` merge; `sleepedfx` `SC4XX`/`ST7XX` night-merging + `>=30.0-1e-6`; `seed` per-trial independent filtering |

### Step 3: ✂️ Generate Verified Leak-Proof Splits & Evaluate Features

```bash
# 3. Generate a cryptographically certified 5-fold stratified Cross-Subject split
./target/release/eeg-arena split \
  --meta ./clean_store/store.meta.json \
  --mode cs --folds 5 --seed 42 \
  --out ./clean_store/splits_cs5.json

# 4. Run multi-threaded 5-fold linear probing on extracted [N, D] .npy features
./target/release/eeg-arena probe \
  --features ./embeddings.npy \
  --labels ./labels.npy \
  --splits ./clean_store/splits_cs5.json \
  --task classification \
  --json-out ./results.json \
  --csv-out ./results.csv

# 5. Run the built-in large-scale L-BFGS throughput benchmark (20,000 x 4,096 x 5)
./target/release/eeg-arena bench
```

---

## 🔌 Model Interface & Python Bridge

Any PyTorch EEG foundation model (LaBraM, CBraMod, REVE, LUNA, BIOT, EEGPT, MIND-EEG, UBM, etc.) can read `.eegbin` stores with **zero-copy memory mapping** and hand extracted embeddings straight to `arena-probe`:

```python
from eeg_arena_rs import ArenaProbeFFI, EegBinDataset
import torch

# Zero-copy mmap access to canonical µV windows [C, T] + verified RAS 6D coordinates
ds = EegBinDataset("./clean_store/store.meta.json")
loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False)

# Extract embeddings with your PyTorch model, then run multi-threaded Rust L-BFGS probing
# either directly in-process via `ArenaProbeFFI()` or via `eeg-arena probe`.
```

For pure-Rust extractors, implement the `arena_io::FeatureExtractor` trait to run extraction and evaluation end-to-end with zero Python overhead.

---

## 📊 Verified Parity & Benchmarks

Verified locally via `python3 scripts/verify_sklearn_parity.py` on an Apple M1 Max (10-core CPU, comparing against `scikit-learn` + Apple Accelerate AMX BLAS and `SciPy`):

| Verification Suite | `eeg-arena-rs` | Reference (`sklearn` / `SciPy`) | Max Discrepancy | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| Binary Metrics (BalAcc, AUROC, F1, Kappa) | Rust `arena-probe` | `sklearn.metrics` | **`1.11e-16`** | — |
| 5-Class Imbalanced Metrics + OvR Macro AUROC | Rust `arena-probe` | `sklearn.metrics` | **`5.55e-17`** | — |
| Exact Two-Sided Paired Wilcoxon (`n = 8, 12, 20`) | Rust `arena-probe` | `scipy.stats.wilcoxon` | **`0.00e+00`** | — |
| 5-Fold Closed-Form Ridge + 95% Student-t CI | Rust `arena-probe` | `sklearn.linear_model.Ridge` | **`4.00e-09`** | — |
| 16-Config L-BFGS Parity (Binary & 5-Class × 4 `C` × CW) | Rust `arena-probe` | `sklearn` L-BFGS | **`0.0000 pp` BalAcc** / `0.0010 pp` AUROC | — |
| **Large-Scale 4-`C` Warm-Start Sweep (`20,000 × 4,073 × 5`)** | **`7.58 s`** | `15.99 s` (AMX) / `28.31 s` (1T) | Identical `C* = 0.01` (`0.03 pp`) | **`2.11×` – `3.73×`** |
| **Well-Conditioned Correlated Fit (`20,000 × 4,073 × 5`)** | **`0.69 s`** | `1.67 s` (AMX) | **`0.0000 pp`** | **`2.40×`** |

---

## 🗺️ Roadmap

- [x] **Phase 1:** Core 6-crate Rust engine (`arena-core`, `arena-dsp`, `arena-splits`, `arena-probe`, `arena-io`, `arena-cli`), atomic `.eegbin` format, HDF5 `compat`/`clean` converter, C-ABI + Python bridge, and `scikit-learn`/`SciPy` parity verification.
- [x] **Phase 2:** Pure-Rust format readers (`EDF/EDF+/BDF`, `GDF`, `MAT5`, `BrainVision`, `CSV/TSV`) and native ingestion recipes (`arena-datasets`, `eeg-arena catalog`, `eeg-arena ingest`, `scripts/stream_verify_public.py`) for all 25 EEG-Arena datasets (`68` tasks), verified on real raw data with zero disk bloat.
- [ ] **Phase 3:** Standardized PyTorch evaluation adapters for open EEG foundation models with strict checkpoint-load verification (zero silent weight drops).

---

## 📄 License & Acknowledgments

Released under the [MIT License](LICENSE). Built as an independent, clean-room Rust re-architecture inspired by and audited against [`OrangeP0P/eeg-arena`](https://github.com/OrangeP0P/eeg-arena).
