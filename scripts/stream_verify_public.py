#!/usr/bin/env python3
"""
HPC-agnostic, zero-bloat stream-and-delete verification harness for public EEG-Arena datasets.

For each selected public dataset, this script:
  1. Streams 1–2 real raw files into a temporary directory.
  2. Runs `eeg-arena ingest --allow-partial` and `eeg-arena audit --json-out`.
  3. Records shape, RMS, channels, class counts, dedup counts, and PASS/FAIL status.
  4. IMMEDIATELY deletes all downloaded raw files and temporary `.eegbin` stores in a
     `finally:` block so peak disk footprint stays tiny (<150 MB) and net disk growth is ~0 B!

Zero third-party Python dependencies (standard library only). Works on any laptop, workstation,
or server.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any


# Curated 1-subject public PhysioNet samples (open ODC-By 1.0, no credentials required)
PUBLIC_STREAM_RECIPES: dict[str, dict[str, Any]] = {
    "physionet_eegmmidb": {
        "task": "motor_imagery_left_right_both_fists_feet_4class",
        "files": [
            (
                "S001/S001R04.edf",
                "https://physionet.org/files/eegmmidb/1.0.0/S001/S001R04.edf",
            ),
            (
                "S001/S001R06.edf",
                "https://physionet.org/files/eegmmidb/1.0.0/S001/S001R06.edf",
            ),
        ],
    },
    "physionet_eegmat": {
        "task": "mental_arithmetic_rest_2class",
        "files": [
            (
                "Subject00_1.edf",
                "https://physionet.org/files/eegmat/1.0.0/Subject00_1.edf",
            ),
            (
                "Subject00_2.edf",
                "https://physionet.org/files/eegmat/1.0.0/Subject00_2.edf",
            ),
        ],
    },
    "physionet_erpbci": {
        "task": "p300_target_detection_2class",
        "files": [
            (
                "s01/rc01.edf",
                "https://physionet.org/files/erpbci/1.0.0/s01/rc01.edf",
            ),
        ],
    },
    "physionet_chbmit": {
        "task": "seizure_detection_2class",
        "files": [
            (
                "chb24/chb24_01.edf",
                "https://physionet.org/files/chbmit/1.0.0/chb24/chb24_01.edf",
            ),
            (
                "chb24/chb24-summary.txt",
                "https://physionet.org/files/chbmit/1.0.0/chb24/chb24-summary.txt",
            ),
        ],
    },
    "physionet_sleepedfx": {
        "task": "sleep_staging_30s_5class",
        "files": [
            (
                "SC4001E0-PSG.edf",
                "https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/SC4001E0-PSG.edf",
            ),
            (
                "SC4001EC-Hypnogram.edf",
                "https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/SC4001EC-Hypnogram.edf",
            ),
        ],
    },
    "physionet_ucddb": {
        "task": "sleep_staging_30s_5class",
        "files": [
            (
                "ucddb002.rec",
                "https://physionet.org/files/ucddb/1.0.0/ucddb002.rec",
            ),
            (
                "ucddb002_stage.txt",
                "https://physionet.org/files/ucddb/1.0.0/ucddb002_stage.txt",
            ),
        ],
    },
    "physionet_hmcsleepstaging": {
        "task": "sleep_staging_30s_5class",
        "files": [
            (
                "SN001.edf",
                "https://physionet.org/files/hmc-sleep-staging/1.1/recordings/SN001.edf",
            ),
            (
                "SN001_sleepscoring.txt",
                "https://physionet.org/files/hmc-sleep-staging/1.1/recordings/SN001_sleepscoring.txt",
            ),
        ],
    },
    "physionet_capslpdb": {
        "task": "sleep_staging_30s_5class",
        "files": [
            (
                "sdb1.edf",
                "https://physionet.org/files/capslpdb/1.0.0/sdb1.edf",
            ),
            (
                "sdb1.txt",
                "https://physionet.org/files/capslpdb/1.0.0/sdb1.txt",
            ),
        ],
    },
}


def download_file(url: str, dst: Path, timeout: int = 120) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "eeg-arena-rs/0.1 stream-verify"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dst, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    return dst.stat().st_size


def verify_dataset(
    binary: Path,
    dataset_id: str,
    spec: dict[str, Any],
    work_root: Path | None,
    timeout: int,
) -> dict[str, Any]:
    t0 = time.monotonic()
    tmp_dir = Path(
        tempfile.mkdtemp(
            prefix=f"eeg_arena_stream_{dataset_id}_",
            dir=str(work_root) if work_root else None,
        )
    )
    raw_dir = tmp_dir / "raw"
    out_dir = tmp_dir / "out"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "dataset": dataset_id,
        "task": spec["task"],
        "downloaded_bytes": 0,
        "status": "FAIL",
        "elapsed_sec": 0.0,
    }

    try:
        dl_bytes = 0
        for rel_path, url in spec["files"]:
            dl_bytes += download_file(url, raw_dir / rel_path, timeout=timeout)
        result["downloaded_bytes"] = dl_bytes

        ingest_cmd = [
            str(binary),
            "ingest",
            "--dataset",
            dataset_id,
            "--raw-dir",
            str(raw_dir),
            "--out",
            str(out_dir),
            "--task",
            spec["task"],
            "--allow-partial",
        ]
        ing = subprocess.run(ingest_cmd, capture_output=True, text=True, check=False)
        result["ingest_rc"] = ing.returncode
        if ing.returncode != 0:
            result["error"] = (ing.stderr or ing.stdout).strip()[-1000:]
            return result

        meta_path = out_dir / f"{dataset_id}__{spec['task']}.meta.json"
        report_path = out_dir / f"{dataset_id}__{spec['task']}.ingest_report.json"
        audit_json = out_dir / "audit.json"

        aud = subprocess.run(
            [str(binary), "audit", str(meta_path), "--json-out", str(audit_json)],
            capture_output=True,
            text=True,
            check=False,
        )
        result["audit_rc"] = aud.returncode
        if report_path.is_file():
            ing_rep = json.loads(report_path.read_text())
            result["n_subjects"] = ing_rep["n_subjects"]
            result["n_channels"] = ing_rep["n_channels"]
            result["n_times"] = ing_rep["n_times"]
            result["n_epochs_kept"] = ing_rep["n_epochs_kept"]
            result["n_duplicates_dropped"] = ing_rep["n_duplicates_dropped"]
            result["class_counts"] = ing_rep["class_counts"]
            result["median_rms_uv"] = round(ing_rep["unit_audit"]["median_rms_uv"], 3)
            result["unit_pass"] = ing_rep["unit_audit"]["passed"]
            result["warnings"] = ing_rep["warnings"]

        if audit_json.is_file():
            aud_rep = json.loads(audit_json.read_text())
            result["audit_overall_pass"] = aud_rep["overall_pass"]
            result["checksum_verified"] = aud_rep["checksum_verified"]
            result["off_by_one"] = aud_rep["off_by_one"] is not None
            result["sliding_overlap_pairs"] = aud_rep["sliding_overlap"]["n_overlapping_pairs"]
            if aud_rep["overall_pass"]:
                result["status"] = "PASS"
        else:
            result["error"] = (aud.stderr or aud.stdout).strip()[-1000:]

        return result
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    finally:
        # Strict immediate deletion after EVERY single dataset!
        shutil.rmtree(tmp_dir, ignore_errors=True)
        result["elapsed_sec"] = round(time.monotonic() - t0, 2)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stream-1-subject -> ingest -> audit -> delete-immediately verification for public EEG-Arena datasets."
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("./target/release/eeg-arena"),
        help="Path to compiled `eeg-arena` binary",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="physionet_eegmmidb,physionet_eegmat,physionet_erpbci,physionet_chbmit,physionet_sleepedfx,physionet_ucddb",
        help="Comma-separated dataset IDs to stream-verify (or 'all')",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional parent directory for temporary streaming dirs (deleted immediately after each dataset)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save summary verification JSON",
    )
    parser.add_argument("--timeout", type=int, default=180, help="HTTP download timeout in seconds")
    args = parser.parse_args()

    if not args.binary.is_file():
        print(f"ERROR: binary not found at '{args.binary}' (build with `cargo build --release`)", file=sys.stderr)
        return 2

    if args.datasets.strip().lower() == "all":
        selected = list(PUBLIC_STREAM_RECIPES.keys())
    else:
        selected = [d.strip() for d in args.datasets.split(",") if d.strip()]

    if args.work_dir:
        args.work_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for ds in selected:
        if ds not in PUBLIC_STREAM_RECIPES:
            print(f"ERROR: unknown public stream recipe '{ds}'. Available: {sorted(PUBLIC_STREAM_RECIPES)}", file=sys.stderr)
            return 2
        print(f"[stream-verify] {ds} ...", flush=True)
        res = verify_dataset(args.binary, ds, PUBLIC_STREAM_RECIPES[ds], args.work_dir, args.timeout)
        results.append(res)
        mb = res["downloaded_bytes"] / (1024 * 1024)
        if res["status"] == "PASS":
            print(
                f"  PASS | dl={mb:.1f}MB (deleted) | shape=[N={res.get('n_epochs_kept')}, "
                f"C={res.get('n_channels')}, T={res.get('n_times')}] | RMS={res.get('median_rms_uv')} uV | "
                f"classes={res.get('class_counts')} | {res['elapsed_sec']}s",
                flush=True,
            )
        else:
            print(f"  FAIL | dl={mb:.1f}MB (deleted) | err={res.get('error')}", flush=True)

    summary = {
        "n_tested": len(results),
        "n_passed": sum(1 for r in results if r["status"] == "PASS"),
        "results": results,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2))
        print(f"Wrote verification summary: {args.json_out}")

    return 0 if summary["n_passed"] == summary["n_tested"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
