#!/usr/bin/env python3
"""Read-only BraTS2021 whole-cohort audit.

Usage (from repository root):
    python scripts/audit_brats2021.py --root data/raw/brats2021 \
        --out reports/brats2021_audit

Produces:
    subjects.csv              One row per subject with failures/flags and geometry
    modalities.csv            Per-modality intensity and spatial-support metrics
    slices.csv                Per-subject, per-axial-slice coverage/tumour metrics
    windows.csv               Per-subject, per-11-slice-window coverage measures
    cohort_windows.csv        Cohort-wide ranked window metrics
    duplicate_candidates.csv  Identical and perceptually similar T1 image candidates
    summary.json              Machine-readable results and QC thresholds

This program never modifies source NIfTI files and does not perform normalization,
patient exclusions, or train/validation/test assignment.
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

MODALITIES = ("flair", "t1", "t1ce", "t2")
ALL = MODALITIES + ("seg",)
EXPECTED_SHAPE = (240, 240, 155)
VALID_LABELS = {0, 1, 2, 4}


def emit_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def finite_float(x):
    f = float(x)
    return round(f, 7) if np.isfinite(f) else None


def fingerprint(data):
    """Coarse spatial fingerprint for *candidate* near-duplicates; not a proof.

    Sampling a 3D grid and binarizing the nonzero anatomical mask is robust to
    contrast scaling, but intentionally sensitive to anatomy and crop/location.
    """
    sampled = np.asarray(data[::8, ::8, ::5], dtype=np.float32)
    support = np.packbits(sampled > 0)
    return hashlib.sha256(support.tobytes()).hexdigest()


def approximate_signature(data):
    """Small normalized spatial vector, to shortlist possible near duplicates."""
    sample = np.asarray(data[::12, ::12, ::8], dtype=np.float32)
    valid = np.isfinite(sample) & (sample != 0)
    if np.count_nonzero(valid) < 10:
        return None
    lo, hi = np.percentile(sample[valid], [1, 99])
    if hi <= lo:
        return None
    sample = np.clip((sample - lo) / (hi - lo), 0, 1)
    sample[~valid] = 0
    return sample.reshape(-1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/raw/brats2021"))
    ap.add_argument("--out", type=Path, default=Path("reports/brats2021_audit"))
    ap.add_argument("--window", type=int, default=11)
    ap.add_argument("--near-duplicate-threshold", type=float, default=0.995,
                    help="Correlation threshold for shortlist only, default 0.995")
    ap.add_argument("--skip-near-duplicates", action="store_true")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    out = args.out.expanduser().resolve()
    if not root.is_dir():
        ap.error(f"Dataset directory not found: {root}")
    if out == root or root in out.parents:
        ap.error("Report output must be outside the raw data directory")
    if not (1 <= args.window <= EXPECTED_SHAPE[2]):
        ap.error("--window must be between 1 and 155")

    out.mkdir(parents=True, exist_ok=True)
    subjects = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("BraTS2021_"))
    if not subjects:
        ap.error("No BraTS2021_* directories found")

    subject_rows, modality_rows, slice_rows, window_rows = [], [], [], []
    fingerprints = defaultdict(list)
    signatures = {}
    exact_digests = defaultdict(list)
    status_counter = Counter()
    total = len(subjects)
    start = time.monotonic()

    print(f"Auditing {total} subject directories; inputs: {root}", flush=True)
    for index, subject in enumerate(subjects, 1):
        sid = subject.name
        flags = []
        arrays = {}
        affines = {}
        zooms = {}
        shapes = {}
        paths = {}
        files = [p for p in subject.iterdir() if p.is_file()]
        if len(files) != 5:
            flags.append(f"file_count_{len(files)}")
        for mode in ALL:
            matches = [p for p in files if p.name == f"{sid}_{mode}.nii.gz"]
            if len(matches) != 1:
                flags.append(f"{mode}_file_count_{len(matches)}")
                continue
            path = matches[0]
            paths[mode] = path
            try:
                img = nib.load(str(path))
                data = np.asarray(img.dataobj)
                if data.ndim != 3:
                    flags.append(f"{mode}_not_3d")
                    continue
                if not np.all(np.isfinite(img.affine)):
                    flags.append(f"{mode}_invalid_affine")
                affines[mode] = img.affine.copy()
                zooms[mode] = tuple(float(x) for x in img.header.get_zooms()[:3])
                shapes[mode] = data.shape
                if data.shape != EXPECTED_SHAPE:
                    flags.append(f"{mode}_unexpected_shape")
                if not np.isfinite(data).all():
                    flags.append(f"{mode}_nonfinite")
                if np.any(data < 0):
                    flags.append(f"{mode}_negative")
                if np.count_nonzero(data) == 0:
                    flags.append(f"{mode}_empty")
                if mode == "seg":
                    labels, counts = np.unique(data, return_counts=True)
                    unrecognized = set(int(x) for x in labels) - VALID_LABELS
                    if unrecognized:
                        flags.append("unexpected_labels_" + "_".join(map(str, sorted(unrecognized))))
                else:
                    mask = data != 0
                    inside = data[mask & np.isfinite(data)]
                    p1, p50, p99 = (np.percentile(inside, [1, 50, 99]) if inside.size
                                    else (np.nan, np.nan, np.nan))
                    modality_rows.append({
                        "subject": sid, "modality": mode,
                        "nonzero": int(np.count_nonzero(mask)),
                        "fraction_nonzero": finite_float(mask.mean()),
                        "min": finite_float(np.min(data)), "max": finite_float(np.max(data)),
                        "p01_nonzero": finite_float(p1), "median_nonzero": finite_float(p50),
                        "p99_nonzero": finite_float(p99),
                        "mean_nonzero": finite_float(inside.mean()) if inside.size else None,
                        "std_nonzero": finite_float(inside.std()) if inside.size else None,
                        "nonfinite": int(np.count_nonzero(~np.isfinite(data))),
                        "negative": int(np.count_nonzero(data < 0)),
                    })
                    if mode == "t1":
                        fingerprints[fingerprint(data)].append(sid)
                        sig = approximate_signature(data)
                        if sig is not None and not args.skip_near_duplicates:
                            signatures[sid] = sig
                        # Hash uncompressed NIfTI voxel values; exact equality despite
                        # distinct .nii.gz gzip metadata/encoding.
                        exact_digests[hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()].append(sid)
                arrays[mode] = data
            except Exception as exc:
                flags.append(f"{mode}_read_error_{type(exc).__name__}")
                print(f"  ERROR {sid}/{mode}: {exc}", file=sys.stderr, flush=True)

        if len(arrays) == 5:
            for mode in ALL:
                if shapes[mode] != shapes["flair"]:
                    flags.append(f"{mode}_shape_mismatch")
                if not np.allclose(affines[mode], affines["flair"], rtol=0, atol=1e-4):
                    flags.append(f"{mode}_affine_mismatch")
                if not np.allclose(zooms[mode], zooms["flair"], rtol=0, atol=1e-4):
                    flags.append(f"{mode}_zooms_mismatch")
            shape = shapes["flair"]
            if all(shapes[m] == shape for m in ALL):
                masks = [arrays[m] != 0 for m in MODALITIES]
                union = np.logical_or.reduce(masks)
                intersection = np.logical_and.reduce(masks)
                # Presence masks are only proxies for brain support, not clinical segmentations.
                union_area = union.sum(axis=(0, 1)).astype(int)
                common_area = intersection.sum(axis=(0, 1)).astype(int)
                seg_area = (arrays["seg"] != 0).sum(axis=(0, 1)).astype(int)
                masks_per_slice = [mask.sum(axis=(0, 1)).astype(int) for mask in masks]
                gap = int(np.count_nonzero(union & ~intersection))
                dice = (2 * int(intersection.sum()) / (int(union.sum()) + int(intersection.sum()))
                        if union.any() else 0.0)
                if gap > 0:
                    # No automatic exclusion: report mismatch fraction.
                    if gap / max(int(union.sum()), 1) > 0.01:
                        flags.append("support_disagreement_gt_1pct")
                if not np.any(seg_area):
                    flags.append("empty_segmentation")
                if np.any((arrays["seg"] != 0) & (~union)):
                    flags.append("seg_outside_modality_support")
                nonzero_slices = np.flatnonzero(union_area)
                if len(nonzero_slices) == 0:
                    flags.append("all_modalities_empty")
                elif len(nonzero_slices) < 80:
                    flags.append("sparse_axial_coverage_lt_80")
                for z in range(shape[2]):
                    slice_rows.append({
                        "subject": sid, "z": z,
                        "union_voxels": int(union_area[z]),
                        "common_voxels": int(common_area[z]),
                        "support_fraction": finite_float(common_area[z] / union_area[z]) if union_area[z] else None,
                        "tumour_voxels": int(seg_area[z]),
                        **{f"{m}_voxels": int(masks_per_slice[j][z]) for j, m in enumerate(MODALITIES)},
                    })
                w = args.window
                for left in range(shape[2] - w + 1):
                    right = left + w
                    vals = union_area[left:right]
                    common = common_area[left:right]
                    tumour = seg_area[left:right]
                    window_rows.append({
                        "subject": sid, "start": left, "end_inclusive": right - 1,
                        "mean_union_voxels": finite_float(np.mean(vals)),
                        "min_union_voxels": int(np.min(vals)),
                        "mean_common_voxels": finite_float(np.mean(common)),
                        "min_common_voxels": int(np.min(common)),
                        "mean_common_fraction": finite_float(sum(common) / sum(vals)) if sum(vals) else None,
                        "tumour_voxels": int(sum(tumour)),
                        "empty_slices": int(np.count_nonzero(vals == 0)),
                    })
                subject_rows.append({
                    "subject": sid, "status": "FLAGGED" if flags else "NO_FLAGS",
                    "flags": ";".join(sorted(set(flags))),
                    "shape": "x".join(map(str, shape)),
                    "zooms_mm": ",".join(f"{v:g}" for v in zooms["flair"]),
                    "support_union_voxels": int(union.sum()),
                    "support_common_voxels": int(intersection.sum()),
                    "support_mismatch_voxels": gap,
                    "support_common_fraction": finite_float(intersection.sum() / union.sum()) if union.any() else None,
                    "support_overlap_dice": finite_float(dice),
                    "tumour_voxels": int(np.count_nonzero(arrays["seg"])),
                    "occupied_axial_slices": int(len(nonzero_slices)),
                    "first_occupied_slice": int(nonzero_slices[0]) if len(nonzero_slices) else None,
                    "last_occupied_slice": int(nonzero_slices[-1]) if len(nonzero_slices) else None,
                })
            else:
                flags.append("shape_mismatch_prevents_slice_audit")
        if len(arrays) != 5 or "shape_mismatch_prevents_slice_audit" in flags:
            subject_rows.append({"subject": sid, "status": "FAILED_TO_AUDIT", "flags": ";".join(sorted(set(flags)))})

        status_counter[subject_rows[-1]["status"]] += 1
        # Explicitly release subject arrays before next patient.
        del arrays
        if index % 25 == 0 or index == total:
            elapsed = time.monotonic() - start
            print(f"  {index:4d}/{total} subjects ({elapsed:.1f}s elapsed)", flush=True)

    dup_rows = []
    for category, groups in (("exact_t1_voxel_hash", exact_digests),
                             ("identical_t1_support_fingerprint", fingerprints)):
        for entries in groups.values():
            if len(entries) > 1:
                for i, a in enumerate(entries):
                    for b in entries[i+1:]:
                        dup_rows.append({"subject_a": a, "subject_b": b, "type": category,
                                         "correlation": "", "interpretation": "manual_review"})
    # Near-duplicate search is a conservative fast candidate generator: matrix
    # multiplication of centered small vectors in batches, never 3D full-resolution.
    if not args.skip_near_duplicates and len(signatures) >= 2:
        ids = sorted(signatures)
        X = np.stack([signatures[s] for s in ids]).astype(np.float32)
        X -= X.mean(axis=1, keepdims=True)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        seen = {(min(x["subject_a"], x["subject_b"]), max(x["subject_a"], x["subject_b"]))
                for x in dup_rows}
        for i in range(0, len(ids), 128):
            scores = X[i:i+128] @ X.T
            for row, sid in enumerate(ids[i:i+128]):
                for j in np.flatnonzero(scores[row] >= args.near_duplicate_threshold):
                    if i + row >= j:
                        continue
                    pair = (sid, ids[j])
                    if pair in seen:
                        continue
                    seen.add(pair)
                    dup_rows.append({"subject_a": sid, "subject_b": ids[j],
                                     "type": "near_t1_sampled_correlation",
                                     "correlation": round(float(scores[row, j]), 7),
                                     "interpretation": "manual_review_not_proven_duplicate"})

    window_groups = defaultdict(list)
    for r in window_rows:
        window_groups[r["start"]].append(r)
    cohort_windows = []
    for left, grp in sorted(window_groups.items()):
        common = np.array([r["mean_common_voxels"] for r in grp], dtype=float)
        minimum = np.array([r["min_common_voxels"] for r in grp], dtype=float)
        tumour = np.array([r["tumour_voxels"] for r in grp], dtype=float)
        cohort_windows.append({
            "start": left, "end_inclusive": left + args.window - 1,
            "subject_count": len(grp),
            "mean_common_voxels": finite_float(common.mean()),
            "p10_mean_common_voxels": finite_float(np.percentile(common, 10)),
            "median_min_common_voxels": finite_float(np.median(minimum)),
            "fraction_subjects_with_tumour": finite_float(np.mean(tumour > 0)),
            "mean_tumour_voxels": finite_float(tumour.mean()),
            "fraction_subjects_with_empty_slices": finite_float(np.mean([r["empty_slices"] > 0 for r in grp])),
        })
    cohort_windows.sort(key=lambda r: (-r["p10_mean_common_voxels"], -r["mean_common_voxels"]))
    for i, r in enumerate(cohort_windows, 1):
        r["rank_by_p10_anatomical_support"] = i

    emit_csv(out / "subjects.csv", subject_rows,
             ["subject", "status", "flags", "shape", "zooms_mm", "support_union_voxels",
              "support_common_voxels", "support_mismatch_voxels", "support_common_fraction",
              "support_overlap_dice", "tumour_voxels", "occupied_axial_slices",
              "first_occupied_slice", "last_occupied_slice"])
    emit_csv(out / "modalities.csv", modality_rows,
             ["subject", "modality", "nonzero", "fraction_nonzero", "min", "max", "p01_nonzero",
              "median_nonzero", "p99_nonzero", "mean_nonzero", "std_nonzero", "nonfinite", "negative"])
    emit_csv(out / "slices.csv", slice_rows,
             ["subject", "z", "union_voxels", "common_voxels", "support_fraction", "tumour_voxels",
              "flair_voxels", "t1_voxels", "t1ce_voxels", "t2_voxels"])
    emit_csv(out / "windows.csv", window_rows,
             ["subject", "start", "end_inclusive", "mean_union_voxels", "min_union_voxels",
              "mean_common_voxels", "min_common_voxels", "mean_common_fraction",
              "tumour_voxels", "empty_slices"])
    emit_csv(out / "cohort_windows.csv", cohort_windows,
             ["rank_by_p10_anatomical_support", "start", "end_inclusive", "subject_count",
              "mean_common_voxels", "p10_mean_common_voxels", "median_min_common_voxels",
              "fraction_subjects_with_tumour", "mean_tumour_voxels",
              "fraction_subjects_with_empty_slices"])
    emit_csv(out / "duplicate_candidates.csv", dup_rows,
             ["subject_a", "subject_b", "type", "correlation", "interpretation"])
    report = {
        "input": str(root), "output": str(out), "subject_count": total,
        "status_counts": dict(status_counter), "modalities": list(MODALITIES),
        "expected_shape": list(EXPECTED_SHAPE), "expected_labels": sorted(VALID_LABELS),
        "window_length": args.window, "duplicate_candidate_entries": len(dup_rows),
        "notes": [
            "All NIfTI source files remain unchanged.",
            "NO_FLAGS is not clinical validation; imaging artefacts and cross-patient leakage require review.",
            "T1 duplicate checks are candidates only; evaluate all modalities and metadata before excluding patients.",
            "T1 voxel hashes are exact (within identical stored dtype), but image/header metadata are not hashed.",
            "Near-duplicate correlation is measured on sparse sampled intensities, not full volumes.",
            "Nonzero support is a surrogate and is not an anatomical segmentation.",
            "Window ranking uses the 10th percentile of mean shared nonzero anatomical voxels; not tumour content.",
            "Any subject failing image load/shape checks is absent from slice/window reports and must be reviewed.",
            "One or more challenge add-on TARs may contain replacements for the main training TAR; investigate separately.",
        ],
        "flag_counts": dict(Counter(f for r in subject_rows for f in r.get("flags", "").split(";") if f)),
        "top_5_windows": cohort_windows[:5],
        "original_69_to_79": next((r for r in cohort_windows if r["start"] == 69), None),
        "elapsed_seconds": round(time.monotonic() - start, 1),
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\nAUDIT FINISHED")
    print(json.dumps({k: report[k] for k in ("subject_count", "status_counts", "duplicate_candidate_entries", "elapsed_seconds")}, indent=2))
    print("\nTop candidate windows (coverage-based, provisional):")
    for r in cohort_windows[:5]:
        print(f"  {r['start']:3d}-{r['end_inclusive']:3d}: p10 shared voxels = {r['p10_mean_common_voxels']:.1f}")
    print("\nOriginal 69-79:", report["original_69_to_79"])
    print("\nReports:", out)


if __name__ == "__main__":
    main()
