"""Compare broad classification and optional item refinement on local labeled photos.

Run from backend with ``python -m evaluation.compare_items --manifest photos.json
--output results.json``. This command never downloads weights or tunes thresholds.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

from ml.catalog import LABELS
from ml.preprocessing import MAX_IMAGE_BYTES

REQUIRED_FIELDS = {"image", "category", "item_type", "split", "item_id"}
SUPPORTED_CATEGORIES = {label[1] for label in LABELS if label[1] is not None}
SPLITS = {"development", "test"}


@dataclass(frozen=True)
class Sample:
    """One photo and its human labels, independent of classifier predictions."""

    image: str
    path: Path
    category: str | None
    item_type: str | None
    split: str
    item_id: str


def _validate_fields(row, context):
    if not isinstance(row, dict):
        raise ValueError(f"{context} must be an object.")
    missing = REQUIRED_FIELDS - row.keys()
    if missing:
        raise ValueError(f"{context} is missing fields: {', '.join(sorted(missing))}.")
    for field in ("image", "item_id", "split"):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f"{context}: {field} must be a non-empty string.")
    category = row["category"]
    if category is not None and (
        not isinstance(category, str) or category not in SUPPORTED_CATEGORIES
    ):
        raise ValueError(f"{context}: category must be a supported key or null.")
    item_type = row["item_type"]
    if item_type is not None and (
        not isinstance(item_type, str) or not item_type.strip()
    ):
        raise ValueError(f"{context}: item_type must be a non-empty string or null.")
    if category is None and item_type is not None:
        raise ValueError(f"{context}: unsupported photos must have item_type null.")
    if row["split"] not in SPLITS:
        raise ValueError(f"{context}: split must be development or test.")


def validate_manifest(data, directory):
    """Validate all rows, rejecting duplicate paths and physical-object leakage."""
    if not isinstance(data, list) or not data:
        raise ValueError("Manifest must be a non-empty JSON list.")
    samples = []
    image_paths = set()
    item_splits = {}
    for number, row in enumerate(data, start=1):
        context = f"Manifest row {number}"
        _validate_fields(row, context)
        relative_path = Path(row["image"])
        if relative_path.is_absolute():
            raise ValueError(f"{context}: image must be relative to the manifest.")
        path = (Path(directory) / relative_path).resolve()
        if path in image_paths:
            raise ValueError(f"{context}: duplicate image: {row['image']}.")
        if not path.is_file():
            raise ValueError(f"{context}: image file does not exist: {path}.")
        item_id = row["item_id"].strip()
        previous_split = item_splits.get(item_id)
        if previous_split is not None and previous_split != row["split"]:
            raise ValueError(f"{context}: item_id {item_id!r} crosses dataset splits.")
        image_paths.add(path)
        item_splits[item_id] = row["split"]
        samples.append(
            Sample(
                row["image"],
                path,
                row["category"],
                row["item_type"],
                row["split"],
                item_id,
            )
        )
    return samples


def load_manifest(path, split="test"):
    """Read the full manifest before selecting the requested evaluation split."""
    if split not in SPLITS:
        raise ValueError("Split must be development or test.")
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read manifest {path}: {exc}") from exc
    samples = validate_manifest(data, path.resolve().parent)
    selected = [sample for sample in samples if sample.split == split]
    if not selected:
        raise ValueError(f"Manifest has no photos in the requested {split!r} split.")
    return selected


def _accepted_subtype(output):
    return (
        output.get("status") == "identified"
        and isinstance(output.get("item_type"), str)
        and bool(output["item_type"].strip())
    )


def summarize(results):
    """Count predictions, with fine-label accuracy restricted to labeled photos.

    Subtype coverage is accepted predictions / supported fine-labeled photos.
    Correct subtype predictions must also have the correct broad category.
    Unsupported photos and photos without fine labels are reported separately.
    """
    total = len(results)
    fine_total = sum(
        row["true_category"] is not None and row["true_item_type"] is not None
        for row in results
    )
    unsupported_total = sum(row["true_category"] is None for row in results)
    summary = {
        "total": total,
        "supported_total": total - unsupported_total,
        "unsupported_total": unsupported_total,
        "supported_fine_label_total": fine_total,
    }
    for model_name in ("baseline", "enhanced"):
        summary[model_name] = _model_metrics(results, model_name, fine_total)
    return summary


def _model_metrics(results, model_name, fine_total):
    broad_correct = accepted = correct = unsupported = unsupported_subtypes = 0
    unlabeled_subtypes = 0
    for row in results:
        output = row[model_name]["output"]
        identified = output.get("status") == "identified"
        expected = row["true_category"]
        broad_match = identified and output.get("category") == expected
        if expected is None:
            broad_correct += output.get("status") == "uncertain"
            unsupported += identified
            unsupported_subtypes += _accepted_subtype(output)
        else:
            broad_correct += broad_match
            if row["true_item_type"] is None:
                unlabeled_subtypes += _accepted_subtype(output)
            elif _accepted_subtype(output):
                accepted += 1
                correct += broad_match and output["item_type"] == row["true_item_type"]
    return {
        "broad_correct_count": broad_correct,
        "broad_accuracy": broad_correct / len(results) if results else None,
        "accepted_subtype_count": accepted,
        "correct_accepted_subtype_count": correct,
        "subtype_accuracy": correct / accepted if accepted else None,
        "subtype_coverage": accepted / fine_total if fine_total else None,
        "unsupported_acceptance_count": unsupported,
        "unsupported_subtype_acceptance_count": unsupported_subtypes,
        "unlabeled_subtype_acceptance_count": unlabeled_subtypes,
    }


def _read_photo(sample):
    try:
        with sample.path.open("rb") as image:
            image_bytes = image.read(MAX_IMAGE_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"Cannot read image {sample.image}: {exc}") from exc
    if not image_bytes:
        raise ValueError(f"Image {sample.image} is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image {sample.image} exceeds {MAX_IMAGE_BYTES} bytes.")
    return image_bytes


def run_benchmark(samples, baseline, enhanced):
    """Evaluate every selected image; abort on failure rather than omit a row."""
    results = []
    for sample in samples:
        image_bytes = _read_photo(sample)
        row = {
            "image": sample.image,
            "sha256": hashlib.sha256(image_bytes).hexdigest(),
            "item_id": sample.item_id,
            "split": sample.split,
            "true_category": sample.category,
            "true_item_type": sample.item_type,
        }
        for name, classifier in (("baseline", baseline), ("enhanced", enhanced)):
            start = perf_counter()
            try:
                output = classifier.classify(image_bytes)
            except (OSError, ValueError, RuntimeError) as exc:
                raise ValueError(
                    f"Image {sample.image}, {name} classification failed: {exc}"
                ) from exc
            elapsed = perf_counter() - start
            if not isinstance(output, dict) or output.get("status") not in {
                "identified",
                "uncertain",
            }:
                raise ValueError(f"Image {sample.image}: invalid {name} output.")
            if name == "enhanced" and (
                output.get("refinement", {}).get("status") == "unavailable"
                or output.get("decision", {}).get("contextual_glass", {}).get("status")
                == "unavailable"
            ):
                raise ValueError(
                    f"Image {sample.image}: item model unavailable; install and "
                    "verify refinement weights before evaluating."
                )
            row[name] = {"output": output, "elapsed_seconds": elapsed}
        results.append(row)
    return {"summary": summarize(results), "results": results}


def _default_classifiers():
    # Import only when running inference; validation/tests need no optional weights.
    from ml.classifier import ImageClassifier  # pylint: disable=import-outside-toplevel
    from ml.adjudication import (  # pylint: disable=import-outside-toplevel
        CategoryAdjudicator,
    )
    from ml.item_model import (  # pylint: disable=import-outside-toplevel
        SiglipPredictor,
    )

    predictor = SiglipPredictor(use_organic_prompts=False, use_container_prompts=False)
    return ImageClassifier(refiner=None), ImageClassifier(
        refiner=CategoryAdjudicator(
            predictor, context_predictor=predictor.predict_context
        )
    )


def main(argv=None):
    """Write a reproducible JSON report or exit with a contextual error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=sorted(SPLITS), default="test")
    args = parser.parse_args(argv)
    try:
        samples = load_manifest(args.manifest, args.split)
        output_path = args.output.resolve()
        if output_path == args.manifest.resolve() or any(
            output_path == sample.path for sample in samples
        ):
            raise ValueError(
                "Output must not overwrite the manifest or an input image."
            )
        baseline, enhanced = _default_classifiers()
        report = run_benchmark(samples, baseline, enhanced)
        report.update(
            {
                "schema_version": 1,
                "manifest": str(args.manifest),
                "split": args.split,
                "timing_note": (
                    "Sequential wall-clock seconds, including lazy model loading on "
                    "the first call; these are not warmed-up latency measurements."
                ),
            }
        )
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Evaluation error: {exc}\n")
    print(f"Evaluated {report['summary']['total']} photos; wrote {args.output}.")


if __name__ == "__main__":
    main()
