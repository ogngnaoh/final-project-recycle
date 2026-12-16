"""Compare optional container prompts against the current six-material policy.

Run from backend with ``python -m evaluation.compare_materials --manifest photos.json
--output results.json``. No weights are downloaded and no thresholds are tuned.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from time import perf_counter

from evaluation.compare_glass import (
    _system_metrics,
    _valid_bank,
    _validate_context,
    _validate_output,
    _write_report,
)
from evaluation.compare_items import SPLITS, _read_photo, load_manifest

SYSTEMS = {
    "baseline": "Original MobileNet/iAny, evaluated once with refiner=None.",
    "current": "Existing material policy with original item prompts and glass context.",
    "candidate": "Same policy with explicit container prompts and glass context.",
}
PLASTIC = {"plastic_bottle", "plastic_other"}


def _outcome(output, truth):
    if output["status"] == "uncertain":
        return "uncertain"
    return "correct" if truth is not None and output["category"] == truth else "wrong"


def _metrics(results, name):
    metrics = _system_metrics(results, name)
    metrics.update(plastic_to_metal_count=0, metal_to_plastic_count=0)
    for row in results:
        output = row[name]["output"]
        if output["status"] == "identified":
            metrics["plastic_to_metal_count"] += (
                row["true_category"] in PLASTIC and output["category"] == "metal"
            )
            metrics["metal_to_plastic_count"] += (
                row["true_category"] == "metal" and output["category"] in PLASTIC
            )
    return metrics


def _transitions(results):
    transitions = {
        "current_correct_lost_count": 0,
        "correct_to_uncertain_count": 0,
        "correct_to_wrong_count": 0,
        "uncertain_to_correct_count": 0,
        "uncertain_to_wrong_count": 0,
        "wrong_to_correct_count": 0,
        "wrong_to_uncertain_count": 0,
    }
    for row in results:
        before = _outcome(row["current"]["output"], row["true_category"])
        after = _outcome(row["candidate"]["output"], row["true_category"])
        if before != after:
            transitions[f"{before}_to_{after}_count"] += 1
            transitions["current_correct_lost_count"] += before == "correct"
    return transitions


def summarize(results):
    """Keep correct automatic decisions, mistakes, and abstentions separate."""
    summary = {
        "total": len(results),
        "supported_total": sum(row["true_category"] is not None for row in results),
        **{name: _metrics(results, name) for name in SYSTEMS},
        "current_to_candidate": _transitions(results),
        "by_true_category": {},
    }
    summary["unsupported_total"] = summary["total"] - summary["supported_total"]
    groups = sorted({row["true_category"] or "unsupported" for row in results})
    for category in groups:
        subset = [
            row
            for row in results
            if (row["true_category"] or "unsupported") == category
        ]
        summary["by_true_category"][category] = {
            "total": len(subset),
            **{name: _metrics(subset, name) for name in SYSTEMS},
            "current_to_candidate": _transitions(subset),
        }
    return summary


def _timed(function, arguments, name, image):
    start = perf_counter()
    try:
        output = function(*arguments)
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        raise ValueError(f"Image {image}, {name} classification failed: {exc}") from exc
    elapsed = perf_counter() - start
    _validate_output(output, name, image)
    return {"output": deepcopy(output), "elapsed_seconds": elapsed}


def _primary_bank(output, name, image):
    """Recover the actually used primary bank even after contextual replacement."""
    decision = output["decision"]
    context = decision.get("contextual_glass")
    if context is None:
        _validate_context(output, output, image)
    else:
        primary = {"status": "uncertain", "decision": context.get("primary_decision")}
        _validate_context(primary, output, image)
        decision = context["primary_decision"]
    views = decision.get("views")
    if (
        not isinstance(views, list)
        or len(views) != 2
        or not all(isinstance(view, dict) for view in views)
    ):
        raise ValueError(f"Image {image}: incomplete {name} primary evidence.")
    model = decision.get("model", {})
    if not isinstance(model, dict):
        raise ValueError(f"Image {image}: invalid {name} primary model metadata.")
    bank = model.get("text_bank")
    if bank is not None and (
        not _valid_bank(bank) or decision.get("text_bank") != bank
    ):
        raise ValueError(f"Image {image}: invalid {name} primary text bank metadata.")
    if name == "candidate" and bank is None:
        raise ValueError(f"Image {image}: candidate container bank metadata missing.")
    return bank


def run_benchmark(samples, baseline, current, candidate, *, expected_hashes=None):
    """Refine copies of one baseline result; reject fallback or identical banks."""
    # Keep per-photo provenance identical to the established benchmark schema.
    # pylint: disable=duplicate-code
    results = []
    for sample in samples:
        image_bytes = _read_photo(sample)
        digest = hashlib.sha256(image_bytes).hexdigest()
        expected = (expected_hashes or {}).get(sample.image)
        if expected is not None and digest != expected:
            raise ValueError(f"Image {sample.image}: frozen input SHA256 mismatch.")
        row = {
            "image": sample.image,
            "sha256": digest,
            "item_id": sample.item_id,
            "split": sample.split,
            "true_category": sample.category,
            "true_item_type": sample.item_type,
        }
        # pylint: enable=duplicate-code
        if expected is not None:
            row["expected_sha256"] = expected
        row["baseline"] = _timed(
            baseline.classify, (image_bytes,), "baseline", sample.image
        )
        for name, policy in (("current", current), ("candidate", candidate)):
            row[name] = _timed(
                policy.refine,
                (image_bytes, deepcopy(row["baseline"]["output"])),
                name,
                sample.image,
            )
            row[name]["primary_text_bank"] = _primary_bank(
                row[name]["output"], name, sample.image
            )
            row[name]["with_shared_baseline_seconds"] = (
                row[name]["elapsed_seconds"] + row["baseline"]["elapsed_seconds"]
            )
        current_bank, candidate_bank = (
            row[name]["primary_text_bank"] for name in ("current", "candidate")
        )
        if current_bank is not None and (
            current_bank["id"] == candidate_bank["id"]
            or current_bank["sha256"] == candidate_bank["sha256"]
        ):
            raise ValueError(
                f"Image {sample.image}: current and candidate banks match."
            )
        results.append(row)
    return {"systems": dict(SYSTEMS), "summary": summarize(results), "results": results}


def _default_classifiers():
    # Optional weights are loaded only for an explicitly requested evaluation.
    # pylint: disable=import-outside-toplevel
    from ml.adjudication import CategoryAdjudicator
    from ml.classifier import ImageClassifier
    from ml.item_model import SiglipPredictor

    policies = []
    for enabled in (False, True):
        predictor = SiglipPredictor(
            use_container_prompts=enabled, use_organic_prompts=False
        )
        # Validate both primary banks and existing glass context before any photo.
        predictor._load()  # pylint: disable=protected-access
        predictor._load_context()  # pylint: disable=protected-access
        policy = CategoryAdjudicator(
            predictor, context_predictor=predictor.predict_context
        )
        if policy.context_predictor is None:
            raise ValueError("Glass context is disabled; unset ML_GLASS_CONTEXT=off.")
        policies.append(policy)
    return ImageClassifier(refiner=None), policies[0], policies[1]


def _check_destination(output, manifest, samples):
    target = output.resolve()
    if target == manifest.resolve() or any(target == sample.path for sample in samples):
        raise ValueError("Output must not overwrite the manifest or an input image.")
    if output.exists() or output.is_symlink():
        raise ValueError("Output already exists; choose a new report path.")


def _manifest_hashes(rows):
    """Accept optional frozen checksums without changing the shared sample schema."""
    expected = {}
    for row in rows:
        if "sha256" not in row:
            continue
        digest = row["sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"Image {row['image']}: invalid manifest SHA256.")
        expected[row["image"]] = digest
    return expected


def main(argv=None):
    """Create a new atomic report while preserving existing files and inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("manifest", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--split", choices=sorted(SPLITS), default="test")
    args = parser.parse_args(argv)
    try:
        manifest_bytes = args.manifest.read_bytes()
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        samples = load_manifest(args.manifest, args.split)
        expected_hashes = _manifest_hashes(json.loads(manifest_bytes))
        _check_destination(args.output, args.manifest, samples)
        report = run_benchmark(
            samples, *_default_classifiers(), expected_hashes=expected_hashes
        )
        if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != manifest_sha256:
            raise ValueError("Manifest changed during evaluation; no report written.")
        report.update(
            schema_version=1,
            manifest=str(args.manifest),
            manifest_sha256=manifest_sha256,
            split=args.split,
            timing_note=(
                "Baseline inference runs once per photo. Current/candidate elapsed "
                "seconds measure refinement only; with_shared_baseline_seconds adds "
                "that same baseline cost. Default refinement weights are preflighted; "
                "the baseline may load lazily. These are not deployment latency claims."
            ),
            metric_note=(
                "Correct means an accepted supported material matches the label. "
                "Unsupported acceptance is wrong; uncertainty is separate. Current "
                "original-bank provenance is null when the policy has no bank override."
            ),
        )
        _write_report(args.output, report)
    except (OSError, ValueError, RuntimeError, ImportError, TypeError) as exc:
        parser.exit(1, f"Material evaluation error: {exc}\n")
    print(f"Evaluated {report['summary']['total']} photos; wrote {args.output}.")


if __name__ == "__main__":
    main()
