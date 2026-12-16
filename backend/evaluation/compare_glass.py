"""Compare MobileNet, the primary two-view policy, and contextual glass recovery.

Run from backend: ``python -m evaluation.compare_glass --manifest photos.json
--output results.json``. Uses local weights without downloading or tuning them.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

from evaluation.compare_items import (
    SPLITS,
    SUPPORTED_CATEGORIES,
    _read_photo,
    load_manifest,
)

SYSTEMS = {
    "baseline": "Original MobileNet/iAny only: ImageClassifier(refiner=None).",
    "primary": (
        "Current two-view CategoryAdjudicator(enable_glass_context=False); "
        "this is not the original MobileNet baseline."
    ),
    "enhanced": "CategoryAdjudicator() with the contextual glass recovery candidate.",
}


def context_eligible(primary):
    """Use the unrecovered primary result, never the enhanced replacement views."""
    views = primary.get("decision", {}).get("views", [])
    return (
        primary.get("status") == "uncertain"
        and isinstance(views, list)
        and len(views) == 2
        and all(
            isinstance(view, dict) and view.get("category") == "glass" for view in views
        )
    )


def _validate_output(output, name, image):
    if not isinstance(output, dict) or output.get("status") not in {
        "identified",
        "uncertain",
    }:
        raise ValueError(f"Image {image}: invalid {name} status.")
    if (
        output["status"] == "identified"
        and output.get("category") not in SUPPORTED_CATEGORIES
    ):
        raise ValueError(f"Image {image}: invalid {name} accepted category.")
    if name == "baseline":
        return
    decision = output.get("decision")
    refinement = output.get("refinement", {})
    if not isinstance(decision, dict) or not isinstance(refinement, dict):
        raise ValueError(f"Image {image}: missing or invalid {name} decision.")
    if (
        decision.get("status") == "unavailable"
        or refinement.get("status") == "unavailable"
    ):
        raise ValueError(f"Image {image}: {name} primary model unavailable.")
    context = decision.get("contextual_glass", {})
    if not isinstance(context, dict):
        raise ValueError(f"Image {image}: invalid {name} contextual glass metadata.")
    saved_primary = context.get("primary_decision", {})
    if (
        not isinstance(saved_primary, dict)
        or saved_primary.get("status") == "unavailable"
    ):
        raise ValueError(
            f"Image {image}: {name} saved primary decision unavailable or invalid."
        )


def _valid_bank(bank):
    if not isinstance(bank, dict):
        return False
    identifier, templates, checksum = (
        bank.get("id"),
        bank.get("templates"),
        bank.get("sha256"),
    )
    return (
        isinstance(identifier, str)
        and bool(identifier)
        and isinstance(templates, (list, tuple))
        and bool(templates)
        and all(isinstance(template, str) and template for template in templates)
        and isinstance(checksum, str)
        and len(checksum) == 64
        and all(character in "0123456789abcdef" for character in checksum)
    )


def _validate_context(primary, enhanced, image):
    eligible = context_eligible(primary)
    decision = enhanced["decision"]
    context = decision.get("contextual_glass")
    if not eligible:
        if context is not None:
            raise ValueError(
                f"Image {image}: contextual glass ran on an ineligible primary result."
            )
        return
    if not isinstance(context, dict):
        raise ValueError(
            f"Image {image}: eligible result is missing contextual glass evidence."
        )
    status = context.get("status")
    if status == "unavailable":
        raise ValueError(f"Image {image}: eligible contextual glass model unavailable.")
    if status not in {"accepted", "rejected"}:
        raise ValueError(f"Image {image}: invalid contextual glass status.")
    if (
        not _valid_bank(context.get("bank"))
        or not isinstance(context.get("primary_decision"), dict)
        or not context["primary_decision"]
        or not isinstance(context.get("views"), list)
        or len(context["views"]) != 2
    ):
        raise ValueError(f"Image {image}: incomplete contextual glass provenance.")
    accepted = (
        enhanced["status"] == "identified" and enhanced.get("category") == "glass"
    )
    if status == "accepted" and (
        not accepted or decision.get("reason") != "contextual_glass_recovered"
    ):
        raise ValueError(f"Image {image}: inconsistent contextual glass recovery.")
    if status == "rejected" and enhanced["status"] != "uncertain":
        raise ValueError(f"Image {image}: rejected context must preserve uncertainty.")


def _system_metrics(results, name):
    counts = {
        "correct_accepted_count": 0,
        "wrong_accepted_count": 0,
        "uncertain_count": 0,
        "glass_correct_accepted_count": 0,
        "non_glass_to_glass_count": 0,
        "plastic_to_glass_count": 0,
        "unsupported_correctly_uncertain_count": 0,
    }
    for row in results:
        truth = row["true_category"]
        output = row[name]["output"]
        if output["status"] == "uncertain":
            counts["uncertain_count"] += 1
            counts["unsupported_correctly_uncertain_count"] += truth is None
            continue
        category = output.get("category")
        correct = truth is not None and category == truth
        counts["correct_accepted_count"] += correct
        counts["wrong_accepted_count"] += not correct
        if category == "glass":
            counts["glass_correct_accepted_count"] += truth == "glass"
            counts["non_glass_to_glass_count"] += truth != "glass"
            counts["plastic_to_glass_count"] += truth in {
                "plastic_bottle",
                "plastic_other",
            }
    return counts


def summarize(results):
    """Report accepted errors separately from abstentions and recovery coverage."""
    summary = {
        "total": len(results),
        "supported_total": sum(row["true_category"] is not None for row in results),
        "glass_total": sum(row["true_category"] == "glass" for row in results),
        "plastic_total": sum(
            row["true_category"] in {"plastic_bottle", "plastic_other"}
            for row in results
        ),
        **{name: _system_metrics(results, name) for name in SYSTEMS},
    }
    summary["unsupported_total"] = summary["total"] - summary["supported_total"]
    context = {
        "eligible_count": 0,
        "eligible_glass_count": 0,
        "recovery_count": 0,
        "correct_recovery_count": 0,
        "wrong_recovery_count": 0,
        "rejected_count": 0,
    }
    for row in results:
        if not context_eligible(row["primary"]["output"]):
            continue
        context["eligible_count"] += 1
        context["eligible_glass_count"] += row["true_category"] == "glass"
        detail = row["enhanced"]["output"]["decision"]["contextual_glass"]
        if detail["status"] == "accepted":
            context["recovery_count"] += 1
            context["correct_recovery_count"] += row["true_category"] == "glass"
            context["wrong_recovery_count"] += row["true_category"] != "glass"
        elif detail["status"] == "rejected":
            context["rejected_count"] += 1
    context["recovery_accuracy"] = (
        context["correct_recovery_count"] / context["recovery_count"]
        if context["recovery_count"]
        else None
    )
    summary["contextual_glass"] = context
    return summary


def _classify(classifier, image_bytes, name, image):
    start = perf_counter()
    try:
        output = classifier.classify(image_bytes)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Image {image}, {name} classification failed: {exc}") from exc
    elapsed = perf_counter() - start
    _validate_output(output, name, image)
    return {"output": output, "elapsed_seconds": elapsed}


def run_benchmark(samples, baseline, primary, enhanced):
    """Keep all three complete outputs; fail rather than omit unavailable models."""
    results = []
    classifiers = {"baseline": baseline, "primary": primary, "enhanced": enhanced}
    # Keep sample provenance consistent with the two-system benchmark format.
    # pylint: disable=duplicate-code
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
        for name, classifier in classifiers.items():
            row[name] = _classify(classifier, image_bytes, name, sample.image)
        _validate_context(
            row["primary"]["output"], row["enhanced"]["output"], sample.image
        )
        row["glass_context_eligible"] = context_eligible(row["primary"]["output"])
        results.append(row)
    # pylint: enable=duplicate-code
    return {"systems": dict(SYSTEMS), "summary": summarize(results), "results": results}


def _default_classifiers():
    # Delay ML imports so manifest validation and injected tests need no weights.
    # pylint: disable=import-outside-toplevel
    from ml.classifier import ImageClassifier
    from ml.adjudication import CategoryAdjudicator
    from ml.item_model import SiglipPredictor

    primary = SiglipPredictor(use_organic_prompts=False, use_container_prompts=False)
    enhanced = SiglipPredictor(use_organic_prompts=False, use_container_prompts=False)
    return (
        ImageClassifier(refiner=None),
        ImageClassifier(
            refiner=CategoryAdjudicator(primary, enable_glass_context=False)
        ),
        ImageClassifier(
            refiner=CategoryAdjudicator(
                enhanced, context_predictor=enhanced.predict_context
            )
        ),
    )


def _write_report(path, report):
    contents = json.dumps(report, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".glass-report-",
            suffix=".part",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


# The common manifest CLI deliberately retains the established flag names and
# report metadata; its model construction and output protections differ.
# pylint: disable=duplicate-code
def main(argv=None):
    """Evaluate one frozen split and create a new report without replacing data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=sorted(SPLITS), default="test")
    args = parser.parse_args(argv)
    try:
        samples = load_manifest(args.manifest, args.split)
        output_path = args.output.resolve()
        if output_path == args.manifest.resolve() or any(
            output_path == row.path for row in samples
        ):
            raise ValueError(
                "Output must not overwrite the manifest or an input image."
            )
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("Output already exists; choose a new report path.")
        report = run_benchmark(samples, *_default_classifiers())
        report.update(
            {
                "schema_version": 1,
                "manifest": str(args.manifest),
                "manifest_sha256": hashlib.sha256(
                    args.manifest.read_bytes()
                ).hexdigest(),
                "split": args.split,
                "timing_note": (
                    "Sequential wall-clock seconds in baseline/primary/enhanced order, "
                    "including lazy model loading; not warmed-up latency measurements."
                ),
                "metric_note": (
                    "Correct accepted means identified with a supported matching material. "
                    "Unsupported acceptance is wrong; uncertainty is counted separately. "
                    "Glass recovery eligibility comes from the independent primary run."
                ),
            }
        )
        _write_report(args.output, report)
    except (OSError, ValueError, RuntimeError, ImportError, TypeError) as exc:
        parser.exit(1, f"Glass evaluation error: {exc}\n")
    print(
        f"Evaluated {report['summary']['total']} photos across three systems; wrote {args.output}."
    )


if __name__ == "__main__":
    main()
