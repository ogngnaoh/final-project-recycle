"""Evaluate one frozen organic prompt candidate without changing other policies.

Run from backend with ``python -m evaluation.compare_organic --manifest photos.json
--output results.json``. Each selected image requires a frozen SHA256. An optional
``source_group`` field separates real waste, controlled fruit, and other sources.
"""

import argparse
import hashlib
import json
from pathlib import Path

from evaluation import compare_materials
from evaluation.compare_glass import _write_report
from evaluation.compare_items import SPLITS, load_manifest
from evaluation.compare_materials import _check_destination, _manifest_hashes

ORGANIC_BANK_ID = "siglip_broad_organic_v1"
DEVELOPMENT_PASSED = False
SYSTEMS = {
    "baseline": "Original MobileNet/iAny, evaluated once with refiner=None.",
    "current": "Original item prompts with glass context; container/organic banks off.",
    "candidate": "Organic prompt bank on, container bank off, glass context retained.",
}
PROMOTION_CRITERIA = {
    "precondition": (
        "Freeze the candidate and input manifest before holdout inference; "
        "never tune from these results."
    ),
    "required": [
        "Pass the frozen development comparison before considering promotion.",
        "Strictly more correct organic acceptances overall.",
        "Strictly more correct organic acceptances in real_waste.",
        "No additional total wrong acceptances.",
        "No additional nonorganic-to-organic false acceptances.",
        "No lost currently correct acceptances.",
    ],
    "development_result": (
        "Not passed: the frozen 122-photo development comparison produced no gain; "
        "this candidate remains opt-in experimental even if public holdout counts improve."
    ),
    "scope": (
        "A small sample does not establish general accuracy. "
        "Controlled-fruit-only gains remain opt-in experimental."
    ),
}


def _organic_counts(results, name):
    counts = {
        "organic_correct_accepted_count": 0,
        "nonorganic_to_organic_count": 0,
        "organic_to_nonorganic_count": 0,
    }
    for row in results:
        output = row[name]["output"]
        if output["status"] != "identified":
            continue
        truth_is_organic = row["true_category"] == "organic"
        accepts_organic = output["category"] == "organic"
        counts["organic_correct_accepted_count"] += truth_is_organic and accepts_organic
        counts["nonorganic_to_organic_count"] += (
            not truth_is_organic and accepts_organic
        )
        counts["organic_to_nonorganic_count"] += (
            truth_is_organic and not accepts_organic
        )
    return counts


def _summary(results):
    summary = compare_materials.summarize(results)
    summary["organic_total"] = sum(row["true_category"] == "organic" for row in results)
    for name in SYSTEMS:
        summary[name].update(_organic_counts(results, name))
    for category, group in summary["by_true_category"].items():
        subset = [
            row
            for row in results
            if (row["true_category"] or "unsupported") == category
        ]
        for name in SYSTEMS:
            group[name].update(_organic_counts(subset, name))
    return summary


def summarize(results):
    """Separate automatic organic gains, false acceptances, and source domains."""
    summary = _summary(results)
    groups = sorted({row.get("source_group", "unspecified") for row in results})
    summary["by_source_group"] = {
        group: _summary(
            [row for row in results if row.get("source_group", "unspecified") == group]
        )
        for group in groups
    }
    return summary


def _promotion_assessment(summary):
    current, candidate = summary["current"], summary["candidate"]
    real_waste = summary["by_source_group"].get("real_waste")
    checks = {
        "organic_overall_increased": candidate["organic_correct_accepted_count"]
        > current["organic_correct_accepted_count"],
        "real_waste_organic_increased": real_waste is not None
        and real_waste["candidate"]["organic_correct_accepted_count"]
        > real_waste["current"]["organic_correct_accepted_count"],
        "wrong_acceptances_not_increased": candidate["wrong_accepted_count"]
        <= current["wrong_accepted_count"],
        "organic_false_acceptances_not_increased": candidate[
            "nonorganic_to_organic_count"
        ]
        <= current["nonorganic_to_organic_count"],
        "no_current_correct_lost": summary["current_to_candidate"][
            "current_correct_lost_count"
        ]
        == 0,
    }
    holdout_passed = all(checks.values())
    return {
        "checks": checks,
        "development_passed": DEVELOPMENT_PASSED,
        "holdout_counts_passed": holdout_passed,
        "eligible_for_promotion": DEVELOPMENT_PASSED and holdout_passed,
    }


def _require_frozen_hashes(samples, expected_hashes):
    if not isinstance(expected_hashes, dict):
        raise ValueError("Every selected image requires a frozen SHA256.")
    rows = []
    for sample in samples:
        if sample.image not in expected_hashes:
            raise ValueError(f"Image {sample.image}: missing frozen SHA256.")
        rows.append({"image": sample.image, "sha256": expected_hashes[sample.image]})
    return _manifest_hashes(rows)


def _source_groups(rows):
    groups = {}
    for row in rows:
        group = row.get("source_group", "unspecified")
        if not isinstance(group, str) or not group.strip():
            raise ValueError(
                f"Image {row['image']}: source_group must be non-empty text."
            )
        groups[row["image"]] = group.strip()
    return groups


def run_benchmark(  # pylint: disable=too-many-arguments
    samples, baseline, current, candidate, *, expected_hashes, source_groups=None
):
    """Reuse exact-byte checks and shared baseline inference from the frozen tool."""
    samples = list(samples)
    hashes = _require_frozen_hashes(samples, expected_hashes)
    groups = _source_groups(
        [
            {
                "image": sample.image,
                "source_group": (source_groups or {}).get(sample.image, "unspecified"),
            }
            for sample in samples
        ]
    )
    report = compare_materials.run_benchmark(
        samples, baseline, current, candidate, expected_hashes=hashes
    )
    for row in report["results"]:
        if row["candidate"]["primary_text_bank"]["id"] != ORGANIC_BANK_ID:
            raise ValueError(
                f"Image {row['image']}: candidate is not the organic bank."
            )
        if row["current"]["primary_text_bank"] is not None:
            raise ValueError(
                f"Image {row['image']}: current must use the original bank."
            )
        row["source_group"] = groups[row["image"]]
    summary = summarize(report["results"])
    report.update(
        systems=dict(SYSTEMS),
        summary=summary,
        promotion_criteria=PROMOTION_CRITERIA,
        promotion_assessment=_promotion_assessment(summary),
    )
    return report


def _default_classifiers():
    # Explicit flags isolate this candidate from ambient opt-in experiments.
    # pylint: disable=import-outside-toplevel
    from ml.adjudication import CategoryAdjudicator
    from ml.classifier import ImageClassifier
    from ml.item_model import SiglipPredictor

    policies = []
    for enabled in (False, True):
        predictor = SiglipPredictor(
            use_organic_prompts=enabled, use_container_prompts=False
        )
        # Both selected bank and existing context must pass the pinned loader.
        predictor._load()  # pylint: disable=protected-access
        predictor._load_context()  # pylint: disable=protected-access
        selected_bank = predictor.text_bank
        if enabled:
            if (
                not isinstance(selected_bank, dict)
                or selected_bank.get("id") != ORGANIC_BANK_ID
            ):
                raise ValueError("Organic candidate bank was not selected.")
        elif selected_bank is not None:
            raise ValueError("Current comparison must use the original bank.")
        # Retain the frozen comparator's explicit glass-context construction.
        # pylint: disable=duplicate-code
        policy = CategoryAdjudicator(
            predictor, context_predictor=predictor.predict_context
        )
        if policy.context_predictor is None:
            raise ValueError("Glass context is disabled; unset ML_GLASS_CONTEXT=off.")
        policies.append(policy)
    return ImageClassifier(refiner=None), policies[0], policies[1]
    # pylint: enable=duplicate-code


def main(argv=None):
    """Require immutable input identity and install a new report atomically."""
    # Retain the established manifest/output/split command-line contract.
    # pylint: disable=duplicate-code
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("manifest", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--split", choices=sorted(SPLITS), default="test")
    args = parser.parse_args(argv)
    # pylint: enable=duplicate-code
    try:
        before = args.manifest.read_bytes()
        samples = load_manifest(args.manifest, args.split)
        rows = json.loads(before)
        hashes = _require_frozen_hashes(samples, _manifest_hashes(rows))
        groups = _source_groups(rows)
        _check_destination(args.output, args.manifest, samples)
        report = run_benchmark(
            samples,
            *_default_classifiers(),
            expected_hashes=hashes,
            source_groups=groups,
        )
        if args.manifest.read_bytes() != before:
            raise ValueError("Manifest changed during evaluation; no report written.")
        report.update(
            schema_version=1,
            manifest=str(args.manifest),
            manifest_sha256=hashlib.sha256(before).hexdigest(),
            split=args.split,
            timing_note=(
                "Baseline runs once per photo. Current/candidate elapsed_seconds are "
                "refinement only; with_shared_baseline_seconds adds the same baseline "
                "cost. Refinement banks are preflighted, baseline can load lazily."
            ),
            metric_note=(
                "Uncertainty is separate from accepted errors. Nonorganic-to-organic "
                "includes unsupported inputs. Source groups and true categories are "
                "reported separately; controlled fruit is not real-waste validation. "
                "Organic material labels do not establish compost eligibility."
            ),
        )
        _write_report(args.output, report)
    except (OSError, ValueError, RuntimeError, ImportError, TypeError) as exc:
        parser.exit(1, f"Organic evaluation error: {exc}\n")
    print(f"Evaluated {report['summary']['total']} photos; wrote {args.output}.")


if __name__ == "__main__":
    main()
