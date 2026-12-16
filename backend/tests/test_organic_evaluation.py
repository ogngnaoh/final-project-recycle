"""Offline organic comparison tests; no new holdout or model inference."""

from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from evaluation import compare_glass, compare_organic
from evaluation.compare_items import load_manifest

IMAGE_BYTES = b"synthetic organic photo"
DIGEST = hashlib.sha256(IMAGE_BYTES).hexdigest()


def output(category=None, *, candidate=False):
    decision = {
        "status": "identified" if category else "fallback",
        "model": {},
        "views": [{"category": category}] * 2,
    }
    if candidate:
        bank = {
            "id": compare_organic.ORGANIC_BANK_ID,
            "templates": ["a photo of {}."],
            "sha256": "a" * 64,
        }
        decision["model"]["text_bank"] = deepcopy(bank)
        decision["text_bank"] = bank
    return {
        "status": "identified" if category else "uncertain",
        "category": category,
        "decision": decision,
    }


def row(truth, before, after, source="real_waste"):
    return {
        "true_category": truth,
        "source_group": source,
        "baseline": {"output": output()},
        "current": {"output": output(before)},
        "candidate": {"output": output(after, candidate=True)},
    }


def systems():
    return (
        SimpleNamespace(classify=Mock(return_value=output())),
        SimpleNamespace(refine=Mock(return_value=output())),
        SimpleNamespace(refine=Mock(return_value=output("organic", candidate=True))),
    )


@pytest.fixture
def manifest(tmp_path):
    (tmp_path / "photo.jpg").write_bytes(IMAGE_BYTES)
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            [
                {
                    "image": "photo.jpg",
                    "sha256": DIGEST,
                    "category": "organic",
                    "item_type": "food_scraps",
                    "item_id": "one",
                    "split": "test",
                    "source_group": "real_waste",
                }
            ]
        ),
        encoding="utf-8",
    )
    return path


def test_organic_metrics_and_domains_keep_false_acceptance_separate_from_uncertainty():
    rows = [
        row("organic", None, "organic"),
        row("organic", "plastic_other", None),
        row("organic", "organic", "paper", "controlled_fruit"),
        row("paper", "paper", "organic"),
        row("plastic_other", None, "organic"),
        row(None, None, "organic"),
    ]
    summary = compare_organic.summarize(rows)
    assert summary["organic_total"] == 3
    assert summary["candidate"]["organic_correct_accepted_count"] == 1
    assert summary["candidate"]["nonorganic_to_organic_count"] == 3
    assert summary["candidate"]["organic_to_nonorganic_count"] == 1
    assert summary["candidate"]["wrong_accepted_count"] == 4
    assert summary["candidate"]["uncertain_count"] == 1
    assert summary["current_to_candidate"]["uncertain_to_correct_count"] == 1
    assert summary["current_to_candidate"]["wrong_to_uncertain_count"] == 1
    assert summary["current_to_candidate"]["current_correct_lost_count"] == 2
    assert summary["by_source_group"]["real_waste"]["organic_total"] == 2
    assert summary["by_source_group"]["controlled_fruit"]["organic_total"] == 1
    assert (
        summary["by_true_category"]["paper"]["candidate"]["nonorganic_to_organic_count"]
        == 1
    )
    assert (
        summary["by_true_category"]["unsupported"]["candidate"][
            "nonorganic_to_organic_count"
        ]
        == 1
    )


def test_promotion_requires_real_waste_gain_not_just_controlled_fruit():
    rows = [row("organic", None, "organic", "controlled_fruit")]
    assessment = compare_organic._promotion_assessment(compare_organic.summarize(rows))
    assert assessment["checks"]["organic_overall_increased"]
    assert not assessment["checks"]["real_waste_organic_increased"]
    assert not assessment["holdout_counts_passed"]
    rows.append(row("organic", None, "organic"))
    assessment = compare_organic._promotion_assessment(compare_organic.summarize(rows))
    assert assessment["holdout_counts_passed"]
    assert assessment["development_passed"] is False
    assert assessment["eligible_for_promotion"] is False
    rows.append(row("paper", "paper", "organic"))
    assert not compare_organic._promotion_assessment(compare_organic.summarize(rows))[
        "holdout_counts_passed"
    ]


def test_empty_summary_does_not_claim_promotion():
    summary = compare_organic.summarize([])
    assert summary["total"] == 0
    assert summary["organic_total"] == 0
    assert summary["by_source_group"] == {}
    assert not compare_organic._promotion_assessment(summary)["eligible_for_promotion"]


def test_runner_reuses_one_baseline_and_retains_hashes_timings_banks_and_source(
    manifest,
):
    models = systems()
    report = compare_organic.run_benchmark(
        load_manifest(manifest),
        *models,
        expected_hashes={"photo.jpg": DIGEST},
        source_groups={"photo.jpg": "real_waste"},
    )
    result = report["results"][0]
    models[0].classify.assert_called_once_with(IMAGE_BYTES)
    for policy in models[1:]:
        policy.refine.assert_called_once_with(
            IMAGE_BYTES, models[0].classify.return_value
        )
    assert result["sha256"] == result["expected_sha256"] == DIGEST
    assert result["source_group"] == "real_waste"
    assert (
        result["candidate"]["primary_text_bank"]["id"]
        == compare_organic.ORGANIC_BANK_ID
    )
    assert result["candidate"]["elapsed_seconds"] >= 0
    assert set(report["systems"]) == {"baseline", "current", "candidate"}
    assert report["promotion_assessment"]["holdout_counts_passed"]
    assert report["promotion_assessment"]["development_passed"] is False
    assert report["promotion_assessment"]["eligible_for_promotion"] is False
    assert "real_waste" in " ".join(report["promotion_criteria"]["required"])


@pytest.mark.parametrize(
    "hashes",
    [None, {}, {"photo.jpg": None}, {"photo.jpg": "invalid"}, {"photo.jpg": "0" * 64}],
)
def test_missing_invalid_or_mismatched_sha_prevents_classification(manifest, hashes):
    models = systems()
    with pytest.raises(ValueError, match="SHA256"):
        compare_organic.run_benchmark(
            load_manifest(manifest), *models, expected_hashes=hashes
        )
    models[0].classify.assert_not_called()
    for policy in models[1:]:
        policy.refine.assert_not_called()


@pytest.mark.parametrize("which", [1, 2])
def test_unavailable_bank_aborts_comparison(manifest, which):
    models = systems()
    models[which].refine.return_value["decision"]["status"] = "unavailable"
    with pytest.raises(ValueError, match="unavailable"):
        compare_organic.run_benchmark(
            load_manifest(manifest), *models, expected_hashes={"photo.jpg": DIGEST}
        )


@pytest.mark.parametrize("which", [1, 2])
def test_wrong_bank_selection_cannot_be_reported_as_organic_comparison(manifest, which):
    models = systems()
    if which == 1:
        models[1].refine.return_value = output("paper", candidate=True)
    decision = models[which].refine.return_value["decision"]
    decision["text_bank"]["id"] = "unexpected-bank"
    decision["model"]["text_bank"]["id"] = "unexpected-bank"
    decision["text_bank"]["sha256"] = "b" * 64
    decision["model"]["text_bank"]["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="organic bank|original bank"):
        compare_organic.run_benchmark(
            load_manifest(manifest), *models, expected_hashes={"photo.jpg": DIGEST}
        )


@pytest.mark.parametrize("environment", ["on", "off"])
def test_factory_pins_organic_flags_disables_container_and_preflights_context(
    monkeypatch, environment
):
    from ml import adjudication, classifier, item_model

    monkeypatch.setenv("ML_ORGANIC_PROMPTS", environment)
    monkeypatch.setenv("ML_CONTAINER_PROMPTS", "on")
    encoders = [
        Mock(text_bank=None),
        Mock(text_bank={"id": compare_organic.ORGANIC_BANK_ID}),
    ]
    predictors = Mock(side_effect=encoders)
    policies = [
        SimpleNamespace(context_predictor=encoder.predict_context)
        for encoder in encoders
    ]
    policy_factory = Mock(side_effect=policies)
    image_factory = Mock(return_value="baseline")
    monkeypatch.setattr(item_model, "SiglipPredictor", predictors)
    monkeypatch.setattr(adjudication, "CategoryAdjudicator", policy_factory)
    monkeypatch.setattr(classifier, "ImageClassifier", image_factory)

    assert compare_organic._default_classifiers() == ("baseline", *policies)
    assert predictors.call_args_list == [
        call(use_organic_prompts=False, use_container_prompts=False),
        call(use_organic_prompts=True, use_container_prompts=False),
    ]
    for encoder in encoders:
        encoder._load.assert_called_once_with()
        encoder._load_context.assert_called_once_with()
    assert policy_factory.call_args_list == [
        call(encoder, context_predictor=encoder.predict_context) for encoder in encoders
    ]
    image_factory.assert_called_once_with(refiner=None)


def test_factory_stops_when_glass_context_is_disabled(monkeypatch):
    from ml import adjudication, item_model

    monkeypatch.setattr(
        item_model, "SiglipPredictor", Mock(return_value=Mock(text_bank=None))
    )
    monkeypatch.setattr(
        adjudication,
        "CategoryAdjudicator",
        Mock(return_value=SimpleNamespace(context_predictor=None)),
    )
    with pytest.raises(ValueError, match="Glass context is disabled"):
        compare_organic._default_classifiers()


@pytest.mark.parametrize("enabled", [False, True])
def test_factory_rejects_unexpected_selected_bank_before_inference(
    monkeypatch, enabled
):
    from ml import adjudication, item_model

    encoders = [
        Mock(text_bank=None),
        Mock(text_bank={"id": compare_organic.ORGANIC_BANK_ID}),
    ]
    encoders[int(enabled)].text_bank = {"id": "unexpected-bank"}
    monkeypatch.setattr(item_model, "SiglipPredictor", Mock(side_effect=encoders))
    monkeypatch.setattr(
        adjudication,
        "CategoryAdjudicator",
        Mock(return_value=SimpleNamespace(context_predictor=Mock())),
    )

    with pytest.raises(ValueError, match="original bank|not selected"):
        compare_organic._default_classifiers()

    for encoder in encoders:
        encoder.predict.assert_not_called()


def test_context_preflight_failure_stops_before_baseline_is_constructed(monkeypatch):
    from ml import classifier, item_model

    encoder = Mock(text_bank=None)
    encoder._load_context.side_effect = RuntimeError("context bank unavailable")
    monkeypatch.setattr(item_model, "SiglipPredictor", Mock(return_value=encoder))
    baseline = Mock()
    monkeypatch.setattr(classifier, "ImageClassifier", baseline)

    with pytest.raises(RuntimeError, match="context bank unavailable"):
        compare_organic._default_classifiers()

    baseline.assert_not_called()
    encoder.predict.assert_not_called()


def test_cli_records_manifest_and_source_metadata(manifest, monkeypatch):
    before = manifest.read_bytes()
    report_path = manifest.parent / "report.json"
    monkeypatch.setattr(compare_organic, "_default_classifiers", systems)
    compare_organic.main(["--manifest", str(manifest), "--output", str(report_path)])
    report = json.loads(report_path.read_text())
    assert report["manifest_sha256"] == hashlib.sha256(before).hexdigest()
    assert report["results"][0]["source_group"] == "real_waste"
    assert report["results"][0]["expected_sha256"] == DIGEST
    assert manifest.read_bytes() == before


@pytest.mark.parametrize(
    "field,value", [("sha256", None), ("source_group", ""), ("source_group", 42)]
)
def test_cli_rejects_missing_freeze_or_invalid_group_before_model_loading(
    manifest, monkeypatch, field, value
):
    rows = json.loads(manifest.read_text())
    if field == "sha256":
        rows[0].pop(field)
    else:
        rows[0][field] = value
    manifest.write_text(json.dumps(rows))
    factory = Mock()
    monkeypatch.setattr(compare_organic, "_default_classifiers", factory)
    with pytest.raises(SystemExit):
        compare_organic.main(
            [
                "--manifest",
                str(manifest),
                "--output",
                str(manifest.parent / "report.json"),
            ]
        )
    factory.assert_not_called()


def test_unlabeled_source_remains_explicitly_unspecified(manifest):
    report = compare_organic.run_benchmark(
        load_manifest(manifest), *systems(), expected_hashes={"photo.jpg": DIGEST}
    )
    assert report["results"][0]["source_group"] == "unspecified"
    assert "unspecified" in report["summary"]["by_source_group"]
    assert not report["promotion_assessment"]["eligible_for_promotion"]


@pytest.mark.parametrize("target", ["manifest.json", "photo.jpg", "report.json"])
def test_existing_files_are_never_overwritten(manifest, monkeypatch, target):
    path = manifest.parent / target
    if not path.exists():
        path.write_text("existing data")
    before = path.read_bytes()
    factory = Mock()
    monkeypatch.setattr(compare_organic, "_default_classifiers", factory)
    with pytest.raises(SystemExit):
        compare_organic.main(["--manifest", str(manifest), "--output", str(path)])
    assert path.read_bytes() == before
    factory.assert_not_called()


def test_atomic_report_race_preserves_existing_writer(manifest, monkeypatch):
    path = manifest.parent / "report.json"
    monkeypatch.setattr(compare_organic, "_default_classifiers", systems)

    def race(_temporary, target):
        target.write_text("another evaluation")
        raise FileExistsError("destination appeared")

    monkeypatch.setattr(compare_glass.os, "link", race)
    with pytest.raises(SystemExit):
        compare_organic.main(["--manifest", str(manifest), "--output", str(path)])
    assert path.read_text() == "another evaluation"
    assert not list(manifest.parent.glob("*.part"))


def test_frozen_photo_change_leaves_no_report(manifest, monkeypatch):
    path = manifest.parent / "report.json"
    (manifest.parent / "photo.jpg").write_bytes(b"changed photo")
    models = systems()
    monkeypatch.setattr(compare_organic, "_default_classifiers", lambda: models)
    with pytest.raises(SystemExit):
        compare_organic.main(["--manifest", str(manifest), "--output", str(path)])
    models[0].classify.assert_not_called()
    assert not path.exists()
