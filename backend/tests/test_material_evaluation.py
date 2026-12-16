"""Synthetic offline container-policy comparisons; never infer held-out photos."""

from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from evaluation import compare_glass, compare_materials
from evaluation.compare_items import load_manifest


def bank(identifier="candidate", checksum="a"):
    return {"id": identifier, "templates": ["a photo of {}."], "sha256": checksum * 64}


def prediction(category=None, *, text_bank=None):
    decision = {
        "status": "identified" if category else "fallback",
        "model": {},
        "views": [{"category": category}, {"category": category}],
    }
    if text_bank is not None:
        decision.update(text_bank=deepcopy(text_bank))
        decision["model"]["text_bank"] = deepcopy(text_bank)
    return {
        "status": "identified" if category else "uncertain",
        "category": category,
        "decision": decision,
    }


def row(truth, current, candidate, baseline=None):
    return {
        "true_category": truth,
        "baseline": {"output": baseline or prediction()},
        "current": {"output": current},
        "candidate": {"output": candidate},
    }


def systems(current=None, candidate=None):
    return (
        SimpleNamespace(classify=Mock(return_value=prediction("plastic_bottle"))),
        SimpleNamespace(refine=Mock(return_value=current or prediction("metal"))),
        SimpleNamespace(
            refine=Mock(return_value=candidate or prediction("metal", text_bank=bank()))
        ),
    )


@pytest.fixture
def manifest(tmp_path):
    (tmp_path / "photo.jpg").write_bytes(b"synthetic material photo")
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            [
                dict(
                    image="photo.jpg",
                    category="metal",
                    item_type="beverage_can",
                    item_id="one",
                    split="test",
                )
            ]
        ),
        encoding="utf-8",
    )
    return path


def test_metrics_separate_recovery_correction_abstention_and_new_errors():
    rows = [
        row("metal", prediction(), prediction("metal")),
        row("plastic_bottle", prediction("metal"), prediction("plastic_bottle")),
        row("metal", prediction("plastic_other"), prediction()),
        row("plastic_other", prediction("plastic_other"), prediction("metal")),
        row("metal", prediction("metal"), prediction()),
        row("paper", prediction(), prediction("metal")),
        row(None, prediction(), prediction()),
    ]
    result = compare_materials.summarize(rows)
    assert result["total"] == 7
    assert result["unsupported_total"] == 1
    assert result["current"]["correct_accepted_count"] == 2
    assert result["current"]["wrong_accepted_count"] == 2
    assert result["current"]["uncertain_count"] == 3
    assert result["candidate"]["correct_accepted_count"] == 2
    assert result["candidate"]["wrong_accepted_count"] == 2
    assert result["candidate"]["uncertain_count"] == 3
    assert result["current"]["plastic_to_metal_count"] == 1
    assert result["current"]["metal_to_plastic_count"] == 1
    assert result["candidate"]["plastic_to_metal_count"] == 1
    assert result["candidate"]["metal_to_plastic_count"] == 0
    assert result["current_to_candidate"] == {
        "current_correct_lost_count": 2,
        "correct_to_uncertain_count": 1,
        "correct_to_wrong_count": 1,
        "uncertain_to_correct_count": 1,
        "uncertain_to_wrong_count": 1,
        "wrong_to_correct_count": 1,
        "wrong_to_uncertain_count": 1,
    }
    assert result["by_true_category"]["metal"]["total"] == 3
    assert (
        result["by_true_category"]["unsupported"]["candidate"][
            "unsupported_correctly_uncertain_count"
        ]
        == 1
    )
    assert compare_materials.summarize([])["total"] == 0


def test_unsupported_acceptance_is_wrong_and_not_a_material_recovery():
    summary = compare_materials.summarize(
        [row(None, prediction(), prediction("metal"))]
    )
    assert summary["candidate"]["wrong_accepted_count"] == 1
    assert summary["candidate"]["correct_accepted_count"] == 0
    assert summary["current_to_candidate"]["uncertain_to_correct_count"] == 0
    assert summary["current_to_candidate"]["uncertain_to_wrong_count"] == 1


def test_shared_baseline_hash_times_and_output_are_preserved(manifest):
    baseline, current, candidate = systems()
    report = compare_materials.run_benchmark(
        load_manifest(manifest), baseline, current, candidate
    )
    result = report["results"][0]
    baseline.classify.assert_called_once_with(b"synthetic material photo")
    for policy in (current, candidate):
        policy.refine.assert_called_once_with(
            b"synthetic material photo", baseline.classify.return_value
        )
    assert current.refine.call_args.args[1] is not candidate.refine.call_args.args[1]
    assert result["sha256"] == hashlib.sha256(b"synthetic material photo").hexdigest()
    assert result["current"]["primary_text_bank"] is None
    assert result["candidate"]["primary_text_bank"] == bank()
    assert result["true_item_type"] == "beverage_can"
    for name in ("current", "candidate"):
        assert result[name]["with_shared_baseline_seconds"] == (
            result[name]["elapsed_seconds"] + result["baseline"]["elapsed_seconds"]
        )
    json.dumps(report, allow_nan=False)


def test_mutating_one_policy_input_does_not_change_shared_baseline_or_other_policy(
    manifest,
):
    baseline, current, candidate = systems()

    def mutate(_image, base):
        base["category"] = "paper"
        base["decision"]["model"]["mutation"] = True
        return prediction("metal")

    current.refine.side_effect = mutate
    report = compare_materials.run_benchmark(
        load_manifest(manifest), baseline, current, candidate
    )
    assert report["results"][0]["baseline"]["output"] == baseline.classify.return_value
    assert candidate.refine.call_args.args[1] == baseline.classify.return_value


@pytest.mark.parametrize(
    "name,field",
    [
        ("current", "decision"),
        ("current", "refinement"),
        ("candidate", "decision"),
        ("candidate", "refinement"),
    ],
)
def test_unavailable_bank_aborts_instead_of_counting_baseline_fallback(
    manifest, name, field
):
    models = systems()
    policy = models[1 if name == "current" else 2]
    policy.refine.return_value[field] = {"status": "unavailable"}
    with pytest.raises(ValueError, match="primary model unavailable"):
        compare_materials.run_benchmark(load_manifest(manifest), *models)


@pytest.mark.parametrize(
    "damage", ["missing", "invalid_sha", "inconsistent", "missing_views"]
)
def test_candidate_requires_actual_valid_bank_and_complete_evidence(manifest, damage):
    models = systems()
    decision = models[2].refine.return_value["decision"]
    if damage == "missing":
        decision["model"].pop("text_bank")
        decision.pop("text_bank")
    elif damage == "invalid_sha":
        decision["model"]["text_bank"]["sha256"] = "invalid"
    elif damage == "inconsistent":
        decision["text_bank"] = bank("other", "b")
    else:
        decision["views"] = []
    with pytest.raises(ValueError, match="bank metadata|primary evidence"):
        compare_materials.run_benchmark(load_manifest(manifest), *models)


@pytest.mark.parametrize("same", ["id", "sha256"])
def test_candidate_and_current_must_use_distinct_banks(manifest, same):
    current_bank = bank("old", "b")
    current_bank[same] = bank()[same]
    models = systems(current=prediction("metal", text_bank=current_bank))
    with pytest.raises(ValueError, match="banks match"):
        compare_materials.run_benchmark(load_manifest(manifest), *models)


def contextual_output(*, available=True):
    primary = prediction(text_bank=bank())
    primary["decision"]["views"] = [{"category": "glass"}] * 2
    result = prediction("glass", text_bank=bank("context", "c"))
    result["decision"]["reason"] = "contextual_glass_recovered"
    result["decision"]["contextual_glass"] = {
        "status": "accepted" if available else "unavailable",
        "bank": bank("context", "c"),
        "primary_decision": primary["decision"],
        "views": [{"category": "glass"}] * 2,
    }
    return result


def test_contextual_recovery_keeps_original_container_bank_provenance(manifest):
    models = systems(candidate=contextual_output())
    result = compare_materials.run_benchmark(load_manifest(manifest), *models)[
        "results"
    ][0]
    assert result["candidate"]["primary_text_bank"] == bank()
    assert result["candidate"]["output"]["decision"]["text_bank"] == bank(
        "context", "c"
    )


@pytest.mark.parametrize(
    "damage", ["unavailable", "missing_context", "missing_original_bank"]
)
def test_disabled_failed_or_untraceable_glass_context_aborts(manifest, damage):
    output = contextual_output(available=damage != "unavailable")
    if damage == "missing_context":
        output = prediction(text_bank=bank())
        output["decision"]["views"] = [{"category": "glass"}] * 2
    elif damage == "missing_original_bank":
        output["decision"]["contextual_glass"]["primary_decision"]["model"] = {}
    with pytest.raises(ValueError, match="unavailable|missing"):
        compare_materials.run_benchmark(
            load_manifest(manifest), *systems(candidate=output)
        )


@pytest.mark.parametrize("environment", ["on", "off"])
def test_factory_explicitly_selects_banks_preflights_and_keeps_glass_context(
    monkeypatch, environment
):
    from ml import adjudication, classifier, item_model

    monkeypatch.setenv("ML_CONTAINER_PROMPTS", environment)
    encoders = [Mock(), Mock()]
    predictors = Mock(side_effect=encoders)
    policies = [
        SimpleNamespace(context_predictor=encoder.predict_context)
        for encoder in encoders
    ]
    policy_factory = Mock(side_effect=policies)
    images = Mock(return_value="baseline")
    monkeypatch.setattr(item_model, "SiglipPredictor", predictors)
    monkeypatch.setattr(adjudication, "CategoryAdjudicator", policy_factory)
    monkeypatch.setattr(classifier, "ImageClassifier", images)

    assert compare_materials._default_classifiers() == ("baseline", *policies)

    assert predictors.call_args_list == [
        call(use_container_prompts=False, use_organic_prompts=False),
        call(use_container_prompts=True, use_organic_prompts=False),
    ]
    assert policy_factory.call_args_list == [
        call(encoder, context_predictor=encoder.predict_context) for encoder in encoders
    ]
    for encoder in encoders:
        encoder._load.assert_called_once_with()
        encoder._load_context.assert_called_once_with()
    images.assert_called_once_with(refiner=None)


def test_factory_refuses_disabled_glass_context(monkeypatch):
    from ml import adjudication, item_model

    monkeypatch.setattr(item_model, "SiglipPredictor", Mock(return_value=Mock()))
    monkeypatch.setattr(
        adjudication,
        "CategoryAdjudicator",
        Mock(return_value=SimpleNamespace(context_predictor=None)),
    )
    with pytest.raises(ValueError, match="Glass context is disabled"):
        compare_materials._default_classifiers()


def test_cli_writes_manifest_hash_and_does_not_change_inputs(manifest, monkeypatch):
    before = manifest.read_bytes()
    output = manifest.parent / "report.json"
    monkeypatch.setattr(compare_materials, "_default_classifiers", systems)
    compare_materials.main(["--manifest", str(manifest), "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["manifest_sha256"] == hashlib.sha256(before).hexdigest()
    assert set(report["systems"]) == {"baseline", "current", "candidate"}
    assert manifest.read_bytes() == before
    assert not list(manifest.parent.glob("*.part"))


@pytest.mark.parametrize("target", ["manifest.json", "photo.jpg", "report.json"])
def test_cli_refuses_overwrite_before_loading_models(manifest, monkeypatch, target):
    output = manifest.parent / target
    if not output.exists():
        output.write_text("existing report")
    before = output.read_bytes()
    factory = Mock()
    monkeypatch.setattr(compare_materials, "_default_classifiers", factory)
    with pytest.raises(SystemExit) as error:
        compare_materials.main(["--manifest", str(manifest), "--output", str(output)])
    assert error.value.code == 1
    factory.assert_not_called()
    assert output.read_bytes() == before


def test_atomic_install_preserves_report_created_by_another_run(manifest, monkeypatch):
    output = manifest.parent / "report.json"
    monkeypatch.setattr(compare_materials, "_default_classifiers", systems)

    def race(_source, destination):
        destination.write_text("another run")
        raise FileExistsError("destination appeared")

    monkeypatch.setattr(compare_glass.os, "link", race)
    with pytest.raises(SystemExit):
        compare_materials.main(["--manifest", str(manifest), "--output", str(output)])
    assert output.read_text() == "another run"
    assert not list(manifest.parent.glob("*.part"))


def test_manifest_change_during_inference_prevents_report(manifest, monkeypatch):
    output = manifest.parent / "report.json"

    def mutate_manifest():
        manifest.write_text(manifest.read_text() + "\n")
        return systems()

    monkeypatch.setattr(compare_materials, "_default_classifiers", mutate_manifest)
    with pytest.raises(SystemExit):
        compare_materials.main(["--manifest", str(manifest), "--output", str(output)])
    assert not output.exists()


def test_failed_prediction_does_not_create_partial_report(manifest, monkeypatch):
    models = systems()
    models[2].refine.side_effect = RuntimeError("candidate unavailable")
    monkeypatch.setattr(compare_materials, "_default_classifiers", lambda: models)
    output = manifest.parent / "report.json"
    with pytest.raises(SystemExit):
        compare_materials.main(["--manifest", str(manifest), "--output", str(output)])
    assert not output.exists()


def test_frozen_input_hash_mismatch_aborts_before_any_classification(manifest):
    models = systems()
    with pytest.raises(ValueError, match="frozen input SHA256 mismatch"):
        compare_materials.run_benchmark(
            load_manifest(manifest), *models, expected_hashes={"photo.jpg": "0" * 64}
        )
    models[0].classify.assert_not_called()
    models[1].refine.assert_not_called()
    models[2].refine.assert_not_called()


def test_cli_checks_optional_frozen_hash_of_exact_inferred_bytes(manifest, monkeypatch):
    expected = hashlib.sha256(b"synthetic material photo").hexdigest()
    rows = json.loads(manifest.read_text())
    rows[0]["sha256"] = expected
    manifest.write_text(json.dumps(rows))
    output = manifest.parent / "report.json"
    monkeypatch.setattr(compare_materials, "_default_classifiers", systems)

    compare_materials.main(["--manifest", str(manifest), "--output", str(output)])

    result = json.loads(output.read_text())["results"][0]
    assert result["sha256"] == result["expected_sha256"] == expected


@pytest.mark.parametrize("digest", [None, 123, "a" * 63, "g" * 64])
def test_cli_rejects_invalid_manifest_hash_before_loading_models(
    manifest, monkeypatch, digest
):
    rows = json.loads(manifest.read_text())
    rows[0]["sha256"] = digest
    manifest.write_text(json.dumps(rows))
    output = manifest.parent / "report.json"
    factory = Mock()
    monkeypatch.setattr(compare_materials, "_default_classifiers", factory)

    with pytest.raises(SystemExit):
        compare_materials.main(["--manifest", str(manifest), "--output", str(output)])

    factory.assert_not_called()
    assert not output.exists()


def test_cli_never_writes_report_for_mismatched_frozen_photo(manifest, monkeypatch):
    rows = json.loads(manifest.read_text())
    rows[0]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(rows))
    output = manifest.parent / "report.json"
    models = systems()
    monkeypatch.setattr(compare_materials, "_default_classifiers", lambda: models)

    with pytest.raises(SystemExit):
        compare_materials.main(["--manifest", str(manifest), "--output", str(output)])

    models[0].classify.assert_not_called()
    assert not output.exists()
