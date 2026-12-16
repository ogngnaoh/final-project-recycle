"""Synthetic, offline tests of glass comparisons; no holdout photos are inferred."""

from copy import deepcopy
import hashlib
import json
from unittest.mock import Mock, call

import pytest

from evaluation import compare_glass
from evaluation.compare_items import load_manifest


def prediction(category=None, *, views=None):
    return {
        "status": "identified" if category else "uncertain",
        "category": category,
        "confidence": 0.5,
        "decision": {
            "status": "identified" if category else "uncertain",
            "reason": "test_primary",
            "views": views if views is not None else [{"category": category}] * 2,
        },
    }


def eligible_prediction():
    return prediction(views=[{"category": "glass"}, {"category": "glass"}])


def contextual(primary, *, accepted=True):
    output = prediction("glass") if accepted else deepcopy(primary)
    auxiliary = [{"category": "glass", "similarity": 0.2}] * 2
    output["decision"]["contextual_glass"] = {
        "status": "accepted" if accepted else "rejected",
        "bank": {"id": "test-bank", "templates": ["a photo of {}"], "sha256": "a" * 64},
        "primary_decision": deepcopy(primary["decision"]),
        "views": auxiliary,
    }
    if accepted:
        output["decision"].update(reason="contextual_glass_recovered", views=auxiliary)
    return output


def row(truth, baseline, primary, enhanced):
    return {
        "true_category": truth,
        "baseline": {"output": baseline},
        "primary": {"output": primary},
        "enhanced": {"output": enhanced},
    }


@pytest.fixture
def manifest(tmp_path):
    (tmp_path / "photo.jpg").write_bytes(b"synthetic photo bytes")
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            [
                {
                    "image": "photo.jpg",
                    "category": "glass",
                    "item_type": "glass_bottle",
                    "item_id": "object-1",
                    "split": "test",
                }
            ]
        ),
        encoding="utf-8",
    )
    return path


def classifiers(primary=None, enhanced=None):
    base = Mock()
    base.classify.return_value = prediction("plastic_bottle")
    current = Mock()
    current.classify.return_value = (
        primary if primary is not None else eligible_prediction()
    )
    candidate = Mock()
    candidate.classify.return_value = (
        enhanced if enhanced is not None else contextual(current.classify.return_value)
    )
    return base, current, candidate


def test_metrics_separate_errors_uncertainty_and_glass_recovery():
    eligible = eligible_prediction()
    rows = [
        row("glass", prediction("plastic_bottle"), eligible, contextual(eligible)),
        row(
            "plastic_other", prediction("plastic_other"), eligible, contextual(eligible)
        ),
        row("glass", prediction(), eligible, contextual(eligible, accepted=False)),
        row("metal", prediction("metal"), prediction("metal"), prediction("metal")),
        row(None, prediction(), prediction(), prediction()),
    ]
    summary = compare_glass.summarize(rows)
    assert summary["total"] == 5
    assert summary["glass_total"] == 2
    assert summary["plastic_total"] == 1
    assert summary["primary"]["correct_accepted_count"] == 1
    assert summary["primary"]["wrong_accepted_count"] == 0
    assert summary["primary"]["uncertain_count"] == 4
    assert summary["enhanced"]["correct_accepted_count"] == 2
    assert summary["enhanced"]["wrong_accepted_count"] == 1
    assert summary["enhanced"]["uncertain_count"] == 2
    assert summary["enhanced"]["glass_correct_accepted_count"] == 1
    assert summary["enhanced"]["non_glass_to_glass_count"] == 1
    assert summary["enhanced"]["plastic_to_glass_count"] == 1
    assert summary["enhanced"]["unsupported_correctly_uncertain_count"] == 1
    assert summary["contextual_glass"] == {
        "eligible_count": 3,
        "eligible_glass_count": 2,
        "recovery_count": 2,
        "correct_recovery_count": 1,
        "wrong_recovery_count": 1,
        "rejected_count": 1,
        "recovery_accuracy": 0.5,
    }


def test_unsupported_glass_acceptance_is_wrong_without_counting_as_plastic():
    eligible = eligible_prediction()
    summary = compare_glass.summarize(
        [row(None, prediction(), eligible, contextual(eligible))]
    )
    assert summary["enhanced"]["wrong_accepted_count"] == 1
    assert summary["enhanced"]["non_glass_to_glass_count"] == 1
    assert summary["enhanced"]["plastic_to_glass_count"] == 0
    assert summary["contextual_glass"]["wrong_recovery_count"] == 1
    assert compare_glass.summarize([])["contextual_glass"]["recovery_accuracy"] is None


@pytest.mark.parametrize(
    "output",
    [
        prediction("glass"),
        prediction(),
        prediction(views=[]),
        prediction(views=[{"category": "glass"}]),
        prediction(views=[{"category": "glass"}, {"category": "plastic_bottle"}]),
    ],
)
def test_context_eligibility_requires_original_uncertainty_and_two_glass_views(output):
    assert not compare_glass.context_eligible(output)
    assert compare_glass.context_eligible(eligible_prediction())


def test_benchmark_preserves_three_outputs_hash_timing_and_original_views(manifest):
    models = classifiers()
    report = compare_glass.run_benchmark(load_manifest(manifest), *models)
    result = report["results"][0]
    assert result["sha256"] == hashlib.sha256(b"synthetic photo bytes").hexdigest()
    assert result["true_category"] == "glass"
    assert result["true_item_type"] == "glass_bottle"
    assert result["glass_context_eligible"] is True
    for name, model in zip(("baseline", "primary", "enhanced"), models):
        assert result[name]["output"] == model.classify.return_value
        assert result[name]["elapsed_seconds"] >= 0
        model.classify.assert_called_once_with(b"synthetic photo bytes")
    assert (
        result["primary"]["output"]["decision"]["views"]
        != result["enhanced"]["output"]["decision"]["views"]
    )
    assert "not the original MobileNet" in report["systems"]["primary"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    "which,field",
    [(1, "decision"), (1, "refinement"), (2, "decision"), (2, "refinement")],
)
def test_unavailable_primary_in_either_adjudicator_aborts(manifest, which, field):
    models = classifiers()
    models[which].classify.return_value[field] = {"status": "unavailable"}
    with pytest.raises(ValueError, match="primary model unavailable"):
        compare_glass.run_benchmark(load_manifest(manifest), *models)


def test_eligible_context_unavailability_and_missing_context_abort(manifest):
    models = classifiers()
    models[2].classify.return_value["decision"]["contextual_glass"][
        "status"
    ] = "unavailable"
    with pytest.raises(ValueError, match="contextual glass model unavailable"):
        compare_glass.run_benchmark(load_manifest(manifest), *models)
    del models[2].classify.return_value["decision"]["contextual_glass"]
    with pytest.raises(ValueError, match="missing contextual glass evidence"):
        compare_glass.run_benchmark(load_manifest(manifest), *models)


@pytest.mark.parametrize(
    "change,match",
    [
        ("bank", "incomplete contextual glass provenance"),
        ("primary_decision", "incomplete contextual glass provenance"),
        ("views", "incomplete contextual glass provenance"),
        ("reason", "inconsistent contextual glass recovery"),
        ("status", "invalid contextual glass status"),
    ],
)
def test_incomplete_or_inconsistent_context_does_not_count_as_success(
    manifest, change, match
):
    models = classifiers()
    output = models[2].classify.return_value
    if change == "reason":
        output["decision"]["reason"] = "wrong reason"
    elif change == "status":
        output["decision"]["contextual_glass"]["status"] = "unknown"
    else:
        del output["decision"]["contextual_glass"][change]
    with pytest.raises(ValueError, match=match):
        compare_glass.run_benchmark(load_manifest(manifest), *models)


def test_ineligible_result_must_not_run_context(manifest):
    primary = prediction("metal")
    models = classifiers(primary, contextual(eligible_prediction()))
    with pytest.raises(ValueError, match="ineligible primary result"):
        compare_glass.run_benchmark(load_manifest(manifest), *models)


def test_rejected_context_keeps_primary_uncertainty(manifest):
    primary = eligible_prediction()
    models = classifiers(primary, contextual(primary, accepted=False))
    report = compare_glass.run_benchmark(load_manifest(manifest), *models)
    assert report["summary"]["contextual_glass"]["rejected_count"] == 1
    models[2].classify.return_value["status"] = "identified"
    models[2].classify.return_value["category"] = "metal"
    with pytest.raises(ValueError, match="must preserve uncertainty"):
        compare_glass.run_benchmark(load_manifest(manifest), *models)


def test_model_exception_has_image_context_and_no_partial_report(manifest):
    models = classifiers()
    models[1].classify.side_effect = RuntimeError("inference unavailable")
    with pytest.raises(ValueError, match="photo.jpg, primary classification failed"):
        compare_glass.run_benchmark(load_manifest(manifest), *models)
    models[2].classify.assert_not_called()


def test_factory_distinguishes_baseline_primary_and_candidate(monkeypatch):
    # pylint: disable=import-outside-toplevel
    from ml import adjudication, classifier, item_model

    policies = Mock(side_effect=["primary-policy", "candidate-policy"])
    images = Mock(side_effect=["baseline", "primary", "enhanced"])
    primary, enhanced = Mock(), Mock()
    predictors = Mock(side_effect=[primary, enhanced])
    monkeypatch.setattr(adjudication, "CategoryAdjudicator", policies)
    monkeypatch.setattr(classifier, "ImageClassifier", images)
    monkeypatch.setattr(item_model, "SiglipPredictor", predictors)
    assert compare_glass._default_classifiers() == ("baseline", "primary", "enhanced")
    assert (
        predictors.call_args_list
        == [call(use_organic_prompts=False, use_container_prompts=False)] * 2
    )
    assert policies.call_args_list == [
        call(primary, enable_glass_context=False),
        call(enhanced, context_predictor=enhanced.predict_context),
    ]
    assert images.call_args_list == [
        call(refiner=None),
        call(refiner="primary-policy"),
        call(refiner="candidate-policy"),
    ]


@pytest.mark.parametrize("context", ["on", "off"])
def test_real_factory_ignores_experiments_but_preserves_context_switch(
    monkeypatch, context
):
    monkeypatch.setenv("ML_ORGANIC_PROMPTS", "on")
    monkeypatch.setenv("ML_CONTAINER_PROMPTS", "on")
    monkeypatch.setenv("ML_GLASS_CONTEXT", context)

    baseline, primary, enhanced = compare_glass._default_classifiers()

    assert baseline.refiner is None
    assert primary.refiner.context_predictor is None
    for model in (primary, enhanced):
        assert model.refiner.predictor.use_organic_prompts is False
        assert model.refiner.predictor.use_container_prompts is False
        assert model.refiner.predictor.text_bank is None
        assert model.refiner.predictor._session is None
    expected = enhanced.refiner.predictor.predict_context if context == "on" else None
    assert enhanced.refiner.context_predictor == expected


def test_cli_creates_new_report_without_touching_input(manifest, monkeypatch, capsys):
    models = classifiers()
    monkeypatch.setattr(compare_glass, "_default_classifiers", lambda: models)
    before = manifest.read_bytes()
    output = manifest.parent / "report.json"
    compare_glass.main(["--manifest", str(manifest), "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["manifest_sha256"] == hashlib.sha256(before).hexdigest()
    assert report["split"] == "test"
    assert set(report["systems"]) == {"baseline", "primary", "enhanced"}
    assert "three systems" in capsys.readouterr().out
    assert manifest.read_bytes() == before
    assert not list(output.parent.glob(".glass-report-*.part"))


@pytest.mark.parametrize("target", ["manifest.json", "photo.jpg", "old-report.json"])
def test_cli_refuses_overwriting_inputs_or_existing_report(
    manifest, monkeypatch, target
):
    output = manifest.parent / target
    if not output.exists():
        output.write_text("previous report")
    before = output.read_bytes()
    factory = Mock()
    monkeypatch.setattr(compare_glass, "_default_classifiers", factory)
    with pytest.raises(SystemExit) as error:
        compare_glass.main(["--manifest", str(manifest), "--output", str(output)])
    assert error.value.code == 1
    assert output.read_bytes() == before
    factory.assert_not_called()


def test_atomic_report_install_does_not_replace_racing_file(manifest, monkeypatch):
    output = manifest.parent / "report.json"
    monkeypatch.setattr(compare_glass, "_default_classifiers", lambda: classifiers())

    def race(_temporary, destination):
        destination.write_text("another run")
        raise FileExistsError("report appeared")

    monkeypatch.setattr(compare_glass.os, "link", race)
    with pytest.raises(SystemExit):
        compare_glass.main(["--manifest", str(manifest), "--output", str(output)])
    assert output.read_text() == "another run"
    assert not list(output.parent.glob(".glass-report-*.part"))


def test_cli_does_not_write_report_for_unavailable_context(
    manifest, monkeypatch, capsys
):
    models = classifiers()
    models[2].classify.return_value["decision"]["contextual_glass"][
        "status"
    ] = "unavailable"
    monkeypatch.setattr(compare_glass, "_default_classifiers", lambda: models)
    output = manifest.parent / "report.json"
    with pytest.raises(SystemExit):
        compare_glass.main(["--manifest", str(manifest), "--output", str(output)])
    assert "eligible contextual glass model unavailable" in capsys.readouterr().err
    assert not output.exists()
