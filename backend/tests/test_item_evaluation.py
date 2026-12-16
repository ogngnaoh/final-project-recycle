"""Offline checks for benchmark labels, denominators, leakage, and failures."""

import hashlib
import json
from unittest.mock import Mock

import pytest

from evaluation import compare_items


def manifest_row(image="one.png", **changes):
    """Create one explicit fine-labeled test row."""
    return {
        "image": image,
        "category": "glass",
        "item_type": "glass_jar",
        "split": "test",
        "item_id": "object-1",
        **changes,
    }


def save_manifest(tmp_path, rows):
    """Create tiny local byte fixtures; injected classifiers need no real weights."""
    for row in rows:
        path = tmp_path / row["image"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(row["image"].encode())
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(rows), encoding="utf-8")
    return manifest


def prediction(category=None, item_type=None, status=None):
    """Build the relevant public output fields without model inference."""
    return {
        "status": status or ("identified" if category is not None else "uncertain"),
        "category": category,
        "item_type": item_type,
    }


def result(category, item_type, baseline, enhanced):
    return {
        "true_category": category,
        "true_item_type": item_type,
        "baseline": {"output": baseline},
        "enhanced": {"output": enhanced},
    }


@pytest.mark.parametrize("context", ["on", "off"])
def test_factory_keeps_original_bank_under_experimental_environment(
    monkeypatch, context
):
    monkeypatch.setenv("ML_ORGANIC_PROMPTS", "on")
    monkeypatch.setenv("ML_CONTAINER_PROMPTS", "on")
    monkeypatch.setenv("ML_GLASS_CONTEXT", context)

    baseline, enhanced = compare_items._default_classifiers()

    assert baseline.refiner is None
    predictor = enhanced.refiner.predictor
    assert predictor.use_organic_prompts is False
    assert predictor.use_container_prompts is False
    assert predictor.text_bank is None
    assert predictor._session is None
    expected = predictor.predict_context if context == "on" else None
    assert enhanced.refiner.context_predictor == expected


def test_metrics_count_wrong_broad_labels_and_abstentions_honestly():
    rows = [
        result(
            "glass", "glass_jar", prediction("glass"), prediction("glass", "glass_jar")
        ),
        result(
            "glass", "glass_jar", prediction("glass"), prediction("metal", "glass_jar")
        ),
        result("paper", "cardboard_box", prediction(), prediction()),
        result(None, None, prediction(), prediction("glass", "glass_jar")),
        result("organic", None, prediction("organic"), prediction("organic", "food")),
    ]
    metrics = compare_items.summarize(rows)

    assert metrics["total"] == 5
    assert metrics["supported_fine_label_total"] == 3
    assert metrics["unsupported_total"] == 1
    assert metrics["baseline"]["broad_correct_count"] == 4
    assert metrics["baseline"]["subtype_accuracy"] is None
    assert metrics["baseline"]["subtype_coverage"] == 0
    enhanced = metrics["enhanced"]
    assert enhanced["broad_correct_count"] == 2
    assert enhanced["broad_accuracy"] == 2 / 5
    assert enhanced["accepted_subtype_count"] == 2
    assert enhanced["correct_accepted_subtype_count"] == 1
    assert enhanced["subtype_accuracy"] == 0.5
    assert enhanced["subtype_coverage"] == 2 / 3
    assert enhanced["unsupported_acceptance_count"] == 1
    assert enhanced["unsupported_subtype_acceptance_count"] == 1
    assert enhanced["unlabeled_subtype_acceptance_count"] == 1


def test_uncertain_predictions_never_count_as_accepted_or_supported_correct():
    output = prediction("glass", "glass_jar", status="uncertain")
    metrics = compare_items.summarize([result("glass", "glass_jar", output, output)])
    assert metrics["enhanced"]["broad_correct_count"] == 0
    assert metrics["enhanced"]["accepted_subtype_count"] == 0
    assert metrics["enhanced"]["subtype_accuracy"] is None


def test_unsupported_correctness_requires_uncertain_and_handles_empty_denominators():
    rows = [result(None, None, prediction(), prediction(status="identified"))]
    metrics = compare_items.summarize(rows)
    assert metrics["baseline"]["broad_correct_count"] == 1
    assert metrics["enhanced"]["broad_correct_count"] == 0
    assert metrics["enhanced"]["unsupported_acceptance_count"] == 1
    assert metrics["baseline"]["subtype_coverage"] is None
    assert compare_items.summarize([])["baseline"]["broad_accuracy"] is None


def test_manifest_resolves_from_its_directory_and_selects_requested_split(tmp_path):
    rows = [
        manifest_row("photos/one.png"),
        manifest_row("photos/two.png", split="development", item_id="object-2"),
    ]
    manifest = save_manifest(tmp_path, rows)
    samples = compare_items.load_manifest(manifest)
    assert len(samples) == 1
    assert samples[0].path == (tmp_path / "photos/one.png").resolve()
    assert compare_items.load_manifest(manifest, "development")[0].item_id == "object-2"


@pytest.mark.parametrize("missing", sorted(compare_items.REQUIRED_FIELDS))
def test_manifest_requires_explicit_fields_even_nullable_ones(tmp_path, missing):
    row = manifest_row()
    del row[missing]
    with pytest.raises(ValueError, match=f"missing fields: {missing}"):
        compare_items.validate_manifest([row], tmp_path)


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({"image": 9}, "image must be"),
        ({"image": ""}, "image must be"),
        ({"image": "/absolute.png"}, "relative to the manifest"),
        ({"item_id": True}, "item_id must be"),
        ({"item_id": "  "}, "item_id must be"),
        ({"split": []}, "split must be"),
        ({"split": "train"}, "development or test"),
        ({"category": "wood"}, "category must be"),
        ({"category": []}, "category must be"),
        ({"item_type": 4}, "item_type must be"),
        ({"item_type": ""}, "item_type must be"),
        ({"category": None}, "item_type null"),
    ],
)
def test_manifest_rejects_invalid_field_types_and_values(tmp_path, changes, expected):
    with pytest.raises(ValueError, match=expected):
        compare_items.validate_manifest([manifest_row(**changes)], tmp_path)


@pytest.mark.parametrize("data", [{}, [], None, ["not an object"]])
def test_manifest_requires_a_nonempty_list_of_objects(tmp_path, data):
    with pytest.raises(ValueError):
        compare_items.validate_manifest(data, tmp_path)


def test_duplicate_resolved_images_are_rejected(tmp_path):
    rows = [manifest_row(), manifest_row("./one.png", item_id="object-2")]
    save_manifest(tmp_path, rows)
    with pytest.raises(ValueError, match="duplicate image"):
        compare_items.validate_manifest(rows, tmp_path)


def test_photos_of_one_object_cannot_cross_development_and_test(tmp_path):
    rows = [manifest_row(), manifest_row("two.png", split="development")]
    manifest = save_manifest(tmp_path, rows)
    with pytest.raises(ValueError, match="crosses dataset splits"):
        compare_items.load_manifest(manifest)


def test_multiple_views_in_same_split_and_unsupported_labels_are_valid(tmp_path):
    rows = [
        manifest_row(),
        manifest_row("two.png"),
        manifest_row("three.png", category=None, item_type=None, item_id="object-3"),
    ]
    manifest = save_manifest(tmp_path, rows)
    assert len(compare_items.load_manifest(manifest)) == 3


def test_missing_files_split_and_invalid_json_have_contextual_errors(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        compare_items.validate_manifest([manifest_row()], tmp_path)
    manifest = save_manifest(tmp_path, [manifest_row()])
    with pytest.raises(ValueError, match="no photos.*development"):
        compare_items.load_manifest(manifest, "development")
    with pytest.raises(ValueError, match="Split must"):
        compare_items.load_manifest(manifest, "train")
    manifest.write_text("invalid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot read manifest"):
        compare_items.load_manifest(manifest)


def test_benchmark_records_hashes_labels_outputs_and_timing(tmp_path):
    manifest = save_manifest(tmp_path, [manifest_row()])
    baseline = Mock()
    baseline.classify.return_value = prediction("glass")
    enhanced = Mock()
    enhanced.classify.return_value = prediction("glass", "glass_jar")

    report = compare_items.run_benchmark(
        compare_items.load_manifest(manifest), baseline, enhanced
    )

    row = report["results"][0]
    assert row["sha256"] == hashlib.sha256(b"one.png").hexdigest()
    assert row["true_category"] == "glass"
    assert row["true_item_type"] == "glass_jar"
    assert row["item_id"] == "object-1"
    assert row["baseline"]["output"] == baseline.classify.return_value
    assert row["enhanced"]["output"] == enhanced.classify.return_value
    assert row["baseline"]["elapsed_seconds"] >= 0
    assert row["enhanced"]["elapsed_seconds"] >= 0
    baseline.classify.assert_called_once_with(b"one.png")
    enhanced.classify.assert_called_once_with(b"one.png")
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("contents,expected", [(b"", "empty"), (b"12345", "exceeds 4")])
def test_empty_or_oversized_images_are_rejected_before_inference(
    tmp_path, monkeypatch, contents, expected
):
    manifest = save_manifest(tmp_path, [manifest_row()])
    (tmp_path / "one.png").write_bytes(contents)
    monkeypatch.setattr(compare_items, "MAX_IMAGE_BYTES", 4)
    classifier = Mock()
    with pytest.raises(ValueError, match=expected):
        compare_items.run_benchmark(
            compare_items.load_manifest(manifest), classifier, classifier
        )
    classifier.classify.assert_not_called()


def test_image_limit_is_inclusive(tmp_path, monkeypatch):
    manifest = save_manifest(tmp_path, [manifest_row()])
    monkeypatch.setattr(compare_items, "MAX_IMAGE_BYTES", len(b"one.png"))
    classifier = Mock()
    classifier.classify.return_value = prediction()
    report = compare_items.run_benchmark(
        compare_items.load_manifest(manifest), classifier, classifier
    )
    assert report["summary"]["total"] == 1


def test_inference_failure_aborts_instead_of_reporting_partial_success(tmp_path):
    manifest = save_manifest(
        tmp_path, [manifest_row(), manifest_row("two.png", item_id="object-2")]
    )
    baseline = Mock()
    baseline.classify.side_effect = [prediction("glass"), ValueError("invalid pixels")]
    enhanced = Mock()
    enhanced.classify.return_value = prediction("glass", "glass_jar")
    with pytest.raises(ValueError, match="two.png, baseline.*invalid pixels"):
        compare_items.run_benchmark(
            compare_items.load_manifest(manifest), baseline, enhanced
        )


@pytest.mark.parametrize("output", [None, {}, {"status": "error"}])
def test_invalid_classifier_output_is_not_silently_counted(tmp_path, output):
    manifest = save_manifest(tmp_path, [manifest_row()])
    classifier = Mock()
    classifier.classify.return_value = output
    with pytest.raises(ValueError, match="invalid baseline output"):
        compare_items.run_benchmark(
            compare_items.load_manifest(manifest), classifier, classifier
        )


def test_cli_writes_complete_report_with_injected_classifiers(tmp_path, monkeypatch):
    manifest = save_manifest(tmp_path, [manifest_row()])
    classifier = Mock()
    classifier.classify.return_value = prediction("glass", "glass_jar")
    monkeypatch.setattr(
        compare_items, "_default_classifiers", lambda: (classifier, classifier)
    )
    output = tmp_path / "results.json"
    compare_items.main(["--manifest", str(manifest), "--output", str(output)])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["split"] == "test"
    assert report["manifest"] == str(manifest.resolve())
    assert report["summary"]["enhanced"]["subtype_accuracy"] == 1
    assert "lazy model loading" in report["timing_note"]


@pytest.mark.parametrize(
    "failure",
    [
        {"refinement": {"status": "unavailable"}},
        {"decision": {"contextual_glass": {"status": "unavailable"}}},
    ],
)
def test_optional_model_failure_cannot_be_reported_as_zero_accuracy(tmp_path, failure):
    manifest = save_manifest(tmp_path, [manifest_row()])
    baseline, enhanced = Mock(), Mock()
    baseline.classify.return_value = prediction("glass")
    enhanced.classify.return_value = {
        **prediction("glass"),
        **failure,
    }
    with pytest.raises(ValueError, match="item model unavailable"):
        compare_items.run_benchmark(
            compare_items.load_manifest(manifest), baseline, enhanced
        )


def test_cli_reports_error_and_never_writes_partial_report(
    tmp_path, monkeypatch, capsys
):
    manifest = save_manifest(tmp_path, [manifest_row()])
    classifier = Mock()
    classifier.classify.side_effect = RuntimeError("model unavailable")
    monkeypatch.setattr(
        compare_items, "_default_classifiers", lambda: (classifier, classifier)
    )
    output = tmp_path / "results.json"
    with pytest.raises(SystemExit) as error:
        compare_items.main(["--manifest", str(manifest), "--output", str(output)])
    assert error.value.code == 1
    assert (
        "one.png, baseline classification failed: model unavailable"
        in capsys.readouterr().err
    )
    assert not output.exists()


def test_cli_rejects_overwriting_manifest(tmp_path, capsys):
    manifest = save_manifest(tmp_path, [manifest_row()])
    with pytest.raises(SystemExit):
        compare_items.main(["--manifest", str(manifest), "--output", str(manifest)])
    assert "must not overwrite" in capsys.readouterr().err
    assert isinstance(json.loads(manifest.read_text(encoding="utf-8")), list)
