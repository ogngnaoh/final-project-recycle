"""Review mode must prove optional inference ran without requiring acceptance."""

import json
import sys

import pytest

from ml import __main__ as classify_cli


@pytest.fixture
def configure_cli(tmp_path, monkeypatch):
    """Supply local input and a small classifier double without model weights."""
    source = tmp_path / "item.jpg"
    source.write_bytes(b"review image bytes")

    def configure(result, *, require_refinement=True, mode="auto"):
        calls = []

        class FakeClassifier:
            """Record construction and preserve the supplied response verbatim."""

            def __init__(self):
                calls.append("constructed")

            def classify(self, image_bytes):
                calls.append(image_bytes)
                return result

        arguments = ["ml", str(source)]
        if require_refinement:
            arguments.append("--require-refinement")
        monkeypatch.setenv("ML_ITEM_REFINEMENT", mode)
        monkeypatch.setattr(classify_cli, "ImageClassifier", FakeClassifier)
        monkeypatch.setattr(sys, "argv", arguments)
        return calls

    return configure


@pytest.mark.parametrize(
    "result",
    [
        {"status": "identified", "category": "metal"},
        {
            "status": "identified",
            "category": "metal",
            "decision": {"status": "unavailable"},
        },
    ],
)
def test_default_cli_keeps_optional_fallback_behavior(configure_cli, capsys, result):
    calls = configure_cli(result, require_refinement=False, mode="off")

    classify_cli.main()

    captured = capsys.readouterr()
    assert json.loads(captured.out) == result
    assert captured.err == ""
    assert calls == ["constructed", b"review image bytes"]


def test_review_mode_rejects_explicitly_disabled_refinement(configure_cli, capsys):
    calls = configure_cli(
        {"status": "identified", "decision": {"status": "identified"}},
        mode="off",
    )

    with pytest.raises(SystemExit) as exit_info:
        classify_cli.main()

    captured = capsys.readouterr()
    assert exit_info.value.code == 1
    assert captured.out == ""
    assert "ML_ITEM_REFINEMENT" in captured.err
    assert "off" in captured.err
    assert calls == []


@pytest.mark.parametrize(
    "result",
    [
        {"status": "identified", "category": "metal"},
        {
            "status": "identified",
            "category": "metal",
            "decision": {"status": "unavailable"},
        },
    ],
)
def test_review_mode_rejects_absent_optional_inference(configure_cli, capsys, result):
    calls = configure_cli(result)

    with pytest.raises(SystemExit) as exit_info:
        classify_cli.main()

    captured = capsys.readouterr()
    assert exit_info.value.code == 1
    assert captured.out == ""
    assert captured.err
    assert calls == ["constructed", b"review image bytes"]


@pytest.mark.parametrize("decision_status", ["identified", "uncertain", "fallback"])
def test_review_mode_accepts_all_completed_inference_decisions(
    configure_cli, capsys, decision_status
):
    result = {
        "status": "uncertain" if decision_status == "uncertain" else "identified",
        "category": None if decision_status == "uncertain" else "glass",
        "decision": {"status": decision_status},
    }
    calls = configure_cli(result)

    classify_cli.main()

    captured = capsys.readouterr()
    assert json.loads(captured.out) == result
    assert captured.err == ""
    assert calls == ["constructed", b"review image bytes"]


@pytest.mark.parametrize("strict", [False, True])
def test_context_unavailable_is_visible_in_review_mode(configure_cli, capsys, strict):
    result = {
        "status": "uncertain",
        "decision": {
            "status": "uncertain",
            "contextual_glass": {"status": "unavailable"},
        },
    }
    configure_cli(result, require_refinement=strict)
    if strict:
        with pytest.raises(SystemExit) as info:
            classify_cli.main()
        assert info.value.code == 1
        assert "Glass context inference" in capsys.readouterr().err
    else:
        classify_cli.main()
        assert json.loads(capsys.readouterr().out) == result
