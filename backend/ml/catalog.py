"""Pinned model metadata and conservative, stable recommendation lookup keys."""

from pathlib import Path

MODEL_ID = "sengtha/iany-waste-v1"
MODEL_REVISION = "dc47cfd41e0d50e86f866ea01cd02eca0f03115e"
MODEL_SHA256 = "67821bc4aa7e65f57d0e6db405dcc28ef7994370ef934284c227ce5095ffc4ca"
MODEL_BYTES = 8_957_776
MODEL_URL = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/model.onnx"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "waste-v1.onnx"

# This order is the model's output order, not an alphabetical ordering.
# Upstream maps TrashNet metal -> can and cardboard -> paper. Do not infer
# aluminum, a particular object, or paper-vs-cardboard from these classes.
LABELS = (
    ("can", "metal", "Metal item", "Metal"),
    ("glass", "glass", "Glass item", "Glass"),
    ("organic", "organic", "Organic material", "Organic"),
    ("other", None, "Unknown item", None),
    ("paper", "paper", "Paper or cardboard", "Paper"),
    ("plastic_bottle", "plastic_bottle", "Plastic bottle", "Plastic"),
    ("plastic_other", "plastic_other", "Other plastic item", "Plastic"),
)
