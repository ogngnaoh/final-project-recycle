"""Fixed item descriptions for the optional, local SigLIP 2 refinement stage."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ItemType:
    """One visual item type and its broad material classification category."""

    key: str
    category: str | None
    item: str
    description: str


# All candidates compete globally. Material labels are separate from disposal
# eligibility; recommendations may specialize a category using its item type.
# Negative descriptions prevent forcing unrelated objects into the six classes.
ITEM_TYPES = (
    ItemType("beverage_can", "metal", "Beverage can", "a soda can"),
    ItemType(
        "food_can",
        "metal",
        "Food can",
        "a food tin can",
    ),
    ItemType("glass_bottle", "glass", "Glass bottle", "a glass bottle"),
    ItemType("glass_jar", "glass", "Glass jar", "a glass jar"),
    ItemType("paper_sheet", "paper", "Paper sheet", "a sheet of white paper"),
    ItemType("newspaper", "paper", "Newspaper", "a newspaper"),
    ItemType("cardboard_box", "paper", "Cardboard box", "a corrugated cardboard box"),
    ItemType(
        "cardboard_tube",
        "paper",
        "Cardboard tube",
        "a cardboard toilet paper or paper towel tube",
    ),
    ItemType("plastic_bottle", "plastic_bottle", "Plastic bottle", "a plastic bottle"),
    ItemType(
        "plastic_food_container",
        "plastic_other",
        "Plastic food container",
        "a rigid plastic food container or tub",
    ),
    ItemType("plastic_cup", "plastic_other", "Plastic cup", "a plastic drinking cup"),
    ItemType("food_scraps", "organic", "Food scraps", "food scraps or fruit peels"),
    ItemType("leaf", "organic", "Leaf", "a fallen leaf"),
    ItemType(
        "other_metal",
        None,
        "Other metal object",
        "a metal tool or piece of scrap metal",
    ),
    ItemType(
        "other_glass",
        "glass",
        "Other glass object",
        "a broken piece of glass or a drinking glass",
    ),
    ItemType(
        "other_paper", "paper", "Other paper object", "a paper cup, tissue or paper bag"
    ),
    ItemType(
        "plastic_bag",
        "plastic_other",
        "Plastic bag or film",
        "a plastic bag or plastic wrapping film",
    ),
    ItemType("ceramic", None, "Ceramic object", "a ceramic mug or plate"),
    ItemType("battery", None, "Battery", "a battery"),
    ItemType(
        "electronics", None, "Electronic device", "a phone, laptop or electronic device"
    ),
    ItemType("clothing", None, "Clothing or shoe", "clothing, fabric or a shoe"),
    ItemType("person", None, "Person", "a person or a face"),
    ItemType("animal", None, "Animal", "an animal"),
    ItemType("furniture", None, "Furniture", "a piece of furniture"),
    ItemType(
        "multiple_items",
        None,
        "Multiple items",
        "a pile of mixed rubbish with several different objects",
    ),
    ItemType(
        "background",
        None,
        "Background",
        "an empty room, table or landscape with no waste item",
    ),
    # NYC drink cartons use a different stream from paper/cardboard. Keep this
    # recognizable item outside the existing six recommendation keys until the
    # team adds a dedicated category and curated guidance.
    ItemType(
        "beverage_carton",
        None,
        "Beverage carton",
        "a milk or juice carton made of coated paperboard",
    ),
)

PROMPT_TEMPLATES = ("this is a photo of {}.", "a photo of {}.")
CONTEXT_PROMPT_TEMPLATES = PROMPT_TEMPLATES + (
    "a person holding {}.",
    "a close-up photo of {}.",
)
CONTEXT_BANK_ID = "siglip_handheld_closeup_v1"
# A separate, opt-in bank changes only these four material descriptions. The
# remaining rows are copied exactly from the pinned primary embedding artifact.
CONTAINER_DESCRIPTION_OVERRIDES = {
    "beverage_can": "an aluminum beverage can",
    "food_can": "a metal food can",
    "plastic_food_container": "a plastic food tub",
    "plastic_cup": "a disposable plastic cup",
}
CONTAINER_ITEM_DESCRIPTIONS = tuple(
    CONTAINER_DESCRIPTION_OVERRIDES.get(item.key, item.description)
    for item in ITEM_TYPES
)
CONTAINER_BANK_ID = "siglip_material_explicit_containers_v1"
# This independent opt-in experiment broadens only the existing food row.
ORGANIC_FOOD_DESCRIPTION = (
    "food, including whole fruit or vegetables, leftovers and food scraps"
)
ORGANIC_ITEM_DESCRIPTIONS = tuple(
    ORGANIC_FOOD_DESCRIPTION if item.key == "food_scraps" else item.description
    for item in ITEM_TYPES
)
ORGANIC_BANK_ID = "siglip_broad_organic_v1"
ITEM_MODEL_ID = "onnx-community/siglip2-base-patch16-224-ONNX"
ITEM_MODEL_REVISION = "dedd1e35000301332db9d8d769b3c0f9d5af72ad"
ITEM_MODEL_FILE = "onnx/vision_model_fp16.onnx"
ITEM_MODEL_BYTES = 186_039_516
ITEM_MODEL_SHA256 = "a1959f7bd3993a607e48839f6d01e25b876fe76afda301b028b78eef68aabd95"
TEXT_MODEL_FILE = "text_model_fp16.onnx"
TEXT_MODEL_SHA256 = "711da56ada0a4aa11c7dd3320df741081a3cae4f0ae1b5e5c6d5b294738d0eb0"
# Pinned combined ONNX graph: /Exp_output_0 and onnx::Add_3869. These are
# image/text match-score parameters, not calibration for recycling accuracy.
SIGLIP_LOGIT_SCALE = 112.66889953613281
SIGLIP_LOGIT_BIAS = -16.771724700927734
ITEM_MODEL_URL = (
    f"https://huggingface.co/{ITEM_MODEL_ID}/resolve/"
    f"{ITEM_MODEL_REVISION}/{ITEM_MODEL_FILE}"
)
DEFAULT_ITEM_MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "models" / "item-siglip2-fp16.onnx"
)
TEXT_EMBEDDINGS_PATH = Path(__file__).with_name("data") / "item_text_embeddings.npz"
TEXT_EMBEDDINGS_SHA256 = (
    "6aaa6645b60b708b53d12dfa35b9e31aef75a869b88be73fdba9cce754250548"
)
CONTAINER_TEXT_EMBEDDINGS_PATH = (
    Path(__file__).with_name("data") / "container_text_embeddings.npz"
)
CONTAINER_TEXT_EMBEDDINGS_SHA256 = (
    "bc1c27786eb51b4d2a703d8885957721617469aa51c98854b6a34ec12ac749fc"
)
ORGANIC_TEXT_EMBEDDINGS_PATH = (
    Path(__file__).with_name("data") / "organic_text_embeddings.npz"
)
ORGANIC_TEXT_EMBEDDINGS_SHA256 = (
    "c5985e9452a8c5400e072a6c4b76a8a27a3a27ffe168de184c7e9d659df57ef0"
)
CONTEXT_TEXT_EMBEDDINGS_PATH = (
    Path(__file__).with_name("data") / "material_context_embeddings.npz"
)
# Updated only when the reproducible context artifact is rebuilt and reviewed.
CONTEXT_TEXT_EMBEDDINGS_SHA256 = (
    "021f491c295ecec1e4137c8dc4ecb1886d0477001fb3dad0fa4be9badf63b3fd"
)
