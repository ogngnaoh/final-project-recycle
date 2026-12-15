from datetime import datetime, timezone

from ml.item_catalog import ITEM_TYPES
from recommendations import get_recommendation


def save_scan(db, result):
    if result["status"] != "identified":
        return result

    response = result.copy()
    item_type = response.get("item_type")
    if not isinstance(item_type, str) or not any(
        item.key == item_type and item.category == response["category"]
        for item in ITEM_TYPES
    ):
        item_type = None
    if "item_type" in response:
        # A material correction invalidates a subtype from another category.
        # Keep the original model evidence in baseline/decision unchanged.
        response["item_type"] = item_type

    recommendation = get_recommendation(db, response["category"], item_type)
    if recommendation is None:
        return None

    scan = {
        "category": result["category"],
        "item": result["item"],
        "material": result["material"],
        "confidence": result["confidence"],
        "action": None,
        "scanned_at": datetime.now(timezone.utc),
    }
    # A corrected material can use a different model and score type. Preserve
    # that provenance instead of making the new score look like baseline output.
    for field in (
        "item_type",
        "model",
        "confidence_source",
        "confidence_type",
        "baseline",
        "decision",
    ):
        if field in response:
            scan[field] = response[field]
    inserted = db.scans.insert_one(scan)
    response.update(recommendation)
    response["scan_id"] = str(inserted.inserted_id)
    return response
