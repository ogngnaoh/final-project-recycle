from datetime import datetime, timezone

from recommendations import get_recommendation


def save_scan(db, result):
    if result["status"] != "identified":
        return result

    recommendation = get_recommendation(db, result["category"])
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
    # Store the score source: a cross-check match score is not a baseline
    # class probability. This metadata does not change recommendation lookup.
    for field in (
        "model",
        "confidence_source",
        "confidence_type",
        "baseline",
        "decision",
    ):
        if field in result:
            scan[field] = result[field]
    inserted = db.scans.insert_one(scan)
    response = result.copy()
    response.update(recommendation)
    response["scan_id"] = str(inserted.inserted_id)
    return response
