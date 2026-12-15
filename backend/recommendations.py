def get_recommendation(db, category, item_type=None):
    if not isinstance(category, str) or not category.strip():
        return None

    recommendation = db.recommendations.find_one({"_id": category}, {"_id": 0})
    if recommendation is None:
        return None

    overrides = recommendation.pop("item_overrides", {})
    if category == "plastic_other" and item_type == "plastic_bag":
        # Older seeded data must not send a known bag/film to rigid-plastic
        # guidance. Reseed the six existing categories to install this override.
        return overrides.get("plastic_bag")

    return recommendation
