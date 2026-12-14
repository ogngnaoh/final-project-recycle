def get_recommendation(db, category):
    if not isinstance(category, str) or not category.strip():
        return None

    return db.recommendations.find_one({"_id": category}, {"_id": 0})
