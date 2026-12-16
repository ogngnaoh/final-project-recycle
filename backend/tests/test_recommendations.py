import mongomock

from recommendations import get_recommendation
from seed import seed_recommendations


def test_seed_updates_existing_items_without_duplicates():
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)
    db.recommendations.update_one({"_id": "metal"}, {"$set": {"crafts": []}})
    seed_recommendations(db)

    assert db.recommendations.count_documents({}) == 6
    assert len(get_recommendation(db, "metal")["crafts"]) == 2


def test_recommendations_match_classifier_and_frontend():
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)

    categories = [
        "metal",
        "glass",
        "organic",
        "paper",
        "plastic_bottle",
        "plastic_other",
    ]
    for category in categories:
        result = get_recommendation(db, category)
        assert set(result) == {"disposal", "crafts"}
        assert result["disposal"]["bin"]
        assert result["disposal"]["instructions"]
        assert len(result["crafts"]) == 2
        for craft in result["crafts"]:
            assert craft["title"]
            assert craft["description"]


def test_unknown_or_missing_category():
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)

    assert get_recommendation(db, "other") is None
    assert get_recommendation(db, " ") is None
    assert get_recommendation(db, None) is None
