import mongomock
import pytest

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


def test_bag_override_keeps_six_categories_and_original_response_contract():
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)

    result = get_recommendation(db, "plastic_other", "plastic_bag")

    assert db.recommendations.count_documents({}) == 6
    assert set(result) == {"disposal", "crafts"}
    assert result["disposal"]["bin"] == "Store drop-off for accepted bags and film"
    assert "out of household recycling" in result["disposal"]["instructions"]
    assert "not all film is accepted" in result["disposal"]["instructions"]
    assert len(result["crafts"]) == 2
    assert "item_overrides" in db.recommendations.find_one({"_id": "plastic_other"})


@pytest.mark.parametrize("item_type", [None, "plastic_cup", "unknown", {}])
def test_plastic_without_confirmed_bag_subtype_gets_conditional_guidance(item_type):
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)

    result = get_recommendation(db, "plastic_other", item_type)

    assert set(result) == {"disposal", "crafts"}
    assert result["disposal"]["bin"] == "Check whether the plastic is rigid or flexible"
    assert "For rigid plastic" in result["disposal"]["instructions"]
    assert "bags and film" in result["disposal"]["instructions"]
    assert all(craft["description"].startswith("If ") for craft in result["crafts"])


@pytest.mark.parametrize(
    "category", ["metal", "glass", "paper", "organic", "plastic_bottle"]
)
def test_stale_bag_subtype_cannot_override_a_different_material(category):
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)

    assert get_recommendation(db, category, "plastic_bag") == get_recommendation(
        db, category
    )


def test_missing_bag_override_requires_reseed_instead_of_rigid_guidance():
    db = mongomock.MongoClient().ecosort
    db.recommendations.insert_one(
        {
            "_id": "plastic_other",
            "disposal": {"bin": "Rigid plastic recycling", "instructions": "Old data"},
            "crafts": [],
        }
    )

    assert get_recommendation(db, "plastic_other", "plastic_bag") is None

    seed_recommendations(db)

    assert (
        get_recommendation(db, "plastic_other", "plastic_bag")["disposal"]["bin"]
        == "Store drop-off for accepted bags and film"
    )
    assert (
        get_recommendation(db, "plastic_other")["disposal"]["bin"]
        == "Check whether the plastic is rigid or flexible"
    )
    assert db.recommendations.count_documents({}) == 6


@pytest.mark.parametrize("item_type", [None, "other_paper", "paper_sheet"])
def test_paper_guidance_requires_recycling_eligibility_even_for_known_material(
    item_type,
):
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)

    result = get_recommendation(db, "paper", item_type)

    assert set(result) == {"disposal", "crafts"}
    instructions = result["disposal"]["instructions"]
    assert "paper bags and cardboard" in instructions
    assert "empty, dry paper cups" in instructions
    assert (
        "Keep tissues, napkins and paper towels out of mixed paper recycling"
        in instructions
    )
    assert "Food-soiled paper goes with compost" in instructions
    assert (
        "Drink cartons go with metal, glass, plastic and cartons instead"
        in instructions
    )
    assert len(result["crafts"]) == 2
    assert all(
        craft["description"].startswith("If it is clean, dry, sturdy")
        for craft in result["crafts"]
    )


@pytest.mark.parametrize("item_type", [None, "other_glass", "glass_jar"])
def test_glass_guidance_does_not_treat_all_glass_as_bottles_or_jars(item_type):
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)

    result = get_recommendation(db, "glass", item_type)

    assert set(result) == {"disposal", "crafts"}
    assert result["disposal"]["bin"] == "Recycling for glass bottles and jars only"
    instructions = result["disposal"]["instructions"]
    assert "Only glass bottles and jars" in instructions
    assert "Other glassware does not belong in this stream" in instructions
    assert "Do not use broken or chipped glass for crafts" in instructions
    assert len(result["crafts"]) == 2
    assert all(
        craft["description"].startswith("If it is an intact, clean, stable glass jar")
        for craft in result["crafts"]
    )


def test_reseed_updates_general_paper_and_glass_guidance_without_new_categories():
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)
    for category in ("paper", "glass"):
        db.recommendations.update_one(
            {"_id": category}, {"$set": {"disposal.instructions": "Old guidance"}}
        )

    seed_recommendations(db)

    assert db.recommendations.count_documents({}) == 6
    for category in ("paper", "glass"):
        document = db.recommendations.find_one({"_id": category})
        assert "item_overrides" not in document
        assert document["disposal"]["instructions"] != "Old guidance"
        assert set(get_recommendation(db, category)) == {"disposal", "crafts"}
