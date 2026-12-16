RECOMMENDATIONS = [
    {
        "_id": "metal",
        "disposal": {
            "bin": "Metal, glass, plastic and cartons",
            "instructions": "Recycle metal cans empty and rinsed. Check special disposal rules for electronics and batteries.",
        },
        "crafts": [
            {
                "title": "Bud vase",
                "description": "For a drink can, rinse it, wrap it in ribbon and add water and a flower.",
            },
            {
                "title": "Shaker",
                "description": "For a dry drink can, add a spoonful of rice and tape the opening shut.",
            },
        ],
    },
    {
        "_id": "plastic_bottle",
        "disposal": {
            "bin": "Metal, glass, plastic and cartons",
            "instructions": "Empty and rinse the rigid plastic bottle before recycling it.",
        },
        "crafts": [
            {
                "title": "Watering bottle",
                "description": "Make small holes in the cap, fill with water and screw the cap back on.",
            },
            {
                "title": "Bowling pin",
                "description": "Add a little sand for weight, tighten the cap and decorate the bottle.",
            },
        ],
    },
    {
        "_id": "paper",
        "disposal": {
            "bin": "Mixed paper and cardboard",
            "instructions": "Recycle clean ordinary paper and cardboard; keep tissues and paper towels out of mixed paper recycling. Flatten shipping boxes and tie them with twine beside the bin.",
        },
        "crafts": [
            {
                "title": "Drawer dividers",
                "description": "If it is clean, dry, sturdy cardboard, cut strips to fit a drawer and slot them together in a grid.",
            },
            {
                "title": "Gift tags",
                "description": "If it is clean, dry, sturdy paper, cut small rectangles, punch a hole in each and thread with string.",
            },
        ],
    },
    {
        "_id": "glass",
        "disposal": {
            "bin": "Metal, glass, plastic and cartons",
            "instructions": "Only recycle glass bottles and jars here. Empty and rinse them first.",
        },
        "crafts": [
            {
                "title": "Pencil holder",
                "description": "If it is an intact, stable glass jar, wash and dry it, decorate it with tape and fill it with pens.",
            },
            {
                "title": "Lantern",
                "description": "If it is an intact, stable glass jar, glue tissue paper shapes to the outside and put a battery tea light inside.",
            },
        ],
    },
    {
        "_id": "plastic_other",
        "disposal": {
            "bin": "Metal, glass, plastic and cartons",
            "instructions": "Check that the item is rigid plastic. Keep plastic bags and film out of this bin.",
        },
        "crafts": [
            {
                "title": "Supply tray",
                "description": "If it is a rigid plastic tray, wash it and use its sections to sort beads or buttons.",
            },
            {
                "title": "Plant saucer",
                "description": "If it is a rigid, shallow plastic lid, wash it and place it under a small pot to catch drips.",
            },
        ],
    },
    {
        "_id": "organic",
        "disposal": {
            "bin": "Compost",
            "instructions": "Place food scraps, yard waste and food-soiled paper in a labeled compost bin with a secure lid.",
        },
        "crafts": [
            {
                "title": "Leaf rubbing",
                "description": "Place a dry leaf under paper and rub the side of a crayon over it.",
            },
            {
                "title": "Citrus stamp",
                "description": "Dip a piece of orange peel in washable paint and press it onto paper.",
            },
        ],
    },
]


def seed_recommendations(db):
    for item in RECOMMENDATIONS:
        db.recommendations.replace_one({"_id": item["_id"]}, item, upsert=True)


if __name__ == "__main__":
    from app import client, db

    with client:
        seed_recommendations(db)
        print(f"Seeded {len(RECOMMENDATIONS)} recommendations.")
