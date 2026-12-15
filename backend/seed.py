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
            "instructions": (
                "Recycle clean ordinary paper, paper bags and cardboard, plus "
                "empty, dry paper cups, with mixed paper and cardboard. Flatten "
                "cardboard boxes. Keep tissues, napkins and paper towels out of "
                "mixed paper recycling. Food-soiled paper goes with compost. "
                "Drink cartons go with metal, glass, plastic and cartons instead. "
                "Check the item's type and condition before choosing its stream."
            ),
        },
        "crafts": [
            {
                "title": "Drawer dividers",
                "description": "If it is clean, dry, sturdy cardboard, cut strips to fit a drawer and slot them together in a grid.",
            },
            {
                "title": "Gift tags",
                "description": "If it is clean, dry, sturdy paper or a paper bag, cut small rectangles, punch a hole in each and thread with string.",
            },
        ],
    },
    {
        "_id": "glass",
        "disposal": {
            "bin": "Recycling for glass bottles and jars only",
            "instructions": (
                "Only glass bottles and jars belong in NYC metal, glass, plastic "
                "and carton recycling; empty and rinse them first. Other "
                "glassware does not belong in this stream. Check local disposal "
                "guidance for other glass objects. Do not use broken or chipped "
                "glass for crafts."
            ),
        },
        "crafts": [
            {
                "title": "Pencil holder",
                "description": "If it is an intact, clean, stable glass jar, dry it, decorate it with tape and fill it with pens.",
            },
            {
                "title": "Lantern",
                "description": "If it is an intact, clean, stable glass jar, glue tissue paper shapes to the outside and put a battery tea light inside.",
            },
        ],
    },
    {
        "_id": "plastic_other",
        "disposal": {
            "bin": "Check whether the plastic is rigid or flexible",
            "instructions": (
                "For rigid plastic, empty and rinse it before using NYC metal, "
                "glass, plastic and carton recycling. Keep plastic bags and film "
                "out of household recycling. Only clean, dry bags or film of "
                "types accepted by the collection site may go to a participating "
                "store drop-off. Check the site's accepted-item list first; not "
                "all film is accepted."
            ),
        },
        "crafts": [
            {
                "title": "Supply organizer",
                "description": "If it is a clean, rigid container, use it to sort beads or buttons.",
            },
            {
                "title": "Packing cushion",
                "description": "If it is a clean, dry bag or film, bunch it loosely to cushion items in a shipping box.",
            },
        ],
        "item_overrides": {
            "plastic_bag": {
                "disposal": {
                    "bin": "Store drop-off for accepted bags and film",
                    "instructions": (
                        "Keep plastic bags and film out of household recycling. "
                        "Take only clean, dry types accepted by the collection "
                        "site to a participating store drop-off. Check markings, "
                        "condition and the site's accepted-item list: a photo "
                        "cannot confirm resin type or cleanliness, and not all "
                        "film is accepted. If it is not accepted, follow local "
                        "trash guidance."
                    ),
                },
                "crafts": [
                    {
                        "title": "Packing cushion",
                        "description": "If the bag or film is clean and dry, bunch it loosely to cushion items in a shipping box.",
                    },
                    {
                        "title": "Packing wrap",
                        "description": "If the bag or film is clean and dry, wrap it around shoes or other non-food items when packing.",
                    },
                ],
            },
        },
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
