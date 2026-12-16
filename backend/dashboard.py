def get_stats(db):
    stats = {
        "scanned": 0,
        "recycled": 0,
        "repurposed": 0,
        "materials": {},
        "history": [],
    }
    materials = stats["materials"]
    scans = db.scans.find().sort([("scanned_at", -1), ("_id", -1)])

    for scan in scans:
        stats["scanned"] += 1
        material = scan["material"]
        materials[material] = materials.get(material, 0) + 1

        action = scan.get("action") or "Scanned"
        if action == "Recycled":
            stats["recycled"] += 1
        elif action == "Repurposed":
            stats["repurposed"] += 1

        if len(stats["history"]) < 5:
            stats["history"].append(
                {"item": scan["item"], "material": material, "action": action}
            )

    return stats
