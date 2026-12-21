"""Count parts and summarize visible damage for DART Mobile."""
from washers import check_washer
from edges import check_edge

PARTS = ("bolt", "nut", "washer")


def inspect(image, detections):
    counts = dict.fromkeys(PARTS, 0)
    damage = dict.fromkeys(PARTS, 0)
    unclear = 0
    height, width = image.shape[:2]

    for part in detections:
        label = part["label"].lower()
        if label not in counts:
            continue

        left, top, right, bottom = map(round, part["box"])
        left, top = max(0, left), max(0, top)
        right, bottom = min(width, right), min(height, bottom)
        if right <= left or bottom <= top:
            continue

        counts[label] += 1
        # Leave some background around the part for the outline check.
        pad = max(6, round(0.15 * max(right - left, bottom - top)))
        crop = image[max(0, top - pad):bottom + pad,
                     max(0, left - pad):right + pad]

        if label == "washer":
            condition = check_washer(crop)["condition"]
        else:
            condition = check_edge(crop, label)["condition"]

        if condition == "damaged":
            damage[label] += 1
        elif condition == "uncertain":
            unclear += 1

    return counts, damage, unclear
