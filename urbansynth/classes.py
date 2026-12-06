"""Label taxonomy (Cityscapes-inspired) shared by every exporter.

* "Thing" classes are countable road users / traffic-control objects.  They get
  2D boxes, instance masks, COCO/YOLO annotations and track ids.
* "Stuff" classes (road, building, ...) only appear in the semantic mask.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LabelClass:
    name: str
    semantic_id: int          # value written into semantic/*.png
    color: tuple              # RGB used in semantic_color/*.png (Cityscapes palette)
    is_thing: bool
    coco_id: int = 0          # COCO category id (things only, 1-based)
    yolo_id: int = -1         # YOLO class index (things only, 0-based)
    supercategory: str = ""


CLASSES: list[LabelClass] = [
    LabelClass("sky", 0, (70, 130, 180), False),
    LabelClass("road", 1, (128, 64, 128), False),
    LabelClass("sidewalk", 2, (244, 35, 232), False),
    LabelClass("building", 3, (70, 70, 70), False),
    LabelClass("vegetation", 4, (107, 142, 35), False),
    LabelClass("terrain", 5, (152, 251, 152), False),
    LabelClass("pole", 6, (153, 153, 153), False),
    LabelClass("car", 7, (0, 0, 142), True, 1, 0, "vehicle"),
    LabelClass("bus", 8, (0, 60, 100), True, 2, 1, "vehicle"),
    LabelClass("truck", 9, (0, 0, 70), True, 3, 2, "vehicle"),
    LabelClass("motorcycle", 10, (0, 0, 230), True, 4, 3, "vehicle"),
    LabelClass("bicycle", 11, (119, 11, 32), True, 5, 4, "vehicle"),
    LabelClass("person", 12, (220, 20, 60), True, 6, 5, "human"),
    LabelClass("traffic_light", 13, (250, 170, 30), True, 7, 6, "traffic_control"),
    LabelClass("traffic_sign", 14, (220, 220, 0), True, 8, 7, "traffic_control"),
    # street furniture that fits no class above (statue + plinth); colour as CARLA's "Static"
    LabelClass("static", 15, (110, 190, 160), False),
]

BY_NAME = {c.name: c for c in CLASSES}
BY_SEMANTIC = {c.semantic_id: c for c in CLASSES}
THING_CLASSES = [c for c in CLASSES if c.is_thing]
BY_COCO = {c.coco_id: c for c in THING_CLASSES}
NUM_SEMANTIC = len(CLASSES)


def semantic_palette() -> "list[tuple]":
    """Palette indexed by semantic id (for colourising masks)."""
    pal = [(0, 0, 0)] * 256
    for c in CLASSES:
        pal[c.semantic_id] = c.color
    return pal


def coco_categories() -> list[dict]:
    return [{"id": c.coco_id, "name": c.name, "supercategory": c.supercategory} for c in THING_CLASSES]
