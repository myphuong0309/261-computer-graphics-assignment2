"""Template-based image captions (text-image pairs) generated from the scene metadata.

Because the generator knows every object, its position and the lighting, captions are
exact (no annotator noise): counts, spatial layout, traffic-light state, time of day.
"""
from __future__ import annotations

import numpy as np

PLURAL = {"car": "cars", "bus": "buses", "truck": "trucks", "motorcycle": "motorbikes", "bicycle": "bicycles",
          "person": "people", "traffic_light": "traffic lights", "traffic_sign": "traffic signs"}
SINGULAR = {"car": "a car", "bus": "a bus", "truck": "a truck", "motorcycle": "a motorbike", "bicycle": "a bicycle",
            "person": "a person", "traffic_light": "a traffic light", "traffic_sign": "a traffic sign"}
NUM = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
TOD = {"morning": "in the early morning", "noon": "at midday", "afternoon": "in the afternoon",
       "sunset": "at sunset", "overcast": "on an overcast day", "night": "at night"}
VIEW = {"dashcam": "from a car's dashboard camera", "cctv": "from an elevated traffic camera",
        "drone": "from a drone high above the street"}


def _count_phrase(cls, n):
    if n == 1:
        return SINGULAR[cls]
    return f"{NUM[n] if n < len(NUM) else n} {PLURAL[cls]}"


def _join(items):
    if not items:
        return ""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def make_captions(meta: dict, rng: np.random.Generator) -> list[str]:
    env = meta["environment"]
    cam = meta["camera"]
    objs = [o for o in meta["objects"] if o["annotated"]]
    counts: dict = {}
    for o in objs:
        counts[o["class"]] = counts.get(o["class"], 0) + 1
    tod = TOD.get(env["time_of_day"], "")
    weather = " in thick fog" if env["fog_density"] > 0.01 else ""
    view = VIEW.get(cam["mode"], "")
    vehicles = [c for c in ("car", "motorcycle", "bus", "truck", "bicycle") if counts.get(c)]
    veh_phrase = _join([_count_phrase(c, counts[c]) for c in vehicles]) or "no vehicles"

    riders = sum(1 for o in objs if o["class"] == "person" and o["attributes"].get("role") == "rider")
    walkers = counts.get("person", 0) - riders
    crossing = sum(1 for o in objs if o["class"] == "person" and o["attributes"].get("crossing"))

    s1 = f"A city street {view} {tod}{weather}, with {veh_phrase} on the road."
    parts = []
    if walkers:
        where = "crossing the road at the zebra crossing" if crossing and crossing == walkers else "on the sidewalks"
        parts.append(f"{_count_phrase('person', walkers) if walkers > 1 else 'a pedestrian'} {'is' if walkers == 1 else 'are'} {where}")
    if riders:
        n = NUM[riders] if riders < len(NUM) else str(riders)
        parts.append(f"{n} rider{'s are' if riders > 1 else ' is'} wearing {'helmets' if riders > 1 else 'a helmet'}")
    lights = [o for o in objs if o["class"] == "traffic_light" and o.get("state")]
    if lights:
        nearest = min(lights, key=lambda o: o["distance_m"])
        parts.append(f"the traffic light ahead shows {nearest['state']}")
    s2 = (_join(parts).capitalize() + ".") if parts else ""
    vlist = [o for o in objs if o["class"] in ("car", "bus", "truck", "motorcycle", "bicycle")]
    s3 = ""
    if vlist:
        n = min(vlist, key=lambda o: o["distance_m"])
        x = n["center_camera_cv"][0]
        where = f"about {n['distance_m']:.0f} m ahead" if abs(x) < 1.5 else \
            f"about {n['distance_m']:.0f} m away on the {'left' if x < 0 else 'right'}"
        s3 = f"The closest vehicle is {SINGULAR[n['class']]}, {where}."
    detailed = " ".join(s for s in (s1, s2, s3) if s)
    short = f"Urban traffic scene {tod} with {veh_phrase}."
    total = sum(counts.get(c, 0) for c in vehicles)
    templates = [f"{view.capitalize()}: a busy road with {total} vehicles and {counts.get('person', 0)} people.",
                 f"Street view {tod}{weather}; {veh_phrase}; {counts.get('traffic_sign', 0)} traffic signs visible."]
    return [detailed, short, templates[int(rng.integers(len(templates)))]]
