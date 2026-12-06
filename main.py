#!/usr/bin/env python3
"""UrbanSynth command-line interface.

  python main.py viewer   [--scene FILE] [--seed N]            interactive OpenGL viewer / scene editor
  python main.py generate [--config FILE] [--num N] [--out DIR] batch dataset generation (static or sequence)
  python main.py render-scene FILE [FILE ...] [--out DIR]       render user-arranged scene JSON files
  python main.py random-scene --seed N --save FILE              dump a random scene to JSON (to edit by hand)
  python main.py validate DIR                                   check labels/geometry of a generated dataset
  python main.py panels DIR [--count N]                         RGB | depth | segmentation | overlay figures
  python main.py build-assets                                   (re)author the OBJ/PLY/PNG asset library
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def cmd_generate(a):
    from urbansynth.config import load_config
    from urbansynth.pipeline import generate
    cfg = load_config(a.config, **{"num_images": a.num, "seed": a.seed, "output_dir": a.out,
                                    "image.width": a.width, "image.height": a.height})
    generate(cfg, cfg["output_dir"])
    if a.validate:
        from urbansynth.validate import validate
        validate(cfg["output_dir"])


def cmd_render_scene(a):
    from urbansynth.config import load_config
    from urbansynth.pipeline import generate
    cfg = load_config(a.config, **{"output_dir": a.out, "image.width": a.width, "image.height": a.height})
    generate(cfg, cfg["output_dir"], scene_files=a.files)


def cmd_random_scene(a):
    from urbansynth.assets import AssetLibrary
    from urbansynth.config import load_config
    from urbansynth.generator import StreetGenerator
    cfg = load_config(a.config)
    scene = StreetGenerator(AssetLibrary(), cfg).generate(a.seed)
    scene.save(a.save)
    print(f"saved {len(scene.objects)} objects to {a.save}")


def cmd_viewer(a):
    from urbansynth.config import load_config
    from urbansynth.viewer import run_viewer
    run_viewer(load_config(a.config), scene_file=a.scene, seed=a.seed, width=a.width, height=a.height,
               script=a.script)


def cmd_validate(a):
    from urbansynth.validate import validate
    res = validate(a.dataset, a.max_images)
    sys.exit(0 if res["passed"] else 1)


def cmd_panels(a):
    from urbansynth.tools_panels import make_panels
    make_panels(a.dataset, a.out, a.count, a.stems)


def cmd_build_assets(_):
    import runpy
    runpy.run_path(str(ROOT / "tools" / "build_assets.py"), run_name="__main__")


def main():
    p = argparse.ArgumentParser(description="UrbanSynth - synthetic urban street data generator (OpenGL/GLSL)")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate a dataset")
    g.add_argument("--config", default=str(ROOT / "configs" / "default.json"))
    g.add_argument("--num", type=int, help="number of images (static mode)")
    g.add_argument("--seed", type=int)
    g.add_argument("--out", help="output directory")
    g.add_argument("--width", type=int)
    g.add_argument("--height", type=int)
    g.add_argument("--validate", action="store_true", help="run the validator afterwards")
    g.set_defaults(func=cmd_generate)

    r = sub.add_parser("render-scene", help="render one or more scene JSON files")
    r.add_argument("files", nargs="+")
    r.add_argument("--config", default=str(ROOT / "configs" / "default.json"))
    r.add_argument("--out", default="output/manual_scenes")
    r.add_argument("--width", type=int)
    r.add_argument("--height", type=int)
    r.set_defaults(func=cmd_render_scene)

    rs = sub.add_parser("random-scene", help="write a random scene to JSON for manual editing")
    rs.add_argument("--seed", type=int, default=1)
    rs.add_argument("--save", required=True)
    rs.add_argument("--config", default=str(ROOT / "configs" / "default.json"))
    rs.set_defaults(func=cmd_random_scene)

    v = sub.add_parser("viewer", help="interactive viewer / editor")
    v.add_argument("--scene", help="scene JSON to open")
    v.add_argument("--seed", type=int, default=7)
    v.add_argument("--config", default=str(ROOT / "configs" / "default.json"))
    v.add_argument("--width", type=int, default=1280)
    v.add_argument("--height", type=int, default=720)
    v.add_argument("--script", help=argparse.SUPPRESS)      # automated demo (screenshots for the report)
    v.set_defaults(func=cmd_viewer)

    c = sub.add_parser("validate", help="validate a generated dataset")
    c.add_argument("dataset")
    c.add_argument("--max-images", type=int)
    c.set_defaults(func=cmd_validate)

    f = sub.add_parser("panels", help="make RGB|depth|seg|overlay figure panels")
    f.add_argument("dataset")
    f.add_argument("--out", default=None)
    f.add_argument("--count", type=int, default=6)
    f.add_argument("--stems", nargs="*")
    f.set_defaults(func=cmd_panels)

    b = sub.add_parser("build-assets", help="re-create assets/models and assets/textures")
    b.set_defaults(func=cmd_build_assets)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
