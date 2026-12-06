# UrbanSynth: Synthetic Urban Street-View Data Generator

**CO3059 Computer Graphics, Assignment 2 (HCMUT, Semester I 2026–2027)**

Students: Ly Tran Tan (2353077), Lam My Phuong (2352950) · Report: [`report/report.pdf`](report/report.pdf)

UrbanSynth renders randomised (or hand-arranged) **urban street scenes** with a hand-written
**modern OpenGL 3.3 core / GLSL 330** pipeline. For every frame it exports pixel-aligned
ground truth for **vehicle / road-user detection, instance segmentation and monocular depth
estimation**, the perception tasks of an autonomous-driving stack.

![modalities](report/figures/modalities.jpg)

## Features

| Requirement (assignment spec) | Implementation |
|---|---|
| Load objects from `.obj` / `.ply` | Own vectorised OBJ+MTL parser and ASCII/binary PLY parser ([`urbansynth/loaders.py`](urbansynth/loaders.py)) with a binary parse cache; 36 models: **19 downloaded** (Free3D, Renderpeople, Stanford Bunny; two FBX downloads converted to OBJ by our own `tools/fbx2obj.py`) and 17 procedural entries |
| Multiple object categories | cars (Mercedes GLS, Ford Mustang, vintage roadster), DAF truck, midibus, BMX, scooter, people (2 Renderpeople scans + procedural standing / walking / rider), traffic light, 4 traffic signs, 7 Free3D trees, 3 Free3D buildings, Stanford Bunny statue; plus road, sidewalk, photo-textured facade blocks, lamps |
| Lighting, textures, camera settings | Blinn-Phong + hemispheric ambient, 4096² PCF shadow map, night street lamps, fog, ACES tone mapping, sRGB textures with mip-maps; 6 time-of-day presets; dashcam / CCTV / drone camera rigs |
| Random **or** manual arrangement | Procedural generator with domain randomisation ([`generator.py`](urbansynth/generator.py)), hand-written scene files ([`configs/scenes`](configs/scenes)) and an interactive editor ([`viewer.py`](urbansynth/viewer.py)) |
| RGB image | 4× MSAA beauty pass, PNG/JPG |
| 2D boxes + class labels | Tight boxes from the per-pixel instance-id buffer: **COCO JSON** and **YOLO TXT** |
| Instance segmentation | COCO polygons (or RLE), YOLO-seg polygons, 16-bit instance PNG, semantic PNG |
| Depth | Metric z-depth (float32 `.npz`), 16-bit PNG (KITTI ×256), visualisation, optional point cloud `.ply` |
| Metadata | Per-frame JSON: K, extrinsics (OpenCV + OpenGL), lighting, every object's 3D pose, size, velocity, occlusion, truncation, distance; `objects.csv`, `frames.csv` |
| Optional: tracking | Dynamic sequences with a car-following simulator, persistent track ids, MOTChallenge `gt.txt` |
| Optional: captioning | 3 template captions per image (COCO captions JSON + JSONL) |
| Optional: vary lighting / cameras / backgrounds | Time of day, sun direction, clouds, fog, exposure, sensor noise, 5 photographic facades (ambientCG, CC0), 2 paving textures, building layout |
| Label correctness | `python main.py validate <dataset>` cross-checks every label file and back-projects road pixels to the ground plane |

## Installation

Requires Python 3.10+ and an OpenGL 3.3 capable GPU/driver.

```bash
git lfs install                                              # the Mustang OBJ (112 MB) is stored with Git LFS
git clone https://github.com/myphuong0309/261-computer-graphics-assignment2.git urbansynth
cd urbansynth
conda create -n cg python=3.12 -y && conda activate cg      # or: python -m venv .venv
pip install -r requirements.txt
```

All models and photo textures are included in the repository, so no extra download is needed;
`tools/import_textures.py` only re-fetches the textures from ambientCG.

Only the libraries allowed by the assignment are used: `glfw`, `PyOpenGL`, `numpy`,
`opencv-python`, `Pillow`.

* **Linux / Wayland:** the package selects pyGLFW's X11 build (XWayland) and PyOpenGL's GLX
  platform automatically. Override with `PYGLFW_LIBRARY_VARIANT=wayland`.
* **Headless server:** `xvfb-run -s "-screen 0 1920x1080x24" python main.py generate ...`
* **VS Code installed as a snap:** its integrated terminal exports GTK/GIO variables of the snap
  (`GSETTINGS_SCHEMA_DIR`, `GIO_MODULE_DIR`, ...) that can crash GLib inside GLFW. Run from a normal
  terminal, or `env -u GSETTINGS_SCHEMA_DIR -u GIO_MODULE_DIR -u GTK_PATH python main.py ...`.
* A system `libglfw` 3.4 would pick Wayland/EGL; `gl_context.py` requests the X11 platform explicitly.

## Quick start

```bash
python main.py viewer                                   # interactive viewer / editor (random street)
python main.py viewer --scene configs/scenes/rush_hour_red_light.json

python main.py generate --config configs/default.json --validate    # 100 static images
python main.py generate --config configs/sequence.json --validate   # 4 video clips x 40 frames + tracks
python main.py generate --num 20 --out output/quick --width 960 --height 540

python main.py render-scene configs/scenes/*.json --out output/manual_scenes
python main.py random-scene --seed 3 --save my_scene.json             # full scene dump to edit by hand
python main.py validate output/urban_street_static
python main.py panels output/urban_street_static                      # RGB|depth|seg|overlay figures
python tools/import_textures.py                                       # fetch + prepare the CC0 photo textures
python main.py build-assets                                           # re-author the procedural assets
python tools/inspect_model.py some_download.obj --false-color         # inspect a model before adding it
python tools/fbx2obj.py model.fbx model_from_fbx.obj                  # FBX (binary or ASCII) -> OBJ + MTL
```

Speed on an RTX 3060 at 1280×720 (5–11 M triangles per scene before culling):

* rendering alone, frames back to back: ~40 ms per frame;
* inside the generator: ~0.1 s per frame for rendering + read-back (the GPU clocks down while the CPU compresses files),
  ~0.8 s per frame including PNG/NPZ compression and all label files;
* interactive viewer: 20–30 fps.

## Viewer controls

| Keys | Action |
|---|---|
| `1`–`5` | View RGB / depth / semantic / instance / labels (boxes + masks) |
| `W A S D`, `Q E`, `Shift` | Fly the camera, down / up, faster |
| Right-mouse drag, arrow keys (nothing selected) | Look around |
| Mouse wheel | Field of view |
| Left click | Select an object (GPU picking from the label buffer) |
| Arrows (object selected), `[` `]`, `Delete` | Move / rotate by 15° / delete the selected object |
| `B`, then `N` or middle click | Choose a class and add it at the mouse cursor |
| `R` / `T` / `C` / `G` | New random scene / time of day / camera rig / fog |
| `Space` | Play / pause traffic simulation |
| `P` / `K` / `F12` | Save labelled sample (`output/viewer_captures`) / save scene JSON / screenshot |
| `H`, `Esc` | Toggle help, quit |

## Dataset layout

All modalities share a file stem (`000042`, `seq001_00017`, ...):

```
output/urban_street_static/
├── images/            RGB
├── labels/            YOLO detection      (class cx cy w h, normalised)
├── labels_seg/        YOLO segmentation   (class x1 y1 x2 y2 ..., normalised)
├── annotations/       instances_{train,val}.json (COCO), captions_{train,val}.json
├── depth/             float32 metres (np.load(f)['depth']), 0 = sky
├── depth_png16/       uint16 PNG, metres = value/256 (KITTI convention)
├── depth_vis/         visualisation
├── semantic/          uint8 class ids        semantic_color/  colour version
├── instance/          uint16 class*1000+k    instance_color/  colour version
├── vis/               boxes + masks overlay
├── metadata/          per-frame JSON (camera K/pose, lighting, objects)
├── scenes/            per-frame re-renderable scene JSON
├── pointclouds/       coloured .ply back-projected from depth (every N frames)
├── tracking/<seq>/gt/gt.txt   MOTChallenge tracks (sequence mode)
├── objects.csv  frames.csv  captions.jsonl  classes.json  dataset_info.json
└── data.yaml  train.txt  val.txt          Ultralytics YOLO training config
```

Train YOLO directly: `yolo detect train data=output/urban_street_static/data.yaml`.

### Classes

The taxonomy is defined in [`urbansynth/classes.py`](urbansynth/classes.py) and exported as `classes.json`.
Colours follow Cityscapes (`static` uses CARLA's colour).

**Thing classes**: 2D boxes, instance masks, COCO/YOLO annotations and track ids.

| YOLO id | COCO id | Semantic id | Class | Extra attributes |
|---|---|---|---|---|
| 0 | 1 | 7 | `car` | `lane`, `parked` |
| 1 | 2 | 8 | `bus` | `lane` |
| 2 | 3 | 9 | `truck` | `lane` |
| 3 | 4 | 10 | `motorcycle` | `has_rider` |
| 4 | 5 | 11 | `bicycle` | `parked`, `has_rider` |
| 5 | 6 | 12 | `person` | `role` (pedestrian / rider), `crossing` |
| 6 | 7 | 13 | `traffic_light` | `state` (red / yellow / green) |
| 7 | 8 | 14 | `traffic_sign` | `sign_type` |

**Stuff classes**: semantic mask only.

| Semantic id | Class | Contains |
|---|---|---|
| 0 | `sky` | background sky |
| 1 | `road` | asphalt, lane markings, crosswalk |
| 2 | `sidewalk` | sidewalks |
| 3 | `building` | facade blocks and downloaded buildings |
| 4 | `vegetation` | trees, planters |
| 5 | `terrain` | ground / grass |
| 6 | `pole` | street lamps; poles of traffic lights and signs (so their boxes cover only the signal head or sign face) |
| 15 | `static` | statue (Stanford Bunny) and its plinth |

## Configuration

[`configs/default.json`](configs/default.json) overrides the defaults in
[`urbansynth/config.py`](urbansynth/config.py): image size, MSAA, camera-rig weights and ranges,
time-of-day weights, fog probability, street layout, class weights, traffic density,
pedestrian counts, label filters (`min_visible_pixels`, `min_box_size`, `max_occlusion`, polygon tolerance,
`polygon` or `rle`) and export switches.

### Hand-arranged scenes

```json
{
  "street": {"seed": 21, "time_of_day": "morning", "crosswalk": -20.0, "light_state": "red", "random_traffic": false},
  "camera": {"mode": "dashcam", "position": [2.2, 1.5, 1.0], "yaw": 1.5, "pitch": -4.0, "fov_y": 62},
  "objects": [
    {"model": "motorcycle_scooter", "position": [0.8, 0, -16.3], "yaw": 2},
    {"model": "car_mustang", "position": [-1.75, 0, -42.0], "yaw": 180, "speed": 9, "tints": {"Gloss_Red": [0.9, 0.1, 0.1]}}
  ]
}
```

World frame: metres, +Y up, the road runs along Z, ego lanes at x = 1.75 / 5.25 drive towards -Z,
oncoming lanes at x = -1.75 / -5.25. Two-wheelers get a helmeted rider automatically.

### Using downloaded models (Free3D, CGTrader, Sketchfab, ...)

1. Copy the `.obj` (+ `.mtl`, textures) or `.ply` into its own folder under `assets/models/downloaded/`.
   Other formats are converted first: `python tools/fbx2obj.py IN.fbx OUT.obj` (binary or ASCII FBX 7.x).
2. Look at it: `python tools/inspect_model.py FILE --false-color` prints the index forms, polygon
   sizes, objects and materials the loader found (with warnings such as a missing MTL) and renders six
   views with one colour per material. `--options '{...}'` previews a manifest entry before you write it.
3. Add an entry to `assets/models/manifest.json`, e.g. (the real Mustang entry, shortened):

```json
"car_mustang": {"file": "downloaded/free3d/ford_mustang/Mustang 13.04.2021 Compressed.obj", "class": "car",
  "select": {"exclude_objects": ["Bolt*", "Background*", "alights*", "Light*", "Arches*"]},
  "fit": {"length": 4.79}, "recenter": true,
  "materials": {"Gloss_Red": {"kd": [0.7, 0.06, 0.06], "ks": [0.55, 0.55, 0.55], "ns": 90},
                "Windows.001": {"role": "glass"}, "White_Light.*": {"ke": [0.9, 0.88, 0.8], "role": "headlight"}},
  "tints": {"Gloss_Red": "car_paint"},
  "source": {"origin": "Free3D", "title": "Ford Mustang", "licence": "Free3D free model, personal use"}}
```

| Option | Effect |
|---|---|
| `select` | keep part of the file: `include_/exclude_objects`, `include_/exclude_materials` (glob patterns), `region` (box on triangle centroids) |
| `assign_materials` | `{object glob: material}`: split a single-material model into parts (e.g. tyres vs. frame) |
| `up_axis`, `rotate_y_deg` | which source axis is up; yaw so that the model faces -Z |
| `fit` / `scale` | uniform scale to a real size (`{"length": 4.8}`, `height`, `width`) or a factor |
| `recenter` | footprint centre to the origin, lowest point to y = 0 |
| `flip_v` | textures authored with V pointing down |
| `materials` | `{glob: {kd, ks, ke, ns, opacity, role, map_kd, uv_mode}}` - fix or restore materials; `uv_mode: "box"` projects a texture onto UV-less meshes |
| `tints`, `part_labels`, `seat`, `role`, `footprint` | per-instance colour palettes, part classes, rider seat, generator role, trunk footprint |

The generator picks every model of a class (and role) at random.

## Project structure

```
main.py                     CLI
urbansynth/
  loaders.py                OBJ/MTL + PLY parsers
  assets.py                 manifest, palettes, lazy mesh loading
  scene.py                  Scene / SceneObject / Camera (K, extrinsics) / Environment + JSON I/O
  generator.py              procedural street + traffic + lighting + camera rigs, traffic simulation
  gl_context.py shader.py gpu.py    GLFW context, GLSL programs (#include), VAOs, textures, FBOs
  renderer.py               shadow / sky / MSAA beauty / MRT label / occlusion-query passes
  shaders/*.vert|frag|glsl  GLSL 330 shaders
  labels.py                 boxes, polygons, RLE, occlusion, truncation, semantic/instance maps
  exporters.py              COCO, YOLO, depth, masks, metadata, CSV, captions, MOT, point clouds
  captions.py visualize.py validate.py viewer.py pipeline.py
tools/build_assets.py       authors the procedural OBJ/PLY/PNG assets, composes the road texture, merges the manifest
tools/import_textures.py    downloads and prepares the CC0 photo textures (ambientCG)
tools/inspect_model.py      inspects / previews a downloaded model and a manifest entry
tools/fbx2obj.py            FBX (binary / ASCII 7.x) -> OBJ + MTL converter
tools/make_report_figures.py  every figure, table and number of the report from the generated datasets
tools/make_slide_figures.py renders the mechanism figures (render passes, amodal area, back-projection, ...)
configs/                    default.json, sequence.json, scenes/*.json
assets/models, assets/textures
report/report.tex, report/report.pdf, report/figures/
slide/slides.pdf            presentation slides
```

## Assets and licences

| Source | Files | Used as | Licence |
|---|---|---|---|
| [Free3D](https://free3d.com) | `assets/models/downloaded/free3d/`: Mercedes-Benz GLS 580 (FBX converted), Ford Mustang, Roadster, DAF truck, bus, BMX, trees pack (7 trees), apartment block (FBX converted), Standart House, tower | cars, truck, bus, bicycle, vegetation, buildings | Free3D free models (personal / non-commercial use) |
| [Renderpeople](https://renderpeople.com/free-3d-people/) | `assets/models/downloaded/renderpeople/`: Mei, Dennis (30k OBJ + 2K diffuse) | walking pedestrians | Renderpeople EULA - the model files may not be redistributed on their own (keep them out of a public repository) |
| [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/) | `assets/models/downloaded/stanford/bunny/bun_zipper.ply` | statue on a plinth (class `static`) | free for research, credit Stanford Computer Graphics Laboratory |
| [ambientCG](https://ambientcg.com) | `assets/textures/downloaded/`: 5 facades, asphalt, 2 paving stones, grass, concrete | buildings, road base, sidewalks, terrain, plinth | CC0 1.0 (public domain) |
| `tools/build_assets.py` | people, scooter, traffic light, signs, street lamp, planter, building / sidewalk / road / crosswalk / ground primitives, sign faces, lane markings, bus livery | everything no download covers | ours |

Downloaded files are kept unmodified; all fixes (removed studio objects, scale, orientation,
restored materials, UV flips) are declared in the manifest and applied at load time. The only derived
files are the `*_from_fbx.obj/.mtl` written by `tools/fbx2obj.py` next to the FBX they come from (the
renderer loads only OBJ/PLY). Unused downloads: the McLaren Senna archive (`.blend` only) and the
Renderpeople *Fabienne & Percy* scan (two people in one mesh, which cannot get two instance labels).

**Repository notes.** GitHub rejects files above 100 MB, so the 112 MB Mustang OBJ is stored with
Git LFS (see `.gitattributes`); run `git lfs install` before cloning. The Renderpeople EULA does not allow
redistributing the scans on their own, so `assets/models/downloaded/renderpeople/` must not be in a public
repository. Without it the program still runs: `AssetLibrary` skips downloaded entries whose file is
missing and the generator samples the remaining people. `assets/.cache/` and `output/` are generated
and git-ignored.
