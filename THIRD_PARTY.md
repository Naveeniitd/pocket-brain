# Third-party code and models

None of this is stored in the repository (except where noted); each keeps its own licence.

## Code checked out into `vendor/` (not in git)
| What | From | Version used | Used for |
|---|---|---|---|
| ml-fastvlm | https://github.com/apple/ml-fastvlm | 6f7b131 | the demo app this app started from; reference copy |
| mlx-swift-lm | https://github.com/ml-explore/mlx-swift-lm | d8d2de2 (pinned in the Xcode project) | running vision-language models on the phone |
| mujoco_menagerie | https://github.com/google-deepmind/mujoco_menagerie | 526cc49 | SO-101 arm model for the first simulator |
| speech-swift | https://github.com/soniqo/speech-swift | 8effd8f | Kokoro voice code (a copy is in `app/RobotBrain/Kokoro/`, with its licence file) |

## In the repository
- `app/` began as Apple's FastVLM demo app: Apple's licences are `app/LICENSE-apple-code` and `app/LICENSE-apple-model`.
- `app/RobotBrain/Kokoro/`: from speech-swift, licence in `app/RobotBrain/Kokoro/LICENSE-speech-swift.txt`.

## Models (downloaded separately, never committed)
| Model | Where it runs | Used for |
|---|---|---|
| gemma4:12b (Ollama library) | Mac | the slow brain: talking and seeing |
| LFM3-VL-2B-MLX-4bit | phone | pointing at things |
| Kokoro (Core ML) | phone | the voice |
| Smart Turn v3.2 (Core ML) | phone | knowing when a spoken turn has ended |
| Apple's on-device text model and speech recogniser | phone | fallback answers, hearing |


## Pictures used by the simulator (in `sim/assets/polyhaven/`, licence CC0, from polyhaven.com)
| File | What | Used for |
|---|---|---|
| `small_empty_room_1_1k.hdr` | panorama photo of an empty room with a window | lights the simulated scene and is its background |
| `oak_veneer_01_{diff,nor_gl,rough}_1k.jpg` | oak veneer surface (colour, bumps, roughness) | the desk |

## Scanned objects (downloaded by `tools/sim/get_scanned_objects.sh`, not in this repository)
28 objects from Google Scanned Objects (Google Research, CC BY 4.0), in the MuJoCo form made by Kevin Zakka:
https://github.com/kevinzakka/mujoco_scanned_objects (commit 6ff8d27). The picture `docs/sim-scanned-objects.jpg` shows them.

## 3D furniture models (Objaverse 1.0, downloaded by `tools/world/similar_world.py`, not in this repository)
Objaverse 1.0 (https://huggingface.co/datasets/allenai/objaverse, ODC-By 1.0); only models whose own licence is CC-BY 4.0 or
CC0 are used. The clean room's picture `docs/clean-room-light.jpg` and film `docs/sim-clean-room.mp4` show these six, each
licensed CC-BY 4.0 and scaled and placed by `tools/world/clean_room.py`:
| Model | Author | Link |
|---|---|---|
| Bed | rizkikinur | https://sketchfab.com/3d-models/d7fcaa3e8c844418a38b721c325bb2af |
| Square Table | LeighIria | https://sketchfab.com/3d-models/908d57cd384c4f7986741724bac5a005 |
| low-poly chair | zhannigo | https://sketchfab.com/3d-models/aed497978aa441499e49fc72cdefed2b |
| LPUVW | HannaPachurka | https://sketchfab.com/3d-models/da6d646358d1451fa751f1a9141290a3 |
| [CC0] Bookshelf with books | adadadad5252341 | https://sketchfab.com/3d-models/961af2daa6344e4fba0c7a4c92ff91f8 |
| 辦公桌 | s.r.sin | https://sketchfab.com/3d-models/7f92080d86484d81b8dd30317bb28586 |

Walls, doors, the window, curtains, the fan, the tube light and all textures of the clean room are made by
`tools/world/clean_room.py`.

## Tools used by the room and sound experiments (installed separately, never committed)
| What | From | Licence | Used for |
|---|---|---|---|
| pyroomacoustics 0.10.1 | https://github.com/LCAV/pyroomacoustics | MIT | simulated room sound (`sim/voice_room.py`) |
| 3dgrut (3DGUT) | https://github.com/nv-tlabs/3dgrut | Apache-2.0 | room splat training on a cloud GPU (`tools/cloud/`) |
| TRELLIS | https://github.com/microsoft/TRELLIS | MIT | image-to-3D container (`tools/cloud/trellis/`) |
| rembg | https://github.com/danielgatis/rembg | MIT | cut-out of an object in a photo |
