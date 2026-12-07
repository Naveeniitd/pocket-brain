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
