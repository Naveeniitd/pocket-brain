# Pocket Brain

**Project page with pictures and videos: https://naveeniitd.github.io/pocket-brain/**

**An AI pet robot whose head and brain is the iPhone in your pocket.**

A small wheeled body with one hand. The phone is its face, eyes, ears, voice and fast brain; a laptop on the same
Wi-Fi is its slow brain; a small ESP32 board drives the motors. It talks (English and Hindi), shows feelings, looks
at its person, remembers them between days, and uses its hand.

[![The robot design](docs/robot-3d.png)](https://naveeniitd.github.io/pocket-brain/viewer/)

**Interactive 3D model: https://naveeniitd.github.io/pocket-brain/viewer/** (turn it, move the joints, hide part groups)

> **Status.** The pet's mind runs on a real iPhone 16 Pro and is measured below. The body is designed and validated in
> simulation; results from simulation are marked as such. Hardware integration is in progress.

## Why this is interesting

A current phone already carries what a small robot needs and what hobby robots usually lack: two good cameras,
LiDAR, position tracking, microphones, a speaker, a screen, and a chip that runs neural networks at tens of
frames a second. The robot body then only needs motors and a cheap board. The questions this project works on:

1. **How far can a phone go as a robot's brain**, and what should move to a bigger computer nearby?
2. **Can the brain be built in layers like an animal's** — fast, small, always-on parts that wake slow, big,
   clever parts only when needed — and does that measurably save time, heat and battery without missing anything?
3. **Can it feel alive?** Answering before you have finished your sentence, reacting with its face in under half
   a second, knowing when you have stopped talking.

## The brain, in layers

```mermaid
flowchart LR
  subgraph Body
    R["0 Reflex<br/>ESP32, no model<br/>&lt; 20 ms"]
    K["5 Skill<br/>arm + wheels"]
  end
  subgraph iPhone
    S["1 Senses<br/>face, turn end, depth<br/>10-60 times a second"]
    G["2 Gate<br/>is anything worth<br/>waking up for?"]
    F["3 Fast mind<br/>face reaction, small models<br/>0.2-1 s"]
    M["6 Memory<br/>the person, the place"]
  end
  subgraph Laptop
    B["4 Slow mind<br/>one model that talks and sees<br/>1-3 s"]
  end
  S --> G --> F --> B
  G --> B
  B --> K
  F --> K
  S --> R
  M <--> B
```

Each layer runs at its own pace and logs its own delay.

## Results

All numbers are measured on the real phone unless marked simulated or compiled.

| What | Result |
|---|---|
| Voice on the phone (Kokoro, Core ML) | first sound 0.4-0.5 s after the text exists |
| Knowing you have finished speaking (sound model + word check) | finished sentences ended in 0.36-0.86 s (7 of 7); unfinished ones kept open 4 of 5 |
| Answering early (the laptop is asked again on every new word you say) | last word to first sound: 2.95 s -> 1.55 s on simulated speech |
| Face reacts before the words | feeling known about 0.4-0.5 s after the question |
| Phone to laptop link over Wi-Fi | adds 28 ms (median) |
| Talking, end to end | last word to first sound 1.6-1.8 s |
| Seeing, end to end (one camera picture goes with the question) | 2.0-3.4 s; answers matched the pictures |
| Real 17-turn conversation | 16 of 17 turns ended by the model; median 2.07 s to first sound |
| Phone points, simulated arm picks (phone camera looks at the simulator) | 9 of 10 picks; whole spoken-command chain 9 of 10 tasks |
| Point at a named thing in the robot's own view (simulator pictures of scanned real things, 12 scenes) | phone model 12 of 12 (2.2 s), laptop model 12 of 12 (1.7 s); with plain shapes it was 5 and 6 of 12 |
| Recovery after one slow laptop answer (staged 6 s, typed test) | 11 of 12 lines answered by the laptop brain |
| Desk-edge reflex (motor-board C code run inside the simulation; modelled sensors) | 200 unsafe commands: 174 leave the desk without the reflex, 0 with four look-down sensors |
| Motor-board control loop with the simulated robot as its body (command frames, speed cap, reflex; modelled sensors) | 0 of 200 unsafe commands leave the desk; wheels at rest within 0.32 s of a link drop (20 of 20); requests above the 0.26 m/s cap never exceed it |
| Bluetooth link, phone to a stand-in board on a laptop (3 runs of 60 s, real radio) | 100 % of command frames accepted; round trip median 50 ms, 95th percentile 82-85 ms; a staged 1 s silence stops the wheels |
| Command link parser (no hardware) | 0 of 995 corrupted frames accepted; 99.5 % of 19,005 intact frames accepted |
| Room copy for the simulator from one phone scan (one indoor room; simulated robot) | camera poses agree with LiDAR depth to 0.39 cm (median); 20 of 20 drives without entering walls or furniture; splat views 24.2 dB PSNR on held-out photos |
| Narrower body: arm mount 35 mm from the centre line instead of 70 (CAD and simulator share the sizes; simulated robot) | width 222 -> 210 mm; clear pick spots 58 -> 66; 60 of 60 things picked, carried and put down; still crosses 3 mm cables and steps; 0 of 200 unsafe commands leave the desk |
| Motor-board program for the ESP32 (Bluetooth LE + control loop; compile check only) | 604 kB of 1,311 kB program flash (46 %), 37 kB of 328 kB RAM (11 %) |
| Servo bus code for the motor board (protocol test, no hardware) | 17 of 17 published reference packets reproduced byte for byte; 0 of 1500 corrupted replies accepted on an emulated bus |
| Arm reach in simulation | 0.1-0.4 mm error inside the usable area |

![The pet's faces](docs/pet-faces.png)

### Choosing the slow brain

Same 23 lines (English, Hindi, mixed, facts, memory, commands) and the same pictures, on a 24 GB MacBook:

| Model | Right answers | Hindi written in Hindi script | First sentence | Fits in memory |
|---|---|---|---|---|
| gemma4:12b (**kept**) | 13 of 16 scored (1 real miss) | 8 of 8 | 534 ms | yes |
| gemma4:26b | 15 of 16 | 8 of 8 | 647 ms | no, 10 GB pushed to disk |
| qwen3.5:9b | 14 of 16 | 0 of 8 | 427 ms | yes |

One run per model and a word-match scorer: good enough to choose, not a benchmark.

### Pointing, on public benchmarks

The slow brain must point at things for the hand. Measured on public data, one run, 100 questions per set,
score = share of answered points inside the hand-made mask, 95 % interval in brackets:

| Benchmark | Our gemma4:12b on a MacBook | Published on the dataset card |
|---|---|---|
| RefSpatial-Bench, Location (point at a named thing) | **56.0** (47-66) | Gemini-2.5-Pro 46.96, RoboRefer-8B 52.00, RoboPoint 22.87 |
| RefSpatial-Bench, Placement (point at free space) | 14.0 (8-21) | Gemini-2.5-Pro 24.21, RoboRefer-8B 53.00, RoboPoint 9.27 |

The same model scored 25.5 on Location when asked in the dataset's default wording: asking in the format the model was trained on
doubled the score. Finding free space is clearly weak. Published numbers come from other people's runs and are not re-measured here.

## Scope and limitations

- Conversation and manipulation are evaluated separately; the end-to-end spoken-command pipeline is validated in simulation.
- Motor-board firmware (reflex, servo bus, command link, control loop) is verified in simulation and by protocol tests; hardware-in-the-loop validation is pending.
- The ESP32 program is compiled but not run on a board; its hardware outputs are disabled until the pin assignment is verified on the board.
- The printed frame is checked in simulation; fasteners and cable routes are not modelled yet, the hand is a stand-in shape, and servo and other bought-part dimensions (seller figures or estimates) are to be confirmed by measurement before fabrication.
- The parked arm sits low at the front right while the path planner treats the body as round: in simulation it nudged 3 of 12 other items on a crowded table. A full reverse with a load held at full reach tips the simulated robot onto its hand.
- Splat rendering of a scanned room reaches 24.2 dB PSNR on held-out photos, below the 25 dB target.
- Pointing is evaluated on a public benchmark and on rendered scenes of scanned objects; free-space pointing is the weakest result.
- Spoken interruption (barge-in) is not supported.
- Language can carry over from the previous turn in mixed English/Hindi conversations.

## The body

220 x 208 x 275 mm, two driven wheels, a turning and nodding head that holds the phone, one arm with a small hand,
edge sensors that look down at the desk. Sizes live in one place ([cad/frame_parts.py](cad/frame_parts.py)); the
simulator carries the same solids, so clearance and stability are tested before fabrication.

- Simulator (MuJoCo): [sim/robot_v3.py](sim/robot_v3.py); stress tests (brake, slope, bump, desk edge, shove):
  [sim/test_stress.py](sim/test_stress.py)
- Printed frame, 8 parts, as code: [cad/](cad/), output in [cad/out/](cad/out/)
- Interactive 3D model in the browser: [docs/viewer/](https://naveeniitd.github.io/pocket-brain/viewer/), made by
  [cad/show_viewer.py](cad/show_viewer.py) from the CAD parts and the simulator's joints and poses;
  [cad/test_viewer_data.py](cad/test_viewer_data.py) checks it against the simulator on every push
- Videos: [fetch and carry in a photographed room](docs/sim-objects-room.mp4), [the same in the plain scene](docs/sim-objects.mp4), [small crowded table](docs/sim-small-desk.mp4),
  [vision loop](docs/sim-loop-v3.mp4), [head following a person](docs/sim-smart-head.mp4)

![Old renderer, new renderer, the same scene in a photographed room](docs/sim-render-compare.png)

The simulator can draw any scene inside a photographed room with an oak desk (`ROBOT_SCENE=room`, [sim/render_real.py](sim/render_real.py)):
left the old renderer, middle MuJoCo's physically based renderer, right the room. The things on the desk are still plain shapes.

## Method

The full register of experiments, including those whose claims were not met, is in
[docs/experiments/README.md](docs/experiments/README.md).

- Each experiment is specified before it runs: the question, a claim with a number, the result that would falsify it, the
  baseline and the number of runs.
- Results are compared against a baseline under the same conditions and reported with their spread.
- Public datasets are used for benchmarks where one fits; synthetic scenes and simulated results are labelled as such.
- Firmware is written without hardware dependencies so the same source runs on the board and in tests; these tests run on
  every push ([.github/workflows/check.yml](.github/workflows/check.yml)).

## Repository map

| Folder | What is in it |
|---|---|
| `app/` | The iPhone app (Swift): the pet (`Pet*.swift`), the voice (`Kokoro/`), cameras, LiDAR, logging |
| `tools/` | Build and run on the phone, the laptop brain server, tests and benchmarks |
| `sim/` | The simulated robot and its tests |
| `cad/` | The printed frame and the whole-robot model, as code |
| `firmware/` | Motor-board code (reflex layer, servo bus, command link, control loop) and its tests; `firmware/esp32/` builds it for the board with Bluetooth LE |
| `docs/` | Project page, figures, videos and the interactive 3D model (`docs/viewer/`) |

## Running it

You need a Mac with Xcode, an iPhone with LiDAR, and [Ollama](https://ollama.com) for the laptop brain. Models
are not in this repository; [THIRD_PARTY.md](THIRD_PARTY.md) lists where they and the third-party code come from.
Copy `tools/config.example.sh` to `tools/config.local.sh` and put in your phone's ID, set your own signing team
in Xcode, then:

```bash
tools/pet/run_mac_brain.sh
```

Firmware tests need only Python and a C compiler. One command runs all of them (the same command runs on every push):

```bash
tools/check.sh
```

The board program builds with [PlatformIO](https://platformio.org) (a compile check also runs on GitHub when firmware changes):

```bash
pio run -d firmware/esp32
```

Contributions: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence and credits

The iPhone app started from Apple's FastVLM demo app and keeps Apple's licence files in `app/`. The voice code in
`app/RobotBrain/Kokoro/` comes from speech-swift under its own licence. Everything third-party is listed in
[THIRD_PARTY.md](THIRD_PARTY.md). The original parts of this repository are released under the [MIT License](LICENSE).
