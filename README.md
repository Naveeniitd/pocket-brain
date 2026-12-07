# Pocket Brain

[![check](https://github.com/Naveeniitd/pocket-brain/actions/workflows/check.yml/badge.svg)](https://github.com/Naveeniitd/pocket-brain/actions/workflows/check.yml)

**An AI pet robot whose head and brain is the iPhone in your pocket.**

A small wheeled body with one hand. The phone is its face, eyes, ears, voice and fast brain; a laptop on the same
Wi-Fi is its slow brain; a small ESP32 board drives the motors. It talks (English and Hindi), shows feelings, looks
at its person, remembers them between days, and uses its hand.

[![The simulated robot tidies small things into a row](docs/teaser.gif)](https://naveeniitd.github.io/pocket-brain/#films)

*Simulated, current body: tidying small things into a row in a photographed room, 1.5 times speed
([full film](docs/sim-objects-room.mp4)).*

**[Project page](https://naveeniitd.github.io/pocket-brain/)** |
**[Interactive 3D model](https://naveeniitd.github.io/pocket-brain/viewer/)** |
**[Experiment register](docs/experiments/README.md)** |
**[Room copy](#a-real-room-copied-into-the-simulator)** |
**[Films](#films)**

> **Status.** The pet's mind runs on a real iPhone 16 Pro and is measured below. The body is designed and tested in
> simulation; every result says where it was measured. Hardware integration is in progress.

## Why this is interesting

A current phone already carries what a small robot needs and what hobby robots usually lack: two good cameras,
LiDAR, position tracking, microphones, a speaker, a screen, and a chip that runs neural networks at tens of
frames a second. The robot body then only needs motors and a cheap board. The questions this project works on:

1. **How far can a phone go as a robot's brain**, and what should move to a bigger computer nearby?
2. **Can the brain be built in layers like an animal's** — fast, small, always-on parts that wake slow, big,
   clever parts only when needed — and does that measurably save time, heat and battery without missing anything?
3. **Can it feel alive?** Answering before you have finished your sentence, reacting with its face in under half
   a second, knowing when you have stopped talking.
4. **Can a body be designed by testing it first?** Every body change is run through the same simulated tests
   before anything is fabricated, and what gets better and what gets worse are both reported.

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

Every row says where it was measured. Methods, baselines and runs are in the [experiment register](docs/experiments/README.md).

**On the real phone**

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
| Recovery after one slow laptop answer (staged 6 s, typed test) | 11 of 12 lines answered by the laptop brain |
| Bluetooth link, phone to a stand-in board on a laptop (3 runs of 60 s, real radio) | 100 % of command frames accepted; round trip median 50 ms, 95th percentile 82-85 ms; a staged 1 s silence stops the wheels |
| Room copy for the simulator from one phone scan (one indoor room; simulated robot) | camera poses agree with LiDAR depth to 0.39 cm (median); 20 of 20 drives without entering walls or furniture; splat views 24.2 dB PSNR on held-out photos |

**In simulation, protocol tests and compile checks**

| What | Result |
|---|---|
| Narrower body: arm mount 35 mm from the centre line instead of 70 (CAD and simulator share the sizes) | width 222 -> 210 mm; clear pick spots 58 -> 66; 60 of 60 things picked, carried and put down; left wheel's share of the weight 6.4 -> 10.8 %; still crosses 3 mm cables and steps; 0 of 200 unsafe commands leave the desk ([what got worse](#the-body-designed-by-testing)) |
| Phone points, simulated arm picks (phone camera looks at the simulator) | 9 of 10 picks; whole spoken-command chain 9 of 10 tasks |
| Point at a named thing in the robot's own view (simulator pictures of scanned real things, 12 scenes) | phone model 12 of 12 (2.2 s), laptop model 12 of 12 (1.7 s); with plain shapes it was 5 and 6 of 12 |
| Desk-edge reflex (motor-board C code run inside the simulation; modelled sensors) | 200 unsafe commands: 174 leave the desk without the reflex, 0 with four look-down sensors |
| Motor-board control loop with the simulated robot as its body (command frames, speed cap, reflex; modelled sensors) | 0 of 200 unsafe commands leave the desk; wheels at rest within 0.32 s of a link drop (20 of 20); requests above the 0.26 m/s cap never exceed it |
| Command link parser (no hardware) | 0 of 995 corrupted frames accepted; 99.5 % of 19,005 intact frames accepted |
| Servo bus code for the motor board (protocol test, no hardware) | 17 of 17 published reference packets reproduced byte for byte; 0 of 1500 corrupted replies accepted on an emulated bus |
| Motor-board program for the ESP32 (Bluetooth LE + control loop; compile check only) | 604 kB of 1,311 kB program flash (46 %), 37 kB of 328 kB RAM (11 %) |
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

![Twelve simulated views from the robot's camera with scanned real things, with the points of both models](docs/e5-answers-scan.jpg)

From the robot's own low view: twelve simulator pictures of scanned real things, sent to the real phone. Red: the phone's model;
blue: the laptop's. Both were on the named thing 12 of 12 times (with plain shapes: 5 and 6 of 12;
[E5](docs/experiments/README.md#e5-pointing-at-scanned-real-objects-from-the-robots-view)).

## A real room, copied into the simulator

The phone's LiDAR, cameras and position tracking turn one walk through a real room into a world the simulator can use. The
robot then works in that copy, and the real brains, the phone's own model and the laptop's, answer as if they were on the robot.

1. **Walk**: the app records LiDAR depth frames, the phone's tracked pose and a 12 MP still at each step (561 stills in a 240 s walk).
2. **Check**: camera poses are checked against the LiDAR depth in photo pairs: median 0.42 cm (0.39 cm on the first walk).
3. **Mesh**: the depth frames are fused into one surface on a 2 cm grid ([tools/world/depth_to_mesh.py](tools/world/depth_to_mesh.py)),
   and each corner takes its colour from the photos that saw it (199,132 of 200,203 corners, a median of 12 photos each).
4. **Physics**: the mesh is only drawn; the robot touches 6,367 boxes on a 5 cm grid plus the floor
   ([tools/world/room_to_mujoco.py](tools/world/room_to_mujoco.py)).
5. **Test**: drives, jobs with the hand, body edge cases, and the real brains on the robot's camera view.

![A scanned room as a coloured mesh, the same room as collision boxes, and the simulated robot standing in it](docs/room-copy.jpg)

*One indoor room, 3.70 x 4.12 m, from the second walk; made by [sim/show_room_figure.py](sim/show_room_figure.py).*

- [**Jobs in the copy**](docs/sim-room-tasks.mp4) (simulated, current body, real speed, true positions): the eraser put down 1 mm
  from its spot, the glue stick dropped and still standing, a toy block pushed 29.5 of 30 cm (1.4° off line)
  ([sim/show_twin_tasks.py](sim/show_twin_tasks.py)).
- [**Real brains, simulated robot**](docs/sim-room-brain.mp4) (current body, real speed with pauses for the answers): three typed
  commands. The laptop's gemma4:12b read each in 0.5-0.7 s and named the right thing 3 of 3 times, though it called the job
  "go to" rather than "pick". What the robot's camera would see went to the real iPhone: its own model gave a point in 5 of 6 looks
  (2.1-2.5 s), the laptop's in 6 of 6 (1.5-1.6 s), and the laptop's point, which steered the robot, was on the thing every time (the phone's points were not scored).
  Picked 3 of 3 (grip size taken from the simulator). Put down on the floor 2 of 3, 3 and 59 mm from the spot; the third spot was out
  of the arm's reach. One run ([sim/show_room_brain.py](sim/show_room_brain.py)).

| Room copy, measured | Result | Source |
|---|---|---|
| Camera poses against LiDAR depth | median 0.39 cm and 0.42 cm (two walks) | [E19](docs/experiments/README.md#e19-room-copy-for-the-simulator-from-one-phone-scan), [E21](docs/experiments/README.md#e21-higher-resolution-stills-and-a-guided-walk-for-the-room-splat) |
| Random drives in the copy without entering walls or furniture by more than 1 cm | 20 of 20, deepest 3.5 mm | [E19](docs/experiments/README.md#e19-room-copy-for-the-simulator-from-one-phone-scan) |
| Body edge cases in the copy (spins, sudden reverses, door sills, a narrow passage, pushes into furniture) | see [The body](#the-body-designed-by-testing) | [E22](docs/experiments/README.md#e22-body-design-variants-on-an-edge-case-bench-in-a-scanned-room) |
| Photo-real copy (Gaussian splat), held-out photos, target 25 dB | 24.2 dB; 24.1 dB with a cloud trainer; 22.6 dB from the second walk | [E19](docs/experiments/README.md#e19-room-copy-for-the-simulator-from-one-phone-scan), [E20](docs/experiments/README.md#e20-room-splat-with-another-trainer-and-camera-pose-refinement), [E21](docs/experiments/README.md#e21-higher-resolution-stills-and-a-guided-walk-for-the-room-splat) |

The splat is below its target, so the simulator draws the coloured mesh. On the first walk the lowest-scoring held-out views are
ones no training photo covered; the cause of the second walk's lower score is not isolated. The copy's size has not yet been checked
against tape measurements. Raw scan data (photos, depth, the mesh file) is not published.

## The body, designed by testing

All sizes live in one file of CAD code ([cad/frame_parts.py](cad/frame_parts.py)), and the simulator
([sim/robot_v3.py](sim/robot_v3.py), MuJoCo) builds the robot from the same file. A body change is a variant run through
the same tests on the same seed: clearance sweeps, picking and carrying, stress cases, the edge reflex, and an edge-case
bench in a scanned indoor room. On the bench a variant is kept when it raises a case without lowering another, or holds
every case and makes the body smaller; the version built into the CAD is then run through the full set, and everything
that got worse there is listed below.

![Front views of the previous and current body at the same scale](docs/body-compare.png)

Moving the arm mount from 70 to 35 mm off the centre line made the robot 12 mm narrower and 24 mm lower and spread the
weight more evenly over the two wheels. Measured on the same tests (simulated robot, bought-part weights; source
[E23](docs/experiments/README.md#e23-narrower-arm-mount-checked-in-cad-and-simulation)):

| Measure | Previous | Current | |
|---|---|---|---|
| Width with the arm parked | 222 mm | 210 mm | better |
| Height with the arm parked, head level | 302 mm | 278 mm | better |
| Share of the weight on the left wheel, carrying 100 g | 6.4 % | 10.8 % | better |
| Clear pick spots in the arm's sweep | 58 of 65 | 66 of 75 | better |
| Pick area in front of the robot | 338 cm² | 401 cm² | better |
| Load that tips it, arm reaching farthest to the right | 97 g | 167 g | better |
| Push on the phone towards the back that tips it | 3 N | 4 N | better |
| Picked, carried and put down | 60 of 60 | 60 of 60 | same |
| Desk-edge falls with the reflex, 200 unsafe drives | 0 | 0 | same |
| Cable and step crossed head-on | 3 mm, 3 mm | 3 mm, 3 mm | same |
| First tip on a slope, holding 45 g | 9° | 9° | same |
| Length | 132 mm | 141 mm | longer |
| Share of the weight on both wheels, carrying 100 g | 35.9 % | 29.9 % | worse |
| Load that tips it: reaching farthest ahead, arm level straight out, carrying 13 cm ahead, arm folded | 151, 99, 311, 2030 g | 111, 76, 301, 1090 g | worse |
| Cable crossed at 30° | 3 mm | 2 mm | worse |
| Push of 4 N on the phone towards the front | leans 7° | tips | worse |
| Full reverse at 0.26 m/s, arm at full reach holding 100 g | 12 of 12 upright | 0 of 12 | worse |
| Other items pushed more than 5 mm: crowded table, carry runs ([E24](docs/experiments/README.md#e24-lift-the-hand-before-a-pick)) | 0 of 12, 0 of 10 | 0 of 12, 1 of 10 | worse |

Variants tried first on the room edge-case bench ([sim/test_room_edges.py](sim/test_room_edges.py); source
[E22](docs/experiments/README.md#e22-body-design-variants-on-an-edge-case-bench-in-a-scanned-room)); baseline: the
previous design, 6.4 % of the weight on the left wheel:

| Variant | Change | Measured | Kept |
|---|---|---|---|
| A | Front casters 25 and 32 mm (were 16) | Highest sill crossed 1 mm, as baseline | no |
| B | Drive axle 15 and 30 mm further forward | Weight on the wheels 36 -> 44 and 58 %; sill unchanged | candidate |
| C | B with 32 mm casters | Sill unchanged | no |
| D | Battery and base mass 5 to 22 mm further left | Left wheel 7.2 to 9.8 %; sill unchanged | no |
| E | Arm mount 50 and 35 mm off the centre line (was 70) | 202 and 187 mm wide; left wheel 8.7 and 10.3 %; same reach | **yes** |
| F | One front and one rear caster | Tips on the full reverse with the arm out: 0 of 12 | no |
| G | E at 35 mm with B under the centre | 187 mm wide; left wheel 20 %; every case equal or better | **yes** |

In the CAD the drive axle sits 30 mm behind the centre. Compared on the same tests, an axle under the centre leaves
0.8 mm of rock between the front casters and the rear skid (2.8 mm at 30 mm behind), does not cross a 2 mm cable, and
needs the rear edge sensors moved back (32 of 200 reversing drives fall with them 50 mm behind the wheels). Driven into a wall, the simulated wheels push 4.67 N against 4.65 N expected from the motor model, so the sill limit is
motor push, not caster size.

- **Interactive 3D model**: [naveeniitd.github.io/pocket-brain/viewer](https://naveeniitd.github.io/pocket-brain/viewer/),
  made by [cad/show_viewer.py](cad/show_viewer.py) from the CAD parts and the simulator's joints and poses;
  [cad/test_viewer_data.py](cad/test_viewer_data.py) checks on every push that the page places every part where the
  simulator does. The comparison figure is made by [cad/show_body_compare.py](cad/show_body_compare.py).
- Printed frame, 8 parts, as code: [cad/](cad/), output in [cad/out/](cad/out/). Whole robot with every component, arm held
  out: 220 x 208 x 275 mm ([picture](docs/robot-3d.png)).
- Stress tests (brake, slope, bump, desk edge, shove): [sim/test_stress.py](sim/test_stress.py); clearance sweeps:
  [sim/test_frame_clear.py](sim/test_frame_clear.py).

## Films

All from the simulator: MuJoCo with real part weights, the same solids as the CAD, and a camera with the phone's
measured field of view.

| Film | Body | Speed |
|---|---|---|
| [Tidying four things into a row in a photographed room](docs/sim-objects-room.mp4), then a 200 g bottle | current | 1.5x |
| [The same in the plain scene](docs/sim-objects.mp4) | current | 1.5x |
| [Unsafe commands without and with the edge reflex](docs/sim-reflex.mp4) (stopping rule = the motor board's C code) | current | 1x |
| [Three jobs on a small crowded table](docs/sim-small-desk.mp4): a hard case, 1 of 3 placed, another item pushed | current | 4x |
| [Jobs in a room copied from one phone scan](docs/sim-room-tasks.mp4): place, drop, push | current | 1x |
| [Real brains (iPhone and laptop) steer the simulated robot in the room copy](docs/sim-room-brain.mp4): 3 of 3 picked, 2 put down | current | 1x, pauses for the answers |
| [Look, point, pick](docs/sim-loop-v3.mp4) | previous | 1x |
| [Head following a person](docs/sim-smart-head.mp4) | previous | 1x |
| [Motor board's control loop: edge stop, speed cap, link drop](docs/sim-board.mp4) | previous | 1x |

![Old renderer, new renderer, the same scene in a photographed room](docs/sim-render-compare.png)

The simulator can draw any scene inside a photographed room with an oak desk (`ROBOT_SCENE=room`, [sim/render_real.py](sim/render_real.py)):
left the classic renderer, middle MuJoCo's physically based renderer, right the room.

## Scope and limitations

- Conversation and manipulation are evaluated separately; the end-to-end spoken-command pipeline is validated in simulation.
- Motor-board firmware (reflex, servo bus, command link, control loop) is verified in simulation and by protocol tests; hardware-in-the-loop validation is pending.
- The ESP32 program is compiled but not run on a board; its hardware outputs are disabled until the pin assignment is verified on the board.
- The printed frame is checked in simulation; fasteners and cable routes are not modelled yet, the hand is a stand-in shape, and servo and other bought-part dimensions (seller figures or estimates) are to be confirmed by measurement before fabrication.
- The parked arm sits low at the front right while the path planner treats the body as round: in simulation its fingers still touch nearby items while it drives (on a crowded table they moved at most 2.8 mm), and another item was pushed in 1 of 10 carry runs. A full reverse with a load held at full reach tips the simulated robot onto its hand.
- Splat rendering of a scanned room reaches 24.2 dB PSNR on held-out photos, below the 25 dB target.
- Pointing is evaluated on a public benchmark and on rendered scenes of scanned objects; free-space pointing is the weakest result.
- Spoken interruption (barge-in) is not supported.
- Language can carry over from the previous turn in mixed English/Hindi conversations.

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
| `tools/` | Build and run on the phone, the laptop brain server, tests and benchmarks; `tools/world/` turns a phone scan into a simulator room |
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
