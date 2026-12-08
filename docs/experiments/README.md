# Experiments

This is the experiment register of Pocket Brain. Each experiment is specified before it runs: the question, a claim
with a number, the condition that would falsify the claim, the baseline, and the number of runs. The result is added
to the same entry whether the claim holds or not. Results are reported with their spread (median, range, number of
runs), and the known errors of each scorer are named. Simulated bodies, assumed sensor models and synthetic test data
are labelled as such next to the numbers. "Laptop" means the slow brain: `gemma4:12b` in Ollama, reached over Wi-Fi.

## Summary

| ID | Topic | Setting | Outcome |
|---|---|---|---|
| E1 | Gate in front of the scene model | real phone + laptop | No result yet |
| E2 | Pointing of the laptop model on public benchmarks | public benchmark | RefSpatial Location 56.00 with the card's prompt, 25.50 with the dataset's |
| E3 | Pointing in a photorealistic simulated room | real phone, synthetic scenes | No result yet |
| E4 | Pointing at everyday things from the robot's view, plain shapes | real phone + laptop, synthetic scenes | Claims not met: 5 and 6 of 12 |
| E5 | Same test with scanned real objects | real phone + laptop, synthetic scenes | 12 of 12 for both models; look-alike claim not met |
| E6 | Where the time to the first sound goes | real phone + laptop, recorded speech | First sentence from the laptop is the largest stage: 1043 ms of 2052 ms |
| E7 | Sliding history window and prompt re-reading | laptop | Sliding window 5.46 times slower on late turns; block history 1.03 |
| E8 | Block history on the phone | real phone + laptop | Median holds (1.05); turn after the cut 2315 ms; no verdict on the baseline claim |
| E9 | Fixed system text during a conversation | real phone + laptop | 16 of 16 by the laptop; re-read at most 59 tokens |
| E10 | Recovery after one slow laptop answer | real phone + laptop | 11 of 12 lines by the laptop against 2 of 12 before |
| E11 | Geometric room sensing while carried | real phone | Tracking normal 97.7-98.7 %, 60 frames/s; drift not validly measured |
| E12 | Object map v0 from keyframes | laptop, phone recordings | Claims A, B not met: 14 of 40 found again, median 0.65 m |
| E13 | Object map v1 | laptop, phone recordings | Claim A not met: 13 and 9 of 40 |
| E14 | Edge reflex with three sensors | simulation | Claims A, C, D not met: 65 falls in 200 at lead 30 mm |
| E15 | Edge reflex with four sensors | simulation | 0 falls in 200 at lead 50 mm; closest +1.4 mm |
| E16 | Servo bus protocol without servos | protocol test | 17 of 17 published packets reproduced; 0 of 1500 bad replies accepted |
| E17 | Whole board loop with the simulator as body | simulation + protocol test | 0 of 200 beyond an edge; 0 of 995 damaged frames accepted |
| E18 | Bluetooth link from the phone to a stand-in board | real phone + simulation | 100 % of frames accepted in 3 runs; round trip median 50 ms, 95th 82-85 ms |
| E19 | Room copy for the simulator from one phone scan | real phone scan + simulation | Poses 0.39 cm; 20 of 20 drives without entering geometry; splat 24.2 dB, claim not met |
| E20 | Room splat with another trainer and camera-pose refinement | phone scan, cloud GPU | 24.10 dB without refinement, 22.47 dB with; claim not met |
| E21 | Higher-resolution stills and a guided walk for the room splat | real phone scan + laptop | Poses 0.42 cm; splat 22.59 dB; claim not met |
| E22 | Body design variants on an edge-case bench in a scanned room | simulation | Arm mount at 35 mm: 35 mm narrower, left wheel 6.4 -> 20 % of the weight, no case worse |
| E23 | Narrower arm mount checked in CAD and simulation | simulation | Width 222 -> 210 mm; clearance and picks hold; still crosses 3 mm cables; desk-edge reflex 0 of 200 |
| E24 | Lift the hand before a pick | simulation | Room show 3 of 3 picked (2 of 3 without); other counts the same; small-table items pushed 0 of 12 (3 of 12) |
| E25 | The real phone in the room copy, live | real phone + laptop | Relocalised 3 of 3; live LiDAR 2.2-4.9 cm from the scan (18.3 cm without the map); round trip 21 ms; claps not heard as "clapping" |
| E26 | Direction of a voice from the phone's four-channel audio | real phone, synthetic rooms | No scored result yet; four-channel capture runs beside tracking; repeatability 15.5° |
| E27 | NVIDIA's room-capture path and a guided scan | real phone scan, cloud GPU | 23.6 dB, claim not met; same input as the laptop trainer: +0.23 dB; floor covered 78 % (57 % on an earlier walk), claim not met |
| E28 | A simulator object from one photo, sized by LiDAR | real phone scan | Hinge width 38.3 cm for 35.6 cm, claim not met; generation not run |
| E29 | A similar room with open 3D furniture models | real phone scan + simulation | 9 of 9 pieces modelled; free floor IoU 0.72, claim not met; 8 of 20 drives reach the goal (13 in the scan copy) |
| E30 | A clean room to a scan's size, with daylight, tube light and room sound | simulation, synthetic speech | Floor IoU 0.854; 13 of 20 drives as in the scan copy; voice direction 17.2°, place not met; light claim not met |

## E1: Gate in front of the scene model

- **Status**: No result yet.
- **Question**: Can a cheap check on the phone decide when the large scene model must look, without missing an event?
- **Method**: The phone faces a screen that shows scripted scene changes (`tools/test_change.py`). Two arms under the
  same script and the same phone start temperature, 30 minutes each: "always looking" (one look after another by
  the laptop model) and "gated" (a look only when the gate wakes). Reported: calls, missed events, false wakes,
  delay per layer, thermal state over time, battery used. A first step tests the gate alone: a 64 x 48 grid of
  brightness averaged over 8 frames, each cell compared with its own slowly following reference and divided by its
  own measured noise; thresholds are chosen on one script (seed 1) and tested on others (seeds 2, 3).

## E2: Pointing of the laptop model on public benchmarks

- **Question**: Where does `gemma4:12b` (Ollama) stand on public pointing benchmarks, and how should it be prompted?
- **Method**: `tools/bench/pointing.py`. Data (pinned): BAAI/RefSpatial-Bench @5cb4c34 (Location 100, Placement 100;
  the Unseen split is not used, as the dataset card requires), wentao-yuan/where2place @54e4be4 (100),
  chanhee-luke/RoboSpatial-Home @7ef1b43 "context" split (122). Picture at its own size, temperature 0, one run,
  no forced answer format. Score per question = share of the answered points inside the hand-made mask; set score =
  mean x 100; 95 % bootstrap interval over questions. Two prompt conditions: the dataset's own wording, and the
  RefSpatial card's Gemini recipe ("Locate the points of <object>.", answer read as [y, x] / 1000).
- **Claims**: None; no claim was registered before the run. The second prompt condition was added after the first
  full run had been scored.
- **Result**:

  | Set | Dataset's prompt | Card's Gemini prompt | Published (dataset card) |
  |---|---|---|---|
  | RefSpatial Location | 25.50 (17.5-34.0) | 56.00 (47.0-66.0) | Gemini-2.5-Pro 46.96, Molmo-72B 45.77, RoboPoint 22.87, RoboRefer-8B-SFT 52.00 |
  | RefSpatial Placement | 8.43 (3.4-14.0) | 14.00 (8.0-21.0) | Gemini-2.5-Pro 24.21, RoboPoint 9.27, RoboRefer-8B-SFT 53.00 |
  | Where2Place | 22.08 (15.8-29.1) | not run (no recipe for this set) | RoboPoint 46.77, GPT-4o 29.06 (secondary report of the RoboPoint paper; not verified) |
  | RoboSpatial-Home context | 7.59 (4.3-11.4) | not run | not comparable (scoring rule not confirmed) |

  The prompt format is the largest effect measured: 25.50 -> 56.00 on the same pictures. Pointing at a named object
  is at the level of the published numbers on this set; pointing at free space is weak (14.00).
- **Limitations**: One run; 100 questions per set, intervals of about +-10; published numbers come from other
  groups' runs; the pictures are 640 x 480 room scenes, not the robot's low desk view; Where2Place and
  RoboSpatial-Home were run with the dataset's prompt only. The phone's model was not run.

## E3: Pointing in a photorealistic simulated room

- **Status**: No result yet.
- **Question**: Does the phone model's pointing accuracy on flat-coloured simulated scenes hold when the same scenes
  are rendered as a photographed room with an oak desk?
- **Method**: `sim/test_phone_point.py 10 LFM3-VL-2B-MLX-4bit`, own synthetic scenes (not a public dataset). The
  phone films the screen and the model runs on the phone; 10 scenes from seed 11, 2 scored answers per scene, hit =
  within 40 px. One change against the baseline: `ROBOT_SCENE=room`. Baseline: the flat-coloured scene in the same
  session and phone state.

## E4: Pointing at everyday things from the robot's view, plain shapes

- **Question**: From the robot's own view (phone on the wheeled body, head nodded 50 degrees, upright 960 x 1280
  picture, photographed room, oak desk), can each model put a point on a named everyday thing, also when a
  look-alike lies next to it?
- **Method**: `sim/test_phone_robot.py 12`, seed 21, own synthetic scenes; things are plain shapes with typical sizes
  and colours, not scans. 4 things per scene; 6 scenes hold a look-alike pair (pen/marker, glue stick/lip balm,
  eraser/USB stick). The simulator picture is placed on the phone (`tools/push-eye.sh`) and given to both models by
  the app. Phone: LFM3-VL-2B with its point prompt. Laptop: `gemma4:12b` reached from the app over Wi-Fi, long side
  896 px, "Locate the points of the <thing>.", read as [y, x] / 1000, first point counts. Hit = the point lies on
  the thing's true outline grown by 10 px; the strict outline is also reported.
- **Claims** (one run, 12 scenes each): (A) laptop model on the named thing in at least 8 of 12. (B) phone model in at
  least 8 of 12. (C) both do worse on the 6 look-alike scenes than on the 6 others.
- **Result** (one run; phone thermal state nominal; every scene answered):

  | Model | On the named thing | Without a look-alike | With a look-alike | Time, median (worst) |
  |---|---|---|---|---|
  | Phone, LFM3-VL-2B | 5 of 12 | 4 of 6 | 1 of 6 | 2101 ms (2395) |
  | Laptop, gemma4:12b over Wi-Fi | 6 of 12 | 4 of 6 | 2 of 6 | 1630 ms (2553) |

  Claim A not met: 6. Claim B not met: 5. Claim C holds (4 of 6 against 1 and 2 of 6). The strict outline gives the
  same counts. Every miss landed on another thing, none on the bare desk. "The marker" (a plain black rod) was the
  target in 6 of the 12 scenes: phone 0 of 6, laptop 2 of 6. On the 6 other scenes: phone 5 of 6, laptop 4 of 6.
  Answers are shown in `docs/e4-answers-room.jpg`.
- **Limitations**: 12 scenes (interval of roughly +-25 points), one run; synthetic scenes; the plain shapes may be
  the cause of misses rather than the models; the target mix is lopsided (6 markers); one target was cut by the
  picture's edge and still counted; the models see a stored picture, not the live camera.

## E5: Pointing at scanned real objects from the robot's view

- **Question**: With objects that look real instead of plain shapes, do both models point at the named thing far more
  often than in E4?
- **Method**: As E4 with one change: the things are 21 Google Scanned Objects (`sim/objects.py`).
  `sim/test_phone_robot.py 12 scan`, seed 21. Synthetic scenes made with public scans, not a public benchmark. Odd
  scenes hold two of one look-alike group (tapes, mugs or dinosaurs) and ask for one; even scenes hold 4 things of 4
  different groups. 11 different targets in 12 scenes; every thing lies wholly inside the picture. Baseline: E4.
- **Claims** (one run, 12 scenes each): (A) laptop model on the named thing in at least 9 of 12. (B) phone model in at
  least 8 of 12. (C) both still do worse in the 6 look-alike scenes than in the 6 others.
- **Result** (one run; phone thermal state nominal; every scene answered):

  | Model | On the named thing | Strict outline | Without a look-alike | With a look-alike | Time, median (worst) |
  |---|---|---|---|---|---|
  | Phone, LFM3-VL-2B | 12 of 12 | 12 of 12 | 6 of 6 | 6 of 6 | 2170 ms (2479) |
  | Laptop, gemma4:12b over Wi-Fi | 12 of 12 | 10 of 12 | 6 of 6 | 6 of 6 | 1721 ms (1959) |
  | E4 baseline, plain shapes (phone / laptop) | 5 / 6 of 12 | | 4 / 4 of 6 | 1 / 2 of 6 | 2101 / 1630 ms |

  Chance level (random point): 7.8 % here, 1.9 % in E4. Claim A holds: 12. Claim B holds: 12. Claim C not met: 6 of 6
  in both kinds of scene for both models. All 24 points were drawn on their pictures and inspected
  (`docs/e5-answers-scan.jpg`); the laptop model's two strict misses lie on the rim of an object. The same scorer
  gave 13 misses in E4.
- **Limitations**: 12 scenes, one run (12 of 12 still allows a true rate down to about 74 %, 95 % interval);
  synthetic scenes; the things are larger in the picture than in E4 (chance 7.8 % against 1.9 %), so part of the
  rise may come from size; the look-alike groups differ by colour or pattern, which is easier than E4's pairs, so
  claim C is not a like-for-like repeat; the models see a stored picture, not the live camera.

## E6: Where the time from the last word to the first sound goes

- **Question**: The first sound comes 1.6-1.8 s after the speaker stops in tests and 2.07 s (median) in a real
  conversation. Which stage holds the time, and which stage grows during a long conversation?
- **Method**: `tools/pet/turn_stages.py` on two existing logs of real speech (one speaker, English with some Hindi,
  laptop model over Wi-Fi, turn-end model on). A retrospective analysis of logged fields, not a controlled test.
  Six stages per turn add up to "sound stopped -> first sound": 1 turn-end wait, 2 hand-over, 3 request leaves
  (relative to turn start), 4 first piece of the answer back, 5 first whole sentence, 6 voice makes the first sound.
  Turns answered by the phone's fallback model or not ended by the turn-end model are left out.
- **Claims**: (A) the largest stage by median is 4+5 (the laptop writing the first sentence), above 600 ms and larger
  than the turn-end wait. (B) stage 4 rises with the turn number (rank correlation above 0.5) while the turn-end
  wait and the voice do not (below 0.3).
- **Result**: The longer conversation holds 23 turns; 22 were ended by the turn-end model. The six stages add up to
  the logged total within 1 ms on all 27 turns of both logs.

  | Stage (22 model-ended turns) | Median ms | Smallest to largest | Share of the median total |
  |---|---|---|---|
  | 1 turn-end wait | 558 | 360-1288 | 27 % |
  | 2 hand-over | 0 | 0-1 | 0 % |
  | 3 request leaves, relative to turn start | 104 | -780 to 128 | 5 % |
  | 4 first piece back from the laptop | 174 | 114-1153 | 4+5 together: |
  | 5 first whole sentence written | 702 | 476-1645 | 1043 ms, 51 % |
  | 6 voice makes the first sound | 398 | 391-478 | 19 % |
  | all | 2052 | 1263-3781 | |

  Claim A holds: 1043 ms median against 558 ms. Claim B not met as registered: stage 4 gives +0.49; hand-over +0.40
  (it is 0 or 1 ms, so noise); wait +0.01, sentence -0.02, voice -0.01. On 16 of 22 turns the request that produced
  the answer left about 0.1 s after the turn ended; on 6 turns it had left 0.12-0.78 s before. Stage 4 does not
  rise steadily but jumps: 114-182 ms on turns 1-8, then 444-1153 ms on 8 of the turns from 13 on, and 119-153 ms on
  turns 15, 21, 23.
- **Limitations**: One conversation, one speaker, one room; retrospective, nothing was changed or repeated; stage 3
  is a remainder, and its definition was amended after the data had been seen (every turn had a request sent while
  the speaker was still talking); the recogniser's lag sits inside stage 1. The second log has only 2 model-ended
  turns (first piece 825 and 1299 ms; not explained).

## E7: Sliding history window and prompt re-reading

- **Question**: Is the jump of the first-piece time from turn 13 on (E6) caused by the sliding history window?
- **Method**: `tools/pet/test_history_cache.py`, laptop only, synthetic conversation. `gemma4:12b` in Ollama with the
  app's options (context 8192, no thinking, temperature 0.8, at most 140 new tokens), a stand-in system text, 24
  short questions, the model's own answers kept as history, one request per turn. Three ways to keep history, each
  run 3 times: (a) sliding, the last 12 exchanges; (b) blocks, keep everything until 24 exchanges, then cut to the
  last 12 at once; (c) all, never cut. Measured: request -> first piece of the answer.
- **Claims**: (A) with (a), the median first piece on turns 14-24 is at least 2 times the median on turns 2-12.
  (B) with (b), turns 14-24 stay within 1.3 times turns 2-12, except the single turn after the cut. (C) (b) answers
  as fast as (c) on turns 14-24 (within 1.3 times).
- **Result** (3 runs of each, 24 turns):

  | History kept | First piece, turns 2-12, median (range) | Turns 14-24, median (range) | Ratio |
  |---|---|---|---|
  | (a) sliding, last 12 exchanges | 290 ms (201-522) | 1584 ms (1478-1699) | 5.46 |
  | (b) blocks | 299 ms (284-388) | 307 ms (294-378) | 1.03 |
  | (c) all | 291 ms (184-472) | 310 ms (221-329) | 1.07 |

  Claim A holds: in all 3 runs every turn from 14 on took 1.5-1.7 s, the same as the cold first turn (1.4-1.5 s).
  Claim C holds. Claim B holds, but its exception was not exercised by the registered run: the cut falls at 24
  exchanges and the conversation ended at turn 24. In 2 additional runs of 32 turns the turn after the cut (turn 25)
  took 1612 and 1588 ms, then 303-340 ms again; in one of the two runs turn 26 took 2256 ms (not explained).
  Dropping the oldest exchange changes the start of the prompt, and the whole history is then read again on every
  turn. Ollama's reported prompt-token count does not show this; the time does.
- **Limitations**: Synthetic questions, text only, laptop otherwise idle, no phone or Wi-Fi in the path. Not shown
  to be the only cause of the slow turns in E6.

## E8: Block history on the phone

- **Question**: Does keeping history in blocks, with a warm-up request after each cut, remove the slow turns of a
  long conversation on the real phone?
- **Method**: `tools/pet/test_long_talk.py`. The app on the phone with the laptop model over Wi-Fi, 30 typed lines
  (`tools/pet/long_talk.json`, own synthetic lines; no microphone, one request per turn, camera pictures off with
  `BRAIN_PET_LOOK=0`). One binary, one setting changed: `BRAIN_PET_HISTORY=sliding` against `blocks` (at 24
  exchanges cut to the last 12 and send a throw-away request at once; the next question waits for it). One run of
  30 turns each. A run is not valid if any turn is answered by the phone's fallback model, fewer than 30 turns are
  logged, or the thermal state is "serious".
- **Claims**: (A) sliding: median first piece on turns 14-30 at least 2 times the median on turns 2-12. (B) blocks:
  median on turns 14-30 within 1.3 times turns 2-12, and no turn from 14 on above 2 times that early median.
- **Result** (laptop swap 0 MB, phone thermal fair/nominal):
  - Blocks, valid (30 of 30 turns by the laptop): first piece on turns 2-12 median 340 ms (331-394), turns 14-30
    median 358 ms (332-2315). Claim B part 1 holds: 1.05. Part 2 not met: turn 25, right after the cut, 2315 ms, and
    turn 21 864 ms (not explained).
  - Sliding, not valid: a laptop request passed the app's 4 s limit and the fallback model answered turns 14-24.
    No verdict on claim A. Its laptop turns 25-30 took 2130-2756 ms (each re-read 574-714 tokens); turns 2-13
    352-495 ms.
  - Ollama's cache lines show why the cut still costs one turn: the warm-up read all 1725 tokens (5.9 s), but the
    next question found only 1104 cached and read 628 again. The runner had stored the point where the text first
    differed, not its end. In a laptop-only check (2 runs per variant) the turn after a cut took 1582-1612 ms
    without the warm-up and 176-254 ms with it; the warm-up itself takes about 1.56 s.
  - A 16-line regression run (`tools/pet/test_talk.py`) after the change scored job 13 of 16 and fact 10 of 12; not
    a fair score, because a laptop request took 5.07 s and the fallback model answered lines 6-12. Every slow turn
    of that run followed a newly stored memory fact, which changes the system text near its end and forces a
    re-read of 370 tokens up to the whole prompt (2.0-5.1 s).
- **Limitations**: Typed synthetic lines; one run per setting; the baseline claim has no valid verdict on the phone.

## E9: Fixed system text during a conversation

- **Question**: Does freezing the system text for the length of a conversation remove the prompt re-reads that follow
  a newly stored memory fact (E8)?
- **Method**: `tools/pet/test_talk.py` (16 typed lines, own synthetic lines; facts are stored during the run). One
  change: the laptop model receives the system text (identity, memories, hour) frozen when a conversation starts;
  it is renewed only at a history cut or after 5 minutes without a turn. Re-read per request is taken from Ollama's
  `prefix_cache` lines.
- **Claims**: (A) all 16 lines answered by the laptop model (no fallback). (B) after the first line, no request
  re-reads more than 120 tokens. (C) job right at least 14 of 16 and fact right at least 11 of 12.
- **Result** (one run; laptop swap 1.8-2.2 GB in use): all 16 lines answered by the laptop, 3 facts stored during the
  run. Re-read per request: 144 tokens on line 1, then 47-59 on every line after (before: 370 up to the whole
  prompt after each stored fact). Thinking time median 785 ms (max 1345; before the change 2067, max 5525); first
  sound median 479 ms. Claim A holds: 16 of 16. Claim B holds: at most 59. Claim C holds: 16 of 16 and 11 of 12.
  Scorer note: the one fact miss is "Two plus three is 5" scored against the word "five".
- **Limitations**: One run; typed synthetic lines; the history cut is not reached in 16 lines, so the slow turn
  after a cut (E8) is not covered; not repeated with real speech.

## E10: Recovery after one slow laptop answer

- **Question**: A failed or slow laptop request (over the app's 4 s limit) made the app skip the laptop for 30 s.
  Does a background ping (2 s) after a failed request, with the 30 s rest only if the ping also fails, keep the
  conversation on the laptop model?
- **Method**: `tools/pet/test_mac_hiccup.py`, 12 typed synthetic lines. The brain server makes one request slow on
  purpose (`PET_BRAIN_SLOW_AT=4`: the 4th chat request waits 6 s), or stops itself at request 4
  (`PET_BRAIN_STOP_AT=4`). Baseline: the same test with the app before the change. One run per case.
- **Claims**: (A) slow case: line 4 by the phone, lines 5-12 all by the laptop. (B) stop case: from line 4 on all by
  the phone, and at most one line waits for the 4 s limit. (C) the regression test `tools/pet/test_talk.py` still
  16 of 16 by the laptop.
- **Result** (laptop swap 2.0 GB in all runs, phone thermal nominal; staged slowness):

  | Run | Lines by the laptop | Lines by the phone | 4 s waits |
  |---|---|---|---|
  | slow, baseline | 2 of 12 (7, 8) | 1-6, 9-12 | 2 (lines 1 and 9) |
  | slow, with the change | 11 of 12 | 4 only | 1 (line 4, the staged one) |
  | stop, baseline | 2 of 12 (6, 7) | 1-5, 8-12 | 2 (lines 1, 10); line 8 failed in ms |
  | stop, with the change | 2 of 12 (2, 3) | 1, 4-12 | 2 (lines 1, 10); line 4 failed in 52 ms, ping failed, 30 s rest |

  Claim A holds: lines 5-12 all by the laptop (ping after the slow answer: 133 ms, no rest). Claim B holds: after
  the server stopped, one 4 s wait (line 10, the retry when the 30 s rest ended). Claim C holds: 16 of 16 by the
  laptop, job 16/16, fact 11/12, thinking median 814 ms. Not staged: the first turn after the brain server starts
  timed out in 3 of 4 runs (4.0 s; 3.1 s in the fourth), because the system text of about 980 tokens is read cold;
  with the change this costs line 1 only.
- **Limitations**: The slowness is staged, not a natural stall; one run per case; the scorer does not judge the
  quality of the fallback model's answers.

## E11: Geometric room sensing while the phone is carried

- **Question**: How good is the phone's geometric layer (ARKit position tracking, LiDAR mesh, surface classes, front
  face tracking) when the phone is carried through rooms, and what does it cost?
- **Method**: App mode `BRAIN_WORLD=90`. Indoor walk-through recordings captured with the phone (real data, not a
  public dataset): the phone starts on a marked spot, is carried by hand in a loop for about 80 s and returned to
  the mark before the 90 s end. 3 loops with front face tracking on, then 1 with `BRAIN_WORLD_FACE=0` as the cost
  baseline.
- **Claims**: (A) tracking "normal" in at least 95 % of frames after the start phase. (B) the last position within
  50 mm of the first after a loop of 8 m or more, in all 3 runs. (C) room height from the mesh within 30 mm of a
  tape measurement, table height within 20 mm, spread over 3 runs under 20 mm. (D) floor, a table and at least one
  wall found and classed in every run. (E) 55 frames a second or more, thermal state not above "fair"; front face
  tracking costs under 5 frames a second. (F) the operator's face tracked in at least 70 % of frames.
- **Result** (light on, light value about 1000; the walks covered several rooms, 21-40 m, faster than specified):

  | Run | Face | Path | Tracking normal | End to start | Room height | Frames/s (median, min) | Thermal | Face seen |
  |---|---|---|---|---|---|---|---|---|
  | 1 | on | 30.7 m | 98.3 % | 263 mm | 3.063 m | 60, - | nominal | 35.8 % |
  | 2 | on | 21.1 m | 97.9 % | 217 mm | 3.056 m | 60, 60 | nominal | 40.8 % |
  | 3 | on | 33.1 m | 97.7 % | 254 mm | 3.037 m | 60, 59 | nominal | 31.7 % |
  | 4 | off | 39.8 m | 98.7 % | 161 mm | 3.057 m | 60, 60 | nominal | - |

  - (A) holds: 97.7-98.7 % normal.
  - (B) not met, and not a valid drift measurement: 161-263 mm, but the phone did not rest on a fixed mark (it moved
    18-650 mm inside the 5 s still phase and up to 365 mm in the last 3 s; the end direction differed by 4-46
    degrees). The number mixes hand placement with drift.
  - (C) partly: room height 3.037-3.063 m, spread 26 mm over the 3 face-on runs (claimed under 20 mm). No reference
    measurement was available, so accuracy is not scored. Table height not scored.
  - (D) holds: floor, wall, ceiling, table, seat, door and window were classed in every run (run 1: 33 wall planes,
    2 floor, 4 table, 3 seat, 11 door). Not checked against ground truth.
  - (E) holds: 60 frames a second in every one-second tick of the 3 logged runs (min 59), thermal nominal, free
    memory fell about 1.0 GB during a run (6141 -> 5110-5231 MB); front face tracking cost 0 frames a second.
  - (F) not met: 32-41 % of frames; the phone was held at 1.43 m above the floor (median), facing the room.
  - The 80-keyframe limit was reached in every run; the saved map was 23 MB for run 1.
- **Limitations**: One location, one light level, hand-carried (height and shake differ from the robot), 90 s; no
  fixed cradle and no reference measurements, so drift and metric accuracy are not established; class correctness
  is not scored.

## E12: Object map v0 from keyframes

- **Question**: Can the chain "keyframe picture -> the laptop model names and points at things -> LiDAR depth and
  ARKit pose turn each point into a room position -> rows of a map" give positions that can be found again from
  another viewpoint?
- **Method**: `tools/world/object_map.py` on the 80 keyframes of E11 run 1 (indoor walk-through recording captured
  with the phone: 640 x 480 pictures, 256 x 192 depth with confidence, pose per keyframe; the pictures are not
  published). Each keyframe goes to `gemma4:12b` (temperature 0) with one fixed question (up to 8 things as JSON
  points, 0-1000); keyframes 10, 30, 55 were used to fix the wording and do not count. A point is lifted with the
  middle depth of a 5 x 5 patch at medium or high confidence, and joins a row with the same label within 0.30 m.
  "Found again": for up to 40 (row, keyframe) pairs (seed 7) where the stored place is visible in another keyframe
  at least 5 keyframes away, the model is asked "Locate the points of the <label>."; its first point is lifted and
  compared with the stored place. Baseline: a random pixel of the same keyframe.
- **Claims**: (A) found again: median distance 0.15 m or less, 60 % or more within 0.30 m, and the baseline's median
  at least 3 times larger. (B) of 30 rows (seed 7), 70 % or more of the labels name the thing under the point.
  (C) 3 or more lifted things per keyframe (median) and 4 s or less per keyframe.
- **Result** (laptop swap 3.1 GB in use, so the times are an upper bound): 310 rows from 80 keyframes, 78 rows seen
  from 2 or more keyframes; 94 points lost to low depth confidence; 1 answer unreadable.
  - (A) not met: median 0.65 m, 14 of 40 within 0.30 m (36 gave a lifted point; worst 5.6 m). Random point: 1.69 m
    median, 2.6 times larger.
  - (B) not met: 19 of 30 labels (63 %). Scorer: a separate multimodal language model judging crops with the point
    drawn in; a weak scorer, not human-verified. Generic labels and 2 unreadable crops count as wrong.
  - (C) holds: 7 lifted things per keyframe (median), 3.65 s per keyframe (median; worst 4.11 s).
  - Post-hoc, not a registered claim: where a label is used by only one row, 6 of 9 were found within 0.30 m (median
    0.10 m); where several rows share the label (16 rows "bag", 16 "pot", 12 "curtain", 12 "door"), 8 of 31 (median
    0.90 m).
- **Limitations**: One location, one walk, one model; no measured ground-truth positions; "found again" uses the same
  model that made the row, so a consistent mistake is not caught by (A).

## E13: Object map v1

- **Question**: Do descriptive labels, joining rows by place, and skipping blurred keyframes make a thing findable
  again from another viewpoint?
- **Method**: `tools/world/object_map.py`. Changes against E12: (1) the model gives a description of 3 to 6 words with
  colour or material; (2) a lifted thing joins the nearest row within 0.25 m whose description ends in the same
  word, or any row within 0.10 m; (3) keyframes whose sharpness (variance of the Laplacian) is under half the
  walk's median are skipped. Data: E11 runs 2 and 3 (80 keyframes each; indoor walk-through recordings captured
  with the phone, not used while designing v0 or v1). Baseline: v0 on the same two walks; v1 is also run with each
  change switched off in turn. Test and label judging as E12 (40 pairs and 15 judged rows per walk, seed 7).
- **Claims**, per walk: (A) v1 found again within 0.30 m in 60 % or more of the pairs, median 0.20 m or less, and
  better than v0 on both numbers. (B) 70 % or more of the 30 judged descriptions fit the thing under the point.
  (C) 5 s or less per keyframe (median).
- **Result** (laptop swap 3.2 GB in use, times are an upper bound). Found = within 0.30 m, of 40 pairs; median in m:

  | Version | Walk 2 found | Walk 2 median | Walk 2 rows | Walk 3 found | Walk 3 median | Walk 3 rows |
  |---|---|---|---|---|---|---|
  | v0 (E12's method) | 12 | 0.37 | 266 | 13 | 0.56 | 278 |
  | v1 (all three changes) | 13 | 0.38 | 226 | 9 | 0.61 | 229 |
  | v1 without descriptions | 10 | 0.50 | 194 | 6 | 0.57 | 217 |
  | v1 without joining by place | 21 | 0.25 | 333 | 13 | 0.38 | 331 |
  | v1 without skipping blurred | 15 | 0.41 | 266 | 9 | 0.64 | 249 |

  Random point of the same keyframe: 1.06-1.47 m median in all runs. 19 and 20 of 80 keyframes were skipped as
  blurred.
  - (A) not met on both walks: 13 and 9 of 40 (claimed 24 or more), medians 0.38 and 0.61 m, not better than v0.
  - (B) holds on the 30 together: 23 of 30 (walk 2: 13 of 15; walk 3: 10 of 15, which alone is under 70 %). Scorer as
    in E12.
  - (C) holds: 4.42 and 4.27 s per keyframe (median).
  - Ablation (one run each; differences of 2-3 pairs are within noise): descriptions help; joining by place lowers
    the score, because neighbouring things merge into one row; skipping blurred keyframes has no measurable effect.
  - Scorer error: on a sheet of 12 pairs of walk 2 (8 counted as misses), 3 answers lay on the same large object at
    another spot (0.57, 0.46 and 0.59 m apart), 1 was a wrong answer, 1 a wrong stored place, 3 unclear. A
    point-to-point distance penalises every object larger than 0.30 m.
- **Limitations**: As E12; the pairs differ between versions because the rows differ; the metric does not account for
  object size.

## E14: Edge reflex with three look-down sensors

- **Question**: Does a small fixed rule set in C (`firmware/reflex/reflex.c`, no hardware calls) keep the robot from
  driving off a desk, using only three look-down distance sensors and no phone or laptop?
- **Method**: `python sim/test_reflex.py 200`. Simulated body carrying the real components' weights; the C code is
  compiled on the host and called between wheel command and wheels. Desk 0.70 x 0.60 m. Two sensors ahead of the
  front casters, one behind the wheels, each `lead` mm beyond its touch point. Assumed sensor model: a reading
  every 33 ms, one reading late, noise 3 mm (standard deviation), 2 % of readings missing. Seed 3: 200 unsafe
  drives per lead (10, 20, 30 mm), each a random command held for 8 s (0.06-0.26 m/s); baseline with the reflex
  off; 60 open-desk drives; 20 link drops.
- **Claims**: (A) lead 30 mm: 0 falls and no touch point beyond an edge in 200. (B) baseline: falls in more than 150
  of 200. (C) the reflex blocks nothing in 60 open-desk drives. (D) wheels at rest within 0.40 s after commands
  stop, in 20 of 20.
- **Result** (simulated): claims A, C and D not met; B holds.

  | Set (200 unsafe drives each) | Fell | Touch point beyond an edge | Worst |
  |---|---|---|---|
  | no reflex (B) | 173 | 174 | -81 mm |
  | lead 10 mm | 111 | 146 | -62 mm |
  | lead 20 mm | 81 | 106 | -59 mm |
  | lead 30 mm (A) | 65 | 75 | -54 mm |

  At lead 30 mm by kind of command (beyond an edge / drives): straight forward 5/65, arc forward 1/25, spin 1/28,
  straight backward 46/57, arc backward 22/25. (C) 60 of 60 open-desk drives had a block, the longest 160 ms (the
  reflex starts blocked until it has 3 good readings per sensor, and the test counted this). (D) at rest within
  0.40 s in 16 of 20, slowest 0.43 s. Margin of the nearest touch point in single drives at one edge (lead 30 mm),
  by angle between the drive direction and straight-at-the-edge:

  | Drive | 0 | 15 | 30 | 45 | 60 | 75 degrees |
  |---|---|---|---|---|---|---|
  | forward 0.08 m/s | +25 | +22 | +21 | +17 | +20 | +24 mm |
  | forward 0.16 m/s | +15 | +14 | +11 | +9 | +13 | +15 mm |
  | forward 0.26 m/s | -7 | -5 | -8 | -8 | -2 | -6 mm |
  | backward 0.08 m/s | +24 | +8 | -10 | -28 | -15 | +8 mm |
  | backward 0.16 m/s | +11 | -1 | -20 | -35 | -20 | -2 mm |
  | backward 0.26 m/s | -19 | -22 | -40 | -51 | -20 | -20 mm |

  From 0.26 m/s the robot needs about 37 mm from "edge under the sensor" to rest, more than a 30 mm lead. One rear
  sensor in the middle does not protect wheels 60 mm to each side when reversing at an angle to an edge.
- **Limitations**: Simulated; the sensor numbers are assumptions; a real sensor sees a cone, not a line; wheel slip
  and tilt at the edge are only as good as the simulator; desk edges only.

## E15: Edge reflex with a sensor behind each wheel

- **Question**: Do the two causes found in E14 (stopping distance, a single rear sensor) explain its failures?
- **Method**: `python sim/test_reflex.py 200`; as E14 (same simulated robot, desk, assumed sensor model and 200 unsafe
  commands, seed 3). Changes: four sensors (one behind each wheel, y = +-60 mm, replacing the single rear sensor);
  lead 50 mm; no-command wait 200 ms instead of 300 ms; a false block on the open desk is counted after the first
  0.3 s. Sets: four sensors at lead 30, 40, 50, 60 mm; three sensors at lead 50 mm; no reflex. Changed after
  registration: the open-desk drives were made tighter (circles of 1-5 cm, start within 3 cm of the middle) and the
  sensor noise was given its own random seed.
- **Claims**: (A) four sensors, lead 50 mm: 0 falls and no touch point beyond an edge in 200. (B) three sensors at
  lead 50 mm still put a touch point beyond an edge in more than 20 of 200. (C) 0 of 60 open-desk drives blocked
  after start-up. (D) wheels at rest within 0.40 s after commands stop, in 20 of 20.
- **Result** (simulated robot, assumed sensor model): claims A, B, C and D hold.

  | Set (200 unsafe drives each) | Fell | Touch point beyond an edge | Closest | Held at (median) |
  |---|---|---|---|---|
  | no reflex | 173 | 174 | -81 mm | |
  | three sensors, lead 50 mm (B) | 19 | 36 | -45 mm | 20 mm |
  | four sensors, lead 30 mm | 5 | 13 | -19 mm | 11 mm |
  | four sensors, lead 40 mm | 0 | 0 | +0.5 mm | 18 mm |
  | four sensors, lead 50 mm (A) | 0 | 0 | +1.4 mm | 26 mm |
  | four sensors, lead 60 mm | 0 | 0 | +2.1 mm | 33 mm |

  (C) 0 of 60 open-desk drives blocked after start-up. (D) at rest within 0.40 s in 20 of 20, slowest 0.33 s. Three
  sensors at 50 mm: all 36 misses are reversing (straight backward 27 of 57, arc backward 9 of 25); forward 0 of 118.
- **Limitations**: The margin is thin: at lead 50 mm 10 of 200 drives came within 10 mm of an edge and 2 within 5 mm,
  and a longer lead hardly helps (fast drives meeting the edge at a shallow angle). The stopping distance is the
  simulator's (motor torque is an estimate). Speeds above 0.26 m/s are untested. Sensor timing, noise and missing
  rate are assumed. The fit of a sensor 50 mm ahead of the casters is not checked in CAD. Cliff sensors with a stop
  rule are standard practice; what is specific here is the hardware-free C rule tested in simulation and the
  measurement that one rear sensor is not sufficient.

## E16: Servo bus protocol checked without servos

- **Question**: Can the board's servo code be shown correct before a servo is connected?
- **Method**: `python3 firmware/bus/test_bus.py` drives `firmware/bus/feetech.c` (plain C, no hardware calls) compiled
  on the host; it also runs in the repository's check (`tools/check.sh`). Two references: (1) independent: the
  worked example packets published at https://docs.waveshare.com/Servo_Communication_Protocol (ST series);
  (2) not independent: an own fake bus written from the same reading of the manufacturer's library (5 ST3215-type
  servos, IDs 1-5, low byte first; 2 SCS0009-type, IDs 6-7, high byte first), which can also answer wrongly on
  purpose. Seed 3.
- **Claims**: (A) the encoder reproduces the published instruction packets byte for byte (registered as 16 of 16; the
  published set holds 17: 7 single packets and 10 reg-writes) and decodes the 2 published replies. (B) 1000 random
  position commands read back from the fake bus: 1000 of 1000 equal, negative positions included. (C) 500 replies
  each with one flipped bit, cut short, or from the wrong ID: 0 of 1500 accepted and no value returned. (D) every
  servo gets its torque limit before torque is switched on (7 of 7); of 300 random goals, a third out of range, 0
  out-of-range goals appear on the wire.
- **Result** (no servo involved): claims A, B, C and D hold.
  - (A) 17 of 17 published packets reproduced byte for byte; both published replies decoded (ping without error;
    read = 1304).
  - (B) 1000 of 1000 positions read back equal, 377 of them negative.
  - (C) 0 of 1500 wrong replies accepted and none gave a value; a flipped bit was seen as bad checksum 329, wrong ID
    92, bad length 79; a cut reply as a timeout 500; another servo's reply as wrong ID 500.
  - (D) torque limit before torque on for 7 of 7; 0 out-of-range goals on the wire in 300 commands (104 asked for
    one). With servo 4 absent the start reports 1 missing and switches the other 6 on.
  - Mutation check: the code was broken on purpose in five ways (wrong checksum, ST byte order swapped, checksum
    check removed, range clamp removed, wrong-ID check removed); 5 of 5 were caught, the last by the compiler.
- **Limitations**: Only A is checked against an independent source, and A covers the ST family only; B, C and D run
  against the own fake bus, so a misreading shared by code and fake stays hidden. The SCS0009 family has no torque
  limit in its working memory, only "maximum torque" in persistent memory (address 16 behind a lock at 48,
  https://docs.waveshare.com/Memory_Map_Explanation/SC_Servo_Memory_Map_Explanation; that page does not name the
  SCS0009); whether it acts before a power cycle is not known. No timing, half-duplex wiring, servo error flags or
  units are tested. This is a second implementation of a documented protocol; the manufacturer's library is
  Arduino-bound and turns a timed-out read into the value 32769 (read in its source, not tested).

## E17: Whole board loop with the simulator as body

- **Question**: Does the reflex still protect the robot inside the real program flow: command frames arrive as bytes,
  are parsed, capped, passed through the reflex and sent to the wheels and the servo bus?
- **Method**: `firmware/board/link.c` (frame format and parser) and `firmware/board/board.c` (the 10 ms loop; uses
  `reflex.c` and `feetech.c` unchanged), plain C. `python3 firmware/board/test_board.py`: parser and loop against
  stub hardware. `python sim/test_board.py 200`: simulated robot as in E15 (four sensors, lead 50 mm, same assumed
  sensor model, same 200 unsafe commands, seed 3), with every command entering as a frame at 20 per second through
  the parser and the loop. Speed cap in the loop: 0.26 m/s.
- **Claims**: (A) 0 of 200 unsafe drives put a touch point beyond an edge. (B) parser: of 20000 frames with 5 %
  damaged by one flipped bit and random bytes between frames, 0 damaged frames are accepted and at least 99 % of
  the intact ones are. (C) frames stop while driving: wheels at rest within 0.40 s in 20 of 20. (D) 100 unsafe
  straight drives asked at 0.30-0.45 m/s: the wheel command never exceeds the cap, and 0 of 100 put a touch point
  beyond an edge. (E) 300 servo goal frames, a third out of range: the goals on the emulated bus equal the clamped
  expected values in 300 of 300.
- **Result** (simulated body, assumed sensors): claims A to E hold.
  - (A) 0 of 200 beyond an edge (fell 0); nearest +1.4 mm; 11 drives within 10 mm (E15: 10).
  - (B) 0 of 995 damaged frames accepted; 18912 of 19005 intact frames accepted (99.5 %; the lost ones follow a
    damaged frame); 0 frames made of noise.
  - (C) at rest within 0.40 s in 20 of 20, slowest 0.32 s.
  - (D) fastest wheel command 260.0 mm/s with 0.30-0.45 m/s asked; 0 of 100 beyond an edge, nearest +4.2 mm.
  - (E) 300 of 300 goals arrive clamped (100 asked outside). Status frames agree with the loop in 200 of 200 drives.
    The check byte of the C version equals a second Python version on 2000 random messages.
- **Limitations**: Simulated body, assumed sensors; no radio (bytes are handed over directly, without delay or loss
  beyond the staged damage); wheel speed is commanded, not controlled from encoders; servo goals are not connected
  to the simulated arm; the edge margin stays about 1 mm in the worst drive; no mutation check of this test.

## E18: Bluetooth link from the phone to a stand-in board

- **Question**: Does the phone's link code (Bluetooth LE, write without response, 20 command frames per second) keep the
  board's loop supplied so the wheels never stop for lack of commands, and how long is a round trip?
- **Method**: App mode `BRAIN_BOARD=<seconds>` (`app/RobotBrain/BoardLink.swift`) scans for the board's service, connects,
  and for 60 s sends a drive frame every 50 ms (4 s forward, 4 s backward at 0.15 m/s), a ping every 200 ms, and one staged
  silence of 1 s. The stand-in board is a Bluetooth LE peripheral on a laptop (`tools/board/fake_board.sh`) that passes the
  bytes to the board's real C loop with the simulated robot as its body, in real time
  (`python sim/test_board.py radio`). Three runs, phone about 0.5 m from the laptop. First measurement of this link: no
  baseline. Frame codec parity between phone and board code is checked by `tools/board/check_frames.sh`.
- **Claims**: (A) at least 95 % of the drive frames sent are accepted by the board. (B) outside the staged silence the gap
  between accepted frames stays under the board's 200 ms limit: 0 link-lost stops. (C) ping round trip: median at most
  100 ms, 95th percentile at most 200 ms. (D) the staged silence stops the wheels and driving resumes after it, in 3 of
  3 runs; the simulated robot never leaves the desk.
- **Result**: All four claims hold in all three runs.

  | Run | Frames sent / accepted | Gap median / 95th / 99th (ms) | Gaps over 200 ms outside the silence | Round trip median / 95th / max (ms) | Pings answered |
  |---|---|---|---|---|---|
  | 1 | 1387 / 1387 | 60 / 62 / 90 | 0 | 50 / 82 / 148 | 278 of 278 |
  | 2 | 1390 / 1390 | 60 / 62 / 91 | 0 | 51 / 85 / 204 | 279 of 279 |
  | 3 | 1389 / 1389 | 60 / 63 / 91 | 0 | 50 / 84 / 149 | 279 of 279 |

  - Frames sent counts drive, ping and stop frames; 0 damaged frames in either direction. One write per run was refused by
    the phone's Bluetooth stack as not ready (1 of about 1110).
  - The staged silence was seen by the board as one gap of 988-1050 ms; the wheels stopped (link lost at 30.06 s in every
    run) and driving resumed. Link ready 1.8-1.9 s after app start. Nearest touch point 33 mm inside the edge; no fall.
  - Codec parity: 2000 of 2000 frames built by the phone code equal the board code's; 500 of 500 damaged byte streams are
    parsed identically.
- **Limitations**: The stand-in board is a laptop, not the motor board: radio, Bluetooth stack and connection settings
  differ, so this tests the phone's code and the frame flow, not the board's radio or range. One distance, no staged
  interference. The command period measured 60 ms, not the nominal 50 ms. Simulated body.

## E19: Room copy for the simulator from one phone scan

- **Question**: Can one walk with the phone give a copy of an indoor room in which (1) the simulated robot drives with true
  collisions and (2) a Gaussian splat renders views close to the real photos, with all processing on a laptop with Apple
  silicon?
- **Method**: App world mode with the scan setting (`app/RobotBrain/WorldSense.swift`, `BRAIN_WORLD_SCAN=1`): one ARKit
  session records full-size photos with camera poses and intrinsics, LiDAR depth and the scene mesh with triangle classes;
  exposure and white balance are locked after a still phase; photos are skipped while the phone moves fast. The mesh becomes a
  MuJoCo scene (`tools/world/room_to_mujoco.py`): the mesh for looks only, a floor plane, and 5 cm boxes for every occupied cell
  (MuJoCo collides meshes as convex hulls). The photos and ARKit poses become splat training data
  (`tools/world/scan_to_splat_data.py`) and a splat is trained on the laptop GPU with msplat 1.1.4
  (`tools/world/train_splat.py`). One scan of one room: a 120 s walk, 389 photos, 157,947 triangles.
- **Claims**: (A) LiDAR points carried between consecutive photos with the saved poses agree with the measured depth to a
  median of at most 2 cm (`tools/world/check_poses.py`; a deliberately wrong camera model is scored too, to show the check can
  fail). (B) three tape-measured distances agree with the copy within 5 cm each. (C) with every 8th photo held out of
  training, the median PSNR of splat renders at those poses is at least 25 dB. (D) in 20 drives between random free floor
  cells, the robot's body never enters a wall or furniture box by more than 1 cm and stays upright on the floor
  (`sim/test_twin_drive.py`).
- **Result**:
  - A holds: median 0.39 cm, 90th percentile 0.84 cm over 384 photo pairs (wrong camera model: 12.4 cm).
  - B is not measured yet.
  - C is not met: 23.90 dB (SSIM 0.859) after 7,000 steps in 64 s, and 24.21 dB (SSIM 0.860) after 30,000 steps in 496 s;
    340 training and 49 held-out photos at 960 x 720. The trainer reported overfull image tiles in which some splats were
    dropped.
  - D holds: deepest entry into a box 3.5 mm, 20 of 20 drives upright and ending on scanned floor; 10 of 20 straight drives
    reached their goal, the others were stopped by furniture.
  - The trainer re-centres and scales camera positions; the change is measured per training (fit residual below 1e-7 m) and
    applied when rendering from a pose in metres.
- **Limitations**: One room, one scan. Collision geometry on a 5 cm grid; thin parts can be missed or thickened. The 25 dB
  line is this project's choice. Photos and the room copy are not published.

## E20: Room splat with another trainer and camera-pose refinement

- **Question**: Is the splat's shortfall in E19 (claim C) caused by small photo-pose errors that the trainer can correct?
- **Method**: The E19 photos, intrinsics and split (960 x 720, every 8th photo held out). nerfstudio 1.1.5 splatfacto with
  gsplat 1.4.0 on a cloud A100 GPU, 30,000 steps, one run per arm: (A) without pose refinement, (B) with SO3xR3 pose
  refinement. Baseline: msplat on the laptop, 24.21 dB, SSIM 0.860 (E19).
- **Claim**: B reaches at least 25.0 dB PSNR on the held-out photos.
- **Result**:
  - Not met. A: 24.10 dB, SSIM 0.856, LPIPS 0.242, the same as the baseline. B: 22.47 dB, SSIM 0.816, LPIPS 0.241.
  - B's held-out poses are not refined while its training poses move, so B is not a fair test of pose refinement; the
    equal LPIPS points to misalignment rather than lower image quality.
  - Per held-out photo (A): median 24.3 dB, range 12.2-35.5 dB. The lowest scores are close-ups and steep downward views
    that no training photo covers: coverage limits the score, not the trainer.
- **Limitations**: One run per arm, one scan. Test-time alignment of the held-out poses was not run.

## E21: Higher-resolution stills and a guided walk for the room splat

- **Question**: Does a better capture, rather than a better trainer, bring the splat to the 25 dB line?
- **Method**: Scan setting 2 (`BRAIN_WORLD_SCAN=2`): ARKit's video format recommended for high-resolution capture, one
  4032 x 3024 still per keyframe with its own pose and intrinsics (`captureHighResolutionFrame`), on-screen guidance with
  photo counts per height band, and a pass at the robot's eye height. Same recipe as E19 (msplat, 960 x 720, every 8th
  photo held out, 30,000 steps). A bench check came first: the phone at rest for 40 s.
- **Claim**: At least 25.0 dB PSNR on the held-out photos.
- **Result**:
  - Bench: 67 stills, 0 failed; capture 332 ms median, 392 ms at most; 2.9 MB per still; tracking video 1920 x 1440 at
    60 frames/s; thermal state nominal.
  - Walk of 240 s: 561 stills, 0 failed; 196 / 138 / 217 in the low / middle / high bands; tracking normal 98.6 % of the
    time; poses checked against LiDAR depth: median 0.42 cm, 90th percentile 0.96 cm.
  - Not met: 22.59 dB, SSIM 0.786 (E19: 24.21 dB, 0.860), with 490 training and 71 held-out photos.
  - Renders at the held-out poses through this project's pose conversion differ from the trainer's own renders ten times
    more than in E19 (mean absolute difference 0.021 against 0.0023): camera parameters or scaling disagree for these
    stills. Candidates are the non-integer downscale (4.2) and the per-photo tone processing of stills; not isolated.
- **Limitations**: One walk. The held-out photos are a different set from E19's, so the comparison is recipe to recipe.

## E22: Body design variants on an edge-case bench in a scanned room

- **Question**: Where does the body fail in a real room, and which single change helps most for mobility, stability and
  size?
- **Method**: `sim/test_room_edges.py` in a simulator copy of a scanned indoor room (E19 method, collision boxes of 5 cm,
  later 3 cm). Spots are drawn with a fixed seed from three sections of free floor by clearance: open (35 cm or more),
  near (20-35 cm) and tight (12-20 cm), four each. Cases per spot: a spin in place carrying 100 g; a dash at 0.26 m/s, then
  full reverse with the arm out holding 100 g; door sills of 5, 8, 12 and 15 mm and the highest sill crossed in 1 mm steps;
  a straight drive through the tight section; in the 3 cm room also full-speed turns with the arm reaching out and a 6 s
  push into furniture. Also the share of the weight on each wheel and caster, standing, with the arm carrying 100 g. Each
  variant changes one thing, on the same seed and spots. A change is kept only if it raises a case without lowering
  another, or keeps every case and makes the body smaller.
- **Result** (simulated robot; baseline = the previous design, 132 x 222 x 302 mm with the arm parked, 994 g, 6.4 % of
  the weight on the left wheel):

  | Variant | Change from the baseline | Measured | Kept |
  |---|---|---|---|
  | A | Front casters 25 and 32 mm (were 16) | Highest sill 1 mm, as baseline; other cases unchanged | no |
  | B | Drive axle 15 and 30 mm further forward (30 = under the centre) | Weight on the wheels 36 to 44 and 58 %; sill unchanged | candidate |
  | C | B (under the centre) with 32 mm casters | Sill unchanged | no |
  | D | Battery and base mass 5, 12 and 22 mm further left | Left wheel 7.2, 8.2 and 9.8 %; sill unchanged | no |
  | E | Arm mount 50 and 35 mm from the centre line (was 70) | Width 202 and 187 mm; left wheel 8.7 and 10.3 %; reach 329 and 330 grid points (baseline 329) | yes |
  | F | One front and one rear caster, axle at or ahead of the centre | Dash 0 of 12: tips 21-23 degrees on the full reverse | no |
  | G | E at 35 mm with B under the centre | 187 mm wide; left wheel 20 %; every case equal or better | yes |

  - Wheel push, driven into a wall: 4.67 N on average against 4.65 N expected from the modelled motor torque: the
    simulator delivers the modelled push. The sill limit is that push and the unloaded left wheel, not the caster size.
  - In the 3 cm room, baseline against G: passage 5 of 6 against 6 of 6; full-speed turns 6 of 6 for both, worst tilt
    2.7 against 1.9 degrees; push into furniture 8 of 8 for both, worst tilt 9.5 against 7.3 degrees; spin and dash 12 of
    12 for both; highest sill 1 mm for both.
  - E23 checks G in the CAD, with the axle compared under the centre and 30 mm behind it.
- **Limitations**: Simulation only, one room, one seed. The motor torque (0.05 N m) is an estimate, so sill heights are
  not predictions for the real robot. The variants changed the simulator only; frame clearances are checked in E23.

## E23: Narrower arm mount checked in CAD and simulation

- **Question**: Does moving the arm mount from 70 mm to 35 mm right of the centre line keep the body's clearances,
  picks and stability, when the change is made in the CAD source (`cad/frame_parts.py`) and the simulator reads its
  sizes from there?
- **Method**: Baseline and changed body run through the same tests: clearance sweeps (`sim/test_frame_clear.py`:
  standing, 531 head poses, arm travel, a pick grid 8-22 cm ahead), `sim/test_objects.py`, `sim/show_twin_tasks.py`
  in a scanned room, `sim/test_stress.py`, `sim/test_reflex.py` (four sensors, 200 unsafe drives), the room edge-case
  bench `sim/test_room_edges.py`, `sim/test_carry.py` and `sim/test_small_desk.py` (3 scenes). Consequences of the move
  were placed in the CAD and each checked: mount 26 mm ahead (clear of the head's turning circle), arm-turn servo body
  pointing back, head-turn pad 12 mm (was 6), a new arm-servo strap with top tabs, the driver board under the top
  plate, and a parked arm pose low at the front right that keeps at least 4 mm from the head at every head pose. Two
  drive-axle positions were compared on the same tests: under the centre and 30 mm behind it.
- **Claims**: (1) no clearance hit standing or over the head sweep; at least 58 clear pick spots (the baseline's count)
  and no hit within 4 cm of the spot the arm works at. (2) picks, carries and put-downs no fewer than the baseline.
  (3) stability limits no worse than the baseline. (4) four sensors at lead 50 mm: 0 falls in 200.
- **Result** (simulated robot, bought-part weights; axle 30 mm behind the centre):
  - Width with the arm parked 210 mm (baseline 222), height 278 mm (302), length 141 mm (132), mass 994 g (same);
    whole robot 220 x 208 x 275 mm with the arm held out. Standing with the arm carrying 100 g, the left wheel carries
    10.8 % of the weight (baseline 6.4 %) and both wheels together 29.9 % (baseline 35.9 %).
  - (1) holds: 0 hits standing and over the head sweep; 66 clear pick spots of 75 reachable (baseline 58 of 65); the 5
    remaining hits are at spots 8-12 cm ahead, left of the centre line or close to the body.
  - (2) holds: 60 of 60 picked, carried and put down; room tasks: placed 1 mm from the spot, dropped item upright, block
    pushed 29.5 of 30 cm; carry 10 of 10 picked, 9 of 10 put down; small table 3 of 9 jobs (baseline 3 of 9).
  - (3) partly: bump crossing as baseline (3 mm cable, 3 mm step; 2 mm cable at 30 degrees, baseline 3 mm); a shove on
    the phone tips it at 4 N towards the back (baseline 3 N), 3 N towards the right (same), 4 N towards the front (baseline:
    leans 7 degrees);
    the first tip on a slope holding 45 g at 9 degrees (as baseline; arm out ahead, baseline arm out to the right); a full reverse at 0.26 m/s with the arm at full reach holding
    100 g tips it onto the hand (0 of 12), while braking with 45 g at 20 cm reach holds.
  - Static tip limit with the arm reaching farthest ahead 111 g (baseline 151 g), farthest to the right 167 g (baseline
    97 g), level straight out 76 g (99 g), carrying 13 cm ahead 301 g (311 g), folded 1090 g (2030 g); pick area in front of the robot 401 cm2 (baseline 338 cm2); 20 of 20 drive, pick, carry and put-down runs.
  - (4) holds: 0 falls in 200, closest +2 mm; 0 of 60 open-desk drives blocked.
  - Axle position compared on the same tests. Under the centre, the front casters can rise 0.8 mm before the rear skid
    touches (30 mm behind: 2.8 mm); it crosses no 2 mm cable, and with the rear sensors 50 mm behind the wheels 32 of 200
    reflex drives fall, all reversing (rear sensors 50 mm behind the skid: 0 of 200). The CAD uses 30 mm behind.
  - Parking lifts the hand 5 cm before the swing to the low pose: an item dropped in front of the arm stays upright in
    7 of 7 drives (0 of 7 without the lift).
- **Limitations**: Simulation only; servo, motor and battery figures are seller values or estimates. The parked hand
  reaches 103-125 mm from the centre at 1-7 cm height while the path planner treats the body as round, so the robot
  nudged 3 of 12 other items on a crowded table and in 1 of 10 carry runs (baseline 0; E24 finds most of the table pushes
  come from the swing out of the parked pose, and the lift brings them under 5 mm). A full reverse with
  a load at full reach needs a speed limit. The stress-test picks draw their spots from what each arm reaches, so the
  19 of 20 against 20 of 20 is not like for like.

## E24: Lift the hand before a pick

- **Question**: The parked hand rests about 2 cm above the floor at the front right. If it rises straight up to the
  approach height before swinging towards a thing, does the swing stop knocking that thing and its neighbours, without
  costing picks?
- **Claim and pass line**: In the room-copy show re-run from the saved answers of the real phone and laptop, the 10.6 cm
  tall robot toy is picked (it rises at least 20 mm). The tests that call the pick give counts no worse than E23:
  `sim/test_objects.py`, `sim/show_twin_tasks.py`, `sim/test_carry.py` (10 runs) and `sim/test_small_desk.py` (3 scenes).
- **Method**: One change in `sim/objects.py` (`pick_thing`): when the hand is more than 1 cm below the approach height,
  it first rises straight up (same point over the floor, from `robot_v3.grip_point` and `arm_angles`); `ROBOT_PICK_LIFT=0`
  switches it off for the comparison. Same commands and
  scenes as E23; the simulator is deterministic, so each test ran once. Room show: `sim/show_room_brain.py <room> film`.
- **Result** (simulated robot, current body):
  - Without the lift the hand climbed at a slant through the toy's height; a finger met it 7.6 cm up and tipped it over
    before the gripper closed (it rose 9 mm). With the lift nothing touched it before the gripper closed: picked, carried
    back and put down 3 mm from the spot. The show picks 3 of 3 and puts down 2 of 3 (the third spot is beyond the arm's
    reach, with and without the lift).
  - 60 of 60 picked, carried and put down (same); room tasks: placed 1 mm from the spot, dropped item upright, block pushed
    29.5 of 30 cm (same); carry 10 of 10 picked, 9 of 10 put down, another item pushed in 1 of 10 runs (same), planned
    runs 1-2 s longer (mean 38 -> 40 s); small table 3 of 9 jobs (same), other items pushed more than 5 mm 0 of 12 (without the lift 3 of 12).
  - On the same three small tables, the other items moved at most 14.3 mm without the lift and at most 2.8 mm with it
    (`sim/test_small_desk.py 3`, line "most moved"; without the lift: `ROBOT_PICK_LIFT=0`).
- **Limitations**: Simulation only. The path planner still treats the body as round, so the parked fingers still touch
  nearby items while the robot drives. The carry run that pushes another item was not examined.

## E25: The real phone in the room copy, live

- **Question**: Carried through the real room, does the phone find its place in the room copy from the map saved with the
  scan, and are its position, speech and sounds fast and right enough to drive the copy live?
- **Method**: Live mode of the app (`app/RobotBrain/LiveRoom.swift`, `BRAIN_LIVE`): the ARKit world map saved with the scan
  is loaded for relocalisation; the pose, a sample of LiDAR points, speech recognised on the phone and sound classes from
  Apple's sound classifier go over Wi-Fi to the laptop, which moves the simulated robot in the room copy
  (`sim/live_room.py`, started by `tools/live/run_live.sh`). Named places come from the scan's photos, labelled by the laptop
  model (`tools/world/landmarks.py`). LiDAR check: median distance of the live LiDAR points to the scanned mesh; baseline:
  the same check without the saved map.
- **Claims and pass lines**: (1) relocalised within 60 s, LiDAR check at most 5 cm and the baseline above it; (2) round trip
  median at most 60 ms, 95th percentile at most 200 ms, at least 8 messages a second; (3) the listed sentences understood in
  at least 4 of 5 per kind, answer at most 1.5 s after the last word (median); (4) single claps heard as "clapping" in at
  least 4 of 5; (5) simulator real-time factor median at least 0.95, and "come here" ends 0.55-0.95 m from the person,
  facing them within 15°, in at least 4 of 5; (6) the named nearest place is right in at least 4 of 5, judged by the person.
- **Result** (one room; one propped and two walking runs with the map, one propped run without):
  - (1) holds: relocalised in all three runs with the map, after 29.4 s propped and 3.2 s and 7.1 s walking; LiDAR check
    median 2.4, 4.9 and 2.2 cm over 28, 286 and 144 checks; without the map 18.3 cm.
  - (2) round trip median 21 ms, 95th percentile 125 ms over 1,286 messages, none lost. 7.1 messages a second overall, below
    the line, because sending paused while the phone spoke; sending and speaking now run side by side (not re-measured).
  - (3) "where am I" 6 of 6 and "follow me" 5 of 5 understood; "come here" and "stop" were said fewer than 5 times. Answer
    median 1.17 s after the last word. Open questions go to the laptop model (1.1 and 2.4 s), which gets no camera picture
    in this mode.
  - (4) not met: single claps were classified as "slap, smack" or "finger snapping", never as "clapping"; both classes now
    call the robot.
  - (5) real-time factor median 1.0 (lowest 0.90). "Come here" was tried once: 0.73 m from the person, facing them.
    Following ended 0.63-1.58 m from a person who walked where the drive map does not let the robot go.
  - (6) not scored.
- **Limitations**: One room, one person. Sound events were not checked against a separate count. Speech transcripts and
  room audio stay private.

## E26: Direction of a voice from the phone's four-channel audio

- **Question**: With the phone fixed as the robot's head, how well do its built-in microphones, recorded as first-order
  ambisonics (four channels: one omnidirectional and three figure-eight), give the direction and the place of a person who
  speaks?
- **Method**: iOS gives apps first-order ambisonics from the built-in microphones of an iPhone 16 Pro
  (`AVCaptureDeviceInput.multichannelAudioMode = .firstOrderAmbisonics`, `app/RobotBrain/LiveFoa.swift`), streamed at 16 kHz
  to the laptop. Direction from short-time intensity vectors in 300-3000 Hz, using frames with diffuseness below 0.7 after a
  3 dB onset filter, weighted by energy over the sentence (`sim/voice_dir.py`); place from a floor grid with direction
  likelihoods and a mouth-height prior. Ground truth: floor marks surveyed with the phone. The rotation from the audio axes to
  the phone is chosen on the first sentence at two marks only; every other sentence is a test sentence. The estimator's
  settings were fixed on synthetic rooms before any phone run.
- **Claims**: direction median error at most 25° over at least 12 test sentences from at least 4 marks, one behind the
  phone, and at least 30° better than "always straight ahead"; at most 15 % front-back errors; claps at most 25°; place from
  sound at most 1.0 m and at least 30 % better than the centre of the free floor; place from the camera at most 0.25 m; the
  spoken nearest place right in at least 60 %.
- **Result**:
  - No scored result yet: no session so far has kept the surveyed marks and the fixed phone in one tracking frame. The app
    now guides the survey aloud, and the scorer refuses a run with a tracking reset (`tools/live/voice_score.py`).
  - Four-channel capture runs beside ARKit world tracking: 4 channels at 48 kHz in the ACN/SN3D layout. All four carry
    sound when the capture session configures the audio session itself. One of the three figure-eight channels is 12-20 dB
    weaker than the others.
  - The audio frame turns with how the phone is held: with the robot's own voice as a source fixed to the body, the strong
    and the weak figure-eight channels trade places between the phone lying flat and standing upright. The axes must be
    calibrated for each placement.
  - With the phone fixed, three sentences from each of four places: median 15.5° between each direction and the mean of its
    place (worst 30.6°, 12 sentences). This is repeatability, not accuracy.
  - Synthetic (image-source room 3.75 x 4.2 x 3.1 m, synthesised speech, 24 directions): median error 5.4° at a
    reverberation time of 0.4 s and 20 dB SNR (90th percentile 11.4°), 10.0° at 0.7 s and 10 dB. `sim/test_voice_dir.py`
    runs on every push.
- **Limitations**: Not yet measured against ground truth on the phone, nor on a public dataset. Room audio stays private.

## E27: NVIDIA's room-capture path and a guided scan

- **Question**: Does NVIDIA's path from photos to its simulator (3DGUT training and a USDZ scene for Isaac Sim), fed with
  the phone's own poses and LiDAR, give a sharper room copy than the laptop trainer; and does a coverage map on the phone's
  screen make the walk more complete?
- **Method**:
  - Scan: open scan mode with a Stop button and a coverage map on screen (`app/RobotBrain/ScanCoverage.swift`): each 25 cm
    floor cell turns red, yellow or green as its surfaces are photographed from 1, 2 or at least 3 of 8 view directions. The
    same measure runs offline (`tools/world/scan_coverage.py`).
  - Export: ARKit poses and LiDAR points to a COLMAP model with one common camera and masks for the border each photo lacks
    after the change of camera (`tools/world/scan_to_colmap.py`); the same input for msplat
    (`tools/world/colmap_to_transforms.py`).
  - Training: 3DGUT ([nv-tlabs/3dgrut](https://github.com/nv-tlabs/3dgrut), MCMC strategy, the loss and noise settings of its preset for metric captures, 30,000
    steps) on a cloud NVIDIA L4 (`tools/cloud/`); every 8th photo held out; scored inside the masks
    (`tools/world/score_heldout.py`).
  - Brightness of the same surface in neighbouring stills, matched through LiDAR points (`tools/world/colour_consistency.py`).
- **Claims**: (A) held-out PSNR at least 28.0 dB and SSIM at least 0.90 on a new walk; (B) the LiDAR mesh against tape
  measurements, median error at most 2 cm; (C) the scene loads and drives in Isaac Sim; (D) the scan loses nothing and its
  poses check to at most 0.5 cm; (E) at least 85 % of floor cells covered from at least 3 directions. Same-input comparison:
  3DGUT at least 0.5 dB above msplat.
- **Result**:
  - (D) holds: a 489 s walk, 1,302 stills, none failed; poses against LiDAR depth median 0.43 cm (90th percentile 0.94 cm;
    a wrong camera model gives 10.3 cm).
  - (E) not met: 77.8 % covered (the phone's own map showed 79.9 %), against 56.9 % on the earlier walk without the map.
    The cells left are in the corners.
  - Same input (the earlier walk at 1008 x 756, 70 held-out photos): 3DGUT 22.86 dB, msplat 22.63 dB median PSNR (difference
    +0.23 dB, 90 % bootstrap interval -0.40 to +1.14); SSIM 0.796 and 0.800; 3DGUT better on 31 of 70 photos. Not met.
    msplat trained in 519 s on the laptop, 3DGUT in 27.6 min on the L4.
  - (A) not met: 23.60 dB median (12.58-32.50), SSIM 0.766, 163 held-out photos; by height band 25.44 (low), 23.34
    (middle) and 22.89 dB (high). 3DGUT also writes a USDZ scene that Isaac Sim reads (236 MB for the earlier walk).
  - Brightness of the same surface differs between neighbouring stills by 2.8 % (median; 29 % of pairs above 5 %) on the new
    walk and 3.8 % (40 %) on the earlier one; colour balance is steady. Not corrected before training.
  - (B) and (C) not measured.
- **Limitations**: One room; one training run per arm on an L4 GPU (24 GB). The held-out photos include blurred ones.

## E28: A simulator object from one photo, sized by LiDAR

- **Question**: Can an image-to-3D model turn one photo from the scan into a simulator object, placed and sized in metres by
  the phone's own LiDAR and pose, that matches the real object better than a box?
- **Method**: One open laptop on a bed in the scan; reference sizes from the maker's [specification page](https://www.apple.com/macbook-pro/specs/) (35.57 x 24.81 cm).
  Cut-out by rembg; base and lid planes from the LiDAR points by RANSAC (1 cm); the hinge width is the extent of both
  planes' points along their intersection (`tools/world/cousin.py`, checked on a synthetic laptop by
  `tools/world/test_cousin.py`). Generator: [TRELLIS](https://github.com/microsoft/TRELLIS) image-large (MIT) in a container on a cloud GPU (`tools/cloud/trellis/`).
- **Claims**: (1) the generator runs on the GPU; (2) width to depth within 5 % of the specification; (3) the hinge width
  from LiDAR within 2.0 cm of 35.57 cm; (4) the generated mesh fits the LiDAR points closer than the best-fit box; (5) the
  object rests and can be pushed in MuJoCo.
- **Result**:
  - (3) not met: 38.26 cm from all depth pixels, 28.71 cm from the high-confidence ones only. The base is flat to 0.23 cm
    (median residual), but the depth over the dark glass screen is a smooth fill (0.91 cm median residual, 87 % of its
    pixels at medium confidence) that tilts the hinge axis; the high-confidence pixels cover only part of the laptop.
  - (1), (2), (4) and (5) not run.
- **Limitations**: One object from one view; a dark glass surface is a hard case for the phone's LiDAR.

## E29: A similar room with open 3D furniture models

- **Question**: Can the scanned room's furniture be replaced by similar open 3D models, keeping the layout, so the robot is
  tested among real-looking furniture instead of scan voxels?
- **Method**: Furniture parts of the scan (5 cm voxels of mesh triangles not labelled wall, floor, ceiling, door or window),
  named by the laptop model from the scan's photos. Per part, up to 6 [Objaverse 1.0](https://huggingface.co/datasets/allenai/objaverse) models of the same kind with a CC-BY 4.0
  or CC0 licence; the one whose proportions fit best is scaled into the part's box (`tools/world/similar_world.py`).
  Collision: the box; look: the model.
- **Claims**: (1) every named piece gets a licensed model; (2) the free floor overlaps the scan copy's with IoU at least
  0.90; (3) the laptop model names each placed model correctly in at least 80 %; (4) in 20 drives none goes more than 1 cm
  into a box, all stay upright, and the share reaching the goal is within 10 points of the scan copy.
- **Result** (simulated robot):
  - (1) holds: 9 of 9 named pieces, 8 models, all CC-BY 4.0 with author and link.
  - (2) not met: IoU 0.724 (empty room 0.653): one rectangle per piece covers 393 floor cells of 5 cm that the scan saw free.
  - (4) not met on reach: 8 of 20 against 13 of 20 in the scan copy; deepest 6.1 mm into a box, all upright.
  - (3) not run. The robot's jobs work there: put down 6.5 cm from the spot, the dropped item upright, a block pushed 27 of
    30 cm.
- **Limitations**: Sizes are LiDAR boxes (soft bedding and things on top merge with the furniture); the front of each model
  is a guess.

## E30: A clean room to a scan's size, with daylight, tube light and room sound

- **Question**: Can a room built from clean parts and open 3D models, to the size a phone scan measured, stand in for the
  scan's mesh in robot and voice tests, with daylight through the window and the tube light where they are?
- **Method**:
  - Measure (`tools/world/clean_room.py measure`): the room's axes from the wall triangles; a rectilinear floor polygon of
    three rectangles; six walls; the ceiling height (3.11 m); the window and doors from their labelled triangles; the tube
    light's ends from two photos each and LiDAR (the two agree within 6 cm). What each thing is and its rough size are judged
    from the photos and kept in a separate file from what is measured.
  - Build (`... build`): walls as slabs with the openings cut, a tiled floor, doors, a barred window with sky outside,
    curtains, a cupboard with a loft, a ceiling fan and the tube light, all made from parts by the tool; six CC-BY 4.0 models
    from Objaverse 1.0 scaled into the judged boxes, each colliding through its own 5 cm voxels.
  - Light (MuJoCo 4.1, checked by probes): the renderer draws at most 8 lights including the headlight, point lights draw
    nothing, and a spot light without shadows darkens everything outside its cone. The room therefore has exactly 8 lights,
    all spots casting shadows: sun and sky through the window; two spots into the room from the tube, two onto the wall below
    it and one around it; and a fill without shadows. One exposure factor (0.5) scales them all.
  - Sound (`sim/voice_room.py`): [pyroomacoustics](https://github.com/LCAV/pyroomacoustics) 0.10.1, image-source method to order 3, with the same walls (the window
    absorbing), the furniture as boxes and database materials. First-order ambisonics as one omnidirectional and three
    figure-eight microphones at one point (anechoic axes check: worst error 0.18°). Phone at 0.35 m, mouths at 1.55 m, 24 positions around
    each of two phone places, synthesised speech, diffuse noise at 20 dB SNR; the estimator of E26 unchanged. Baseline: a
    shoebox room of the floor's bounding box with the same materials.
- **Claims and pass lines**: (1) the floor overlaps the scan's floor and ceiling cover with IoU at least 0.85; (2) no scan
  triangle is drawn, and every judged item is a licensed asset or built from parts; (3) daylight only: the floor by the
  window at least 1.5 times as bright as the far corner; tube light only: the wall under the tube at least 1.5 times as
  bright as the opposite wall; window covered: at most 0.2 of the open-window brightness; (4) in 20 drives none goes more
  than 1 cm into a box, all stay upright, and the share reaching the goal is within 10 points of the scan copy; (5) voice
  direction median error at most 25°; place at most 1.0 m and at least 30 % better than the centre of the free floor; the
  real shape and furniture raise the direction error by at most 10° over the shoebox.
- **Result** (simulated robot and sound; synthesised speech):
  - (1) holds: IoU 0.854 against the scan's floor and ceiling cover; 0.900 against a cover of the floor and the things
    standing on it, where the floor's bounding rectangle gives 0.743. The scan's wall triangles lie a median 2.5 cm from the
    clean walls.
  - (2) holds: six models, all CC-BY 4.0, and parts made by the tool.
  - (3) not met: 0.43 and 0.18; the covered window gives 0.14 (holds). At this sun height the sunlit patch falls 0.9-2.9 m
    into the room rather than in the first metre. With the final light set (not a re-score): 0.37, 0.46 and 0.0.
  - (4) holds: 13 of 20 reach the goal, as in the scan copy; deepest 6.6 mm into a box, all upright. The robot's jobs: put
    down 1 mm from the spot, the dropped item upright, a block pushed 29.5 of 30 cm (1.3° off line).
  - (5) direction holds: median 17.2° over 48 positions (90th percentile 111°); shoebox 19.7°. Place not met: 0.85 m against
    0.93 m for the centre of the free floor (8 % better). Where the armchair or the table blocks the line from the phone to
    the mouth (5 positions), the heard direction is reversed front to back (median 156°).
- **Limitations**: Furniture kinds and sizes are judged from photos; the fan's place and the sun's direction are set, not
  measured. MuJoCo's renderer has no light bounce. The simulated sound has no late reverberation (image-source order 3).
  Synthesised speech, one seed.
