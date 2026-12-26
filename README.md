# deadline-aware-realtime-model-serving

A model server that answers within a strict time limit, for spoken conversation and for robot control. It asks: can several users share one GPU and still each get their answer on time?

- **Talk to it and interrupt it.** Speech in, speech out, streaming at every stage. Start talking and the reply stops.
- **Robots that never wait.** The arm keeps acting on its current plan while the next one is computed, and stops safely when none comes.
- **One scheduler for both.** It knows every deadline, runs the most urgent work first, cancels what nobody needs any more, and hands over to a smaller model when the main one is about to be late.
- **Every millisecond is on record.** Each stage of each request is traced and can be viewed as a timeline.
- **It keeps going.** Hung models, crashes, dropped connections and bad input each have a test.

**Measured with an inverse-kinematics planner on GitHub Actions** (4 cores, commit `b4ddca4`, commands under [Results](#results)):

- With plans that take **500 ms**, the MuJoCo arm reached its moving target in **100%** of 20 episodes. Asking for one action at a time managed 0%.
- With **16 robots** overloading one planner, **311** plans arrived in time instead of 129, and the arms stood still 16.7% of the time instead of 54.2%.
- On a **mobile network** with 40 ms delay each way and packet loss, the arm succeeded in **100%** of 12 episodes without a single safe stop.

![The three camera views the robot policy sees, before and after reaching the target](docs/cameras.png)

The [write-up](docs/writeup.md) covers the design, the trade-offs and all measurements.

## Quickstart

The models run on Linux with an NVIDIA GPU. You need Python 3.12 or 3.13, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Esoteriikos/deadline-aware-realtime-model-serving
cd deadline-aware-realtime-model-serving
uv sync --all-extras
# faster-whisper finds its CUDA libraries through this path
export LD_LIBRARY_PATH=$(uv run python -c "import nvidia.cublas.lib as b, nvidia.cudnn.lib as d; print(':'.join([list(b.__path__)[0], list(d.__path__)[0]]))")

uv run dars serve --llm-small Qwen/Qwen2.5-0.5B-Instruct
```

This loads faster-whisper `small`, `Qwen/Qwen2.5-1.5B-Instruct` and a 0.5B fallback on vLLM, and Kokoro-82M, then prints the address it listens on. In a second terminal:

```bash
uv run dars talk "What should I pack for Norway in March?" "Wait, I meant in July." \
    --out reply.wav --trace trace.json
uv run dars view trace.json --html timeline.html
```

The second sentence interrupts the reply to the first. `talk` prints what was heard and said, the time to first audio, how long the interruption took, and one line per stage with its deadline. `view` draws those stages as a timeline. Pass WAV files instead of text to go through speech-to-text as well.

### Robot

The arm is a six-joint MuJoCo model that has to keep its tip on a drifting target. With an inverse-kinematics planner that is told where the target is, this runs on any machine after `uv sync --extra sim`:

```bash
uv run dars compare-robot --planner ik --latencies 100,350 --episodes 3
```

SmolVLA gets three cameras and the joint positions instead. Record demonstrations and fine-tune it for this task first, as in step 5 of the [GPU runbook](docs/gpu-runbook.md). Then:

```bash
export MUJOCO_GL=egl          # renders the cameras without a display
uv run dars serve --workers policy --policy outputs/reach/checkpoints/last/pretrained_model
uv run dars robot --episodes 5        # in a second terminal
```

Each episode prints whether the arm reached the target, its mean error, and how often it had to hold or stop.

### Record and replay

```bash
uv run dars serve --record recordings/live     # saves what each client sent, and when
uv run dars replay recordings/live/<session>.jsonl
```

## Results

Each command writes a JSON file to [`results/`](results/) with the hardware, library versions, commit and command. The rows below marked IK use an inverse-kinematics planner and were measured on GitHub Actions (`ubuntu-latest`, 4 cores, MuJoCo 4.2.0) with [measure.yml](.github/workflows/measure.yml). The [GPU runbook](docs/gpu-runbook.md) lists the GPU commands in order. All tables are in the [write-up](docs/writeup.md).

### Robot: success as planning gets slower

Each plan is held back until the latency in the first column has passed. The baseline asks for one action at a time. "Next when empty" and "planned early" both plan every ten actions and differ only in when they ask. Success means staying within 3 cm of the target for a full second. Cells show success and mean error over 20 episodes of 8 s.

```bash
uv run dars compare-robot --planner ik --latencies 20,50,100,200,350,500,1000 --out results/robot-ik.json
uv run dars compare-robot --policy $POLICY --latencies 20,50,100,200,350,500 --out results/robot.json
```

| Latency per plan | Planner | One action per call | Next when empty | **Planned early** | Hardware | Commit |
|---|---|---|---|---|---|---|
| 20 ms | IK | 100% / 2.13 cm | 100% / 1.2 cm | 100% / 1.17 cm | Actions, 4 cores | `b4ddca4` |
| 100 ms | IK | 100% / 4.04 cm | 100% / 1.6 cm | 100% / 1.46 cm | Actions, 4 cores | `b4ddca4` |
| 200 ms | IK | 0% / 10.06 cm | 75% / 2.93 cm | 100% / 1.93 cm | Actions, 4 cores | `b4ddca4` |
| 350 ms | IK | 0% / 12.36 cm | 0% / 4.46 cm | 100% / 2.77 cm | Actions, 4 cores | `b4ddca4` |
| 500 ms | IK | 0% / 14.43 cm | 0% / 5.5 cm | 100% / 4.22 cm | Actions, 4 cores | `b4ddca4` |
| 20 ms | SmolVLA |  |  |  |  |  |
| 100 ms | SmolVLA |  |  |  |  |  |
| 200 ms | SmolVLA |  |  |  |  |  |
| 350 ms | SmolVLA |  |  |  |  |  |
| 500 ms | SmolVLA |  |  |  |  |  |

### Many robots, one planner

Sixteen robots share one planner that takes 100 ms per plan, about three times the load it can carry at full rate. The baseline serves them in arrival order. A plan is in time when the robot can still use it. Three runs of 10 s per row.

```bash
uv run dars compare-fleet --planner ik --latency 100 --out results/fleet-ik.json
uv run dars compare-fleet --policy $POLICY --out results/fleet.json
```

| Robots | Planner | Scheduler | Plans in time | Time stopped | Mean error | Hardware | Commit |
|---|---|---|---|---|---|---|---|
| 16 | IK | arrival order | 129 | 54.2% | 14.14 cm | Actions, 4 cores | `b4ddca4` |
| 16 | IK | **deadlines** | 311 | 16.7% | 9.61 cm | Actions, 4 cores | `b4ddca4` |
| 16 | SmolVLA | arrival order |  |  |  |  |  |
| 16 | SmolVLA | deadlines |  |  |  |  |  |

### Robot over a poor network

Planning takes 100 ms and three camera images cross the link with every request. Cells show success and mean error over 12 episodes. "Mobile" is 40 ms each way, 15 ms of jitter, 0.5% packet loss and 10 Mbit/s; the [write-up](docs/writeup.md#a-poor-network) defines the others.

```bash
MUJOCO_GL=egl uv run dars compare-network robot --planner ik --latency 100 --episodes 12 --out results/network-robot-ik.json
uv run dars compare-network robot --policy $POLICY --out results/network-robot.json
```

| Network | Planner | One action per call | **Planned early** | Hardware | Commit |
|---|---|---|---|---|---|
| wifi | IK | 0% / 10.09 cm | 100% / 2.02 cm | Actions, 4 cores | `b4ddca4` |
| mobile | IK | 0% / 11.65 cm | 100% / 2.72 cm | Actions, 4 cores | `b4ddca4` |
| congested | IK | 0% / 14.37 cm | 91.7% / 4.14 cm | Actions, 4 cores | `b4ddca4` |
| wifi | SmolVLA |  |  |  |  |
| mobile | SmolVLA |  |  |  |  |
| congested | SmolVLA |  |  |  |  |

### Voice: deadlines against arrival order

The baseline serves the same loaded models in arrival order, rejects nothing, and lets an interrupted reply run to its end. vLLM batches for both sides. A turn is missed when its first audio comes later than 1.5 s after the speaker finished, or never.

```bash
uv run dars make-recordings
uv run dars compare-voice --sessions 1,2,4,8,16,32 --out results/voice.json
```

| Sessions | Scheduler | Missed turns | First audio p50 / p95 | Barge-in p50 / p95 | GPU | Commit |
|---|---|---|---|---|---|---|
| 1 | arrival order | | | | | |
| 1 | deadlines | | | | | |
| 8 | arrival order | | | | | |
| 8 | deadlines | | | | | |
| 16 | arrival order | | | | | |
| 16 | deadlines | | | | | |
| 32 | arrival order | | | | | |
| 32 | deadlines | | | | | |

### Voice: what each part adds

One part of the design is left out per row, at a load where turns are missed.

```bash
uv run dars compare-voice --ablate --sessions 16 --llm-small Qwen/Qwen2.5-0.5B-Instruct --out results/voice-ablation.json
```

| Variant | Missed turns | First audio p95 | Barge-in p95 | Small model used | Tokens generated | GPU | Commit |
|---|---|---|---|---|---|---|---|
| everything | | | | | | | |
| no deadlines | | | | | | | |
| no admission | | | | | | | |
| no cancellation | | | | | | | |
| no fallback | | | | | | | |
| arrival order | | | | | | | |

### Voice over a poor network

The audio lead is how far ahead of playback the gateway sends. "Silence" is measured at the client, from the end of the user's speech.

```bash
uv run dars compare-network voice --out results/network-voice.json
```

| Network | Audio lead | Missed turns | Silence p50 / p95 | Gap per turn | GPU | Commit |
|---|---|---|---|---|---|---|
| mobile | 300 ms | | | | | |
| congested | 300 ms | | | | | |
| congested | 800 ms | | | | | |

## Design

```
 client ──WebSocket──▶ gateway ──▶ scheduler ──┬─▶ stt     faster-whisper
   ▲                      │        (deadlines, │
   └── audio, actions ────┘         cancels)   ├─▶ llm     vLLM
                                               ├─▶ tts     Kokoro
                                               └─▶ policy  SmolVLA
```

**The hard problem** is that a GPU shared by several users finishes everyone's work late if it treats all work alike. The scheduler decides what runs next, what is not worth starting, and what to stop.

**Least slack first.** Slack is the time to the deadline minus the work still to do. Plain earliest-deadline-first ignores the second part, so it starts long jobs too late. A streaming job is ranked by its next output only: a long reply is not urgent once its first words are out.

**Deadlines go into the engine.** vLLM keeps generating whether or not its output is read, so pausing the reader saves nothing. Each request's deadline is passed to vLLM as its priority instead, and an interruption aborts the request inside vLLM, even before its first token.

**Work that cannot make it is refused.** If the queue ahead already takes longer than the deadline allows, the request is rejected at once, before it can make other requests late too. This applies to whole turns. A sentence of a reply already under way is never refused, since a late sentence is better than a hole.

**A smaller model answers when the main one is late.** It starts at the last moment it can still meet the deadline, or at once if the main model refuses or crashes. The first to speak wins and the other is cancelled. While the main model is on time, the small one does no work.

**A turn lasts as long as the listener hears it.** The models finish a reply well before it has been spoken. The gateway sends audio at playback speed, at most 300 ms ahead, so an interruption always finds the reply still running and little audio is left in the client. A later sentence is due when the audio before it runs out, which leaves room for other sessions.

**The robot never waits.** A plan covers many control ticks. A late plan skips the ticks that have passed. When the plan runs out, the arm holds its pose, then brakes, and refuses any plan made before it stopped, because it is no longer where that plan assumed. The deadline of a policy call is the time left before that stop. A plan that would miss it is dropped from the queue, because running it would only delay the next robot.

**Failures stay small.** A model step that hangs fails its request after a time limit, and new requests for that model fail at once until it returns. The robot stops, reconnects and carries on when the gateway comes back. A crash, a bad frame or a client that stops reading ends one turn or one session.

**Rejected choices:**

- *A fixed priority per stage.* It cannot tell a late session from an early one.
- *Running both language models from the start.* It would double the load exactly when the GPU is busy.
- *Averaging overlapping action chunks.* It smooths the motion, but mixes in plans made from older observations, which is the effect being measured.
- *Cutting turns by arrival time.* The speech detector counts audio time, so network jitter does not move a turn boundary and a replay cuts the same turns every time.

## Tests

```bash
uv run pytest             # scheduler, gateway, voice and robot logic
uv run pytest -m gpu      # each model on a CUDA device
```

## Resume names

This repository appears in job applications as Duplex Speech Serving Lab, RoboWorld Replay and Tabletop Robot Validation Rig.

## Licence

[MIT](LICENSE). The models are downloaded from their publishers and keep their own licences.
