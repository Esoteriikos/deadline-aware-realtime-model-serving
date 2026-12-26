# deadline-aware-realtime-model-serving

A model server that answers within a strict time limit. It asks one question: can several users share a GPU and still each get their answer on time, both in spoken conversation and in robot control?

- **Voice:** speech in, speech out, streaming at every stage. You can interrupt the reply by talking.
- **Robot:** a control loop that keeps acting on its current plan while the next one is computed, and stops safely if the next one does not come.

Both run through the same deadline scheduler, and both write a trace of where each millisecond went.

## Quickstart

You need Linux with an NVIDIA GPU, Python 3.12 or 3.13, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Esoteriikos/deadline-aware-realtime-model-serving
cd deadline-aware-realtime-model-serving
uv sync --all-extras
# faster-whisper finds its CUDA libraries through this path
export LD_LIBRARY_PATH=$(uv run python -c "import nvidia.cublas.lib as b, nvidia.cudnn.lib as d; print(':'.join([list(b.__path__)[0], list(d.__path__)[0]]))")

uv run dars serve
```

This loads faster-whisper `small`, `Qwen/Qwen2.5-1.5B-Instruct` on vLLM, and Kokoro-82M, then prints the address it listens on. In a second terminal:

```bash
uv run dars talk "What should I pack for Norway in March?" "Wait, I meant in July." \
    --out reply.wav --trace trace.json
uv run dars view trace.json --html timeline.html
```

The second sentence interrupts the reply to the first. `talk` prints what was heard and said, the time to first audio, how long the interruption took, and one line per stage with its deadline. `view` draws those stages as a timeline. Pass WAV files instead of text to go through speech-to-text as well.

### Robot

The arm is a six-joint MuJoCo model that has to keep its tip on a drifting target. SmolVLA sees three cameras and the joint positions. The base checkpoint does not know this task, so record demonstrations and fine-tune it first:

```bash
uv run dars robot-demos data/reach --episodes 100
uv run lerobot-train --policy.path=lerobot/smolvla_base --policy.push_to_hub=false \
    --dataset.repo_id=local/reach --dataset.root=data/reach \
    --output_dir=outputs/reach --batch_size=64 --steps=20000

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

### Voice: deadlines against arrival order

The baseline serves the same loaded models in arrival order, rejects nothing, and lets an interrupted reply run to its end. vLLM batches for both sides. A turn is missed when its first audio comes later than 1.5 s after the speaker finished, or never.

```bash
uv run dars make-recordings
uv run dars compare-voice --sessions 1,2,4,8,16 --out results/voice.json
```

| Sessions | Scheduler | Missed turns | First audio p50 / p95 | Barge-in p50 / p95 | GPU | Commit |
|---|---|---|---|---|---|---|
| 1 | arrival order | | | | | |
| 1 | deadlines | | | | | |
| 4 | arrival order | | | | | |
| 4 | deadlines | | | | | |
| 16 | arrival order | | | | | |
| 16 | deadlines | | | | | |

The rows for one session show what the scheduler costs when there is nobody to share with.

### Robot: task success as the policy gets slower

The baseline asks the policy for one action at a time. Every policy call is padded to the latency in the first column.

```bash
uv run dars compare-robot --policy outputs/reach/checkpoints/last/pretrained_model \
    --latencies 20,50,100,200,350,500 --out results/robot.json
```

| Policy latency | Action chunks | Success | Time on target | Safe stops | GPU | Commit |
|---|---|---|---|---|---|---|
| 20 ms | no | | | | | |
| 20 ms | yes | | | | | |
| 200 ms | no | | | | | |
| 200 ms | yes | | | | | |
| 500 ms | no | | | | | |
| 500 ms | yes | | | | | |

Each JSON file also records the GPU, library versions, commit and command.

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

**A turn lasts as long as the listener hears it.** The models finish a reply well before it has been spoken. The gateway sends audio at playback speed, at most 300 ms ahead, so an interruption always finds the reply still running and little audio is left in the client. A later sentence is due when the audio before it runs out, which leaves room for other sessions.

**The robot never waits.** A plan covers many control ticks. A late plan skips the ticks that have passed. When the plan runs out, the arm holds its pose, then brakes, and refuses any plan made before it stopped, because it is no longer where that plan assumed. The deadline of a policy call is the time left before that stop.

**Rejected choices:**

- *A fixed priority per stage.* It cannot tell a late session from an early one.
- *Averaging overlapping action chunks.* It smooths the motion, but mixes in plans made from older observations, which is the effect being measured.
- *Cutting turns by arrival time.* The speech detector counts audio time, so network jitter does not move a turn boundary and a replay cuts the same turns every time.

## Tests

```bash
uv run pytest             # scheduler, gateway, voice and robot logic
uv run pytest -m gpu      # each model on a CUDA device
```

## Limits

- One process and one GPU. Each model has its own queue, so the scheduler does not trade speech-to-text work against language model work.
- A step is never cut short. Cancelling waits for the Whisper segment or Kokoro sentence being computed. Only vLLM requests stop midway.
- Admission relies on time estimates measured at startup. Under heavy batching each request slows down, and the estimates turn optimistic.
- A rejected voice turn is silent. There is no smaller model to fall back to.
- Speech is detected by loudness alone, so a loud room can interrupt a reply. The client must cancel echo when it plays through speakers.
- An interrupted exchange is not kept in the conversation history.
- The gateway has no authentication or encryption. It listens on localhost by default.
- vLLM needs Linux. The other models, the client, the arm and the viewer also run on Windows.

## Resume names

This repository appears in job applications as Duplex Speech Serving Lab, RoboWorld Replay and Tabletop Robot Validation Rig.
