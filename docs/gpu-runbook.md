# GPU runbook

Every measurement that needs a GPU, in the order to run it. Each command writes a JSON file in `results/` with the GPU, library versions, commit and command, and prints a table to copy into the README.

**Hardware:** one NVIDIA GPU with 24 GB, on Linux. The voice models use about 65% of it for vLLM (two engines) and 2 GB for speech. Fine-tuning takes about 4 hours on an A100 by LeRobot's own figure. A smaller card needs a smaller `--batch_size` and more time. Everything after fine-tuning also fits on 16 GB with a smaller `--llm-memory`.

**Total:** about 3.5 hours of comparisons, plus fine-tuning. Times other than fine-tuning are computed from the number and length of the runs, without model loading.

## 0. Install and check (15 min)

```bash
git clone https://github.com/Esoteriikos/deadline-aware-realtime-model-serving
cd deadline-aware-realtime-model-serving
uv sync --all-extras
export LD_LIBRARY_PATH=$(uv run python -c "import nvidia.cublas.lib as b, nvidia.cudnn.lib as d; print(':'.join([list(b.__path__)[0], list(d.__path__)[0]]))")
export MUJOCO_GL=egl          # renders the robot's cameras without a display

uv run pytest -m gpu          # one request through every model, and two vLLM engines at once
```

All four tests have to pass before the rest is worth running. Commit first, so that the results files name a commit without local changes.

## 1. Talk to it (5 min, level 1)

```bash
uv run dars serve --llm-small Qwen/Qwen2.5-0.5B-Instruct        # leave running
uv run dars talk "What should I pack for Norway in March?" "Wait, I meant in July." \
    --out reply.wav --trace trace.json
uv run dars view trace.json --html timeline.html
```

Expect two turns, the first marked as interrupted, and a `reply.wav` with speech in it. Stop the server before the next step.

## 2. Voice under load (12 min, level 2)

```bash
uv run dars make-recordings
uv run dars compare-voice --sessions 1,2,4,8,16,32 --out results/voice.json
```

Fills: README, "Voice: deadlines against arrival order".

If 32 sessions still miss nothing, raise `--sessions` until they do. The point where each side starts to miss is the result.

## 3. What each part adds (10 min, level 3)

Pick the smallest number of sessions at which step 2 missed turns, here 16:

```bash
uv run dars compare-voice --ablate --sessions 16 \
    --llm-small Qwen/Qwen2.5-0.5B-Instruct --out results/voice-ablation.json
```

Fills: README, "Voice: what each part adds".

## 4. Voice over a poor network (45 min, level 4)

```bash
uv run dars compare-network voice --out results/network-voice.json
```

Fills: README, "Voice over a poor network".

## 5. Teach SmolVLA the task (30 min, then about 4 h)

The base checkpoint does not know this arm or this task.

```bash
uv run dars robot-demos data/reach --episodes 100
uv run lerobot-train --policy.path=lerobot/smolvla_base --policy.push_to_hub=false \
    --policy.device=cuda --dataset.repo_id=local/reach --dataset.root=data/reach \
    --output_dir=outputs/reach --batch_size=64 --steps=20000 \
    --trackio.push_to_hub=false
export POLICY=outputs/reach/checkpoints/last/pretrained_model
```

LeRobot 0.7.1 uploads training logs to a Hugging Face Space by default if you are logged in. The last flag keeps them on the machine.

Check the result before measuring with it. The first command stays running:

```bash
uv run dars serve --workers policy --policy $POLICY
uv run dars robot --episodes 5
```

Most episodes should print `reached`. If not, record more demonstrations and train longer, since the next steps would only measure a policy that cannot do the task.

## 6. Robot as the policy gets slower (50 min, levels 2 and 3)

```bash
uv run dars compare-robot --policy $POLICY --latencies 20,50,100,200,350,500 \
    --out results/robot.json
```

Fills: README, "Robot: success as planning gets slower", the SmolVLA rows. A set latency below what the policy needs has no effect. The column `measured p50 ms` says what it really took.

## 7. Many robots on one GPU (10 min, level 4)

```bash
uv run dars compare-fleet --policy $POLICY --robots 1,2,4,8,16,32 --out results/fleet.json
```

Fills: README, "Many robots, one planner", the SmolVLA rows. Check `late ticks %`: above a few percent, the machine was too slow to drive that many robots and the row says little about the GPU. `--processes` spreads them over more cores.

## 8. Robot over a poor network (40 min, level 4)

```bash
uv run dars compare-network robot --policy $POLICY --out results/network-robot.json
```

Fills: README, "Robot over a poor network", the SmolVLA rows.

## Afterwards

1. Copy the rows into the README with the GPU name and commit from each JSON file, and commit the files in `results/`.
2. Add the full tables to `docs/writeup.md`, with what surprised you and where the design lost.
