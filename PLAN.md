# Plan: deadline-aware-realtime-model-serving

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

### System C: `deadline-aware-realtime-model-serving`

**Question:** can a model respond within a strict time limit, for both speech and robot control?

**Parts:** streaming gateway, deadline scheduler, model workers, voice client, robot simulator, latency viewer.

| Level | Features |
|---|---|
| 1 Works | Streaming input and output; voice conversation; a robot policy running in simulation |
| 2 Measured | Time budget for each stage; latency view per request; recorded sessions for replay |
| 3 Hard part | Cancel work on interruption; compute the next action before the current one ends; fall back to a smaller model when late |
| 4 Proven | Several callers or robots on one GPU; safe stop on a missed deadline; poor-network simulation |

- **Hard problem:** meeting deadlines when several users share one GPU.
- **Baseline:** the same models served one request after another, with no deadlines.
- **Done when:** missed deadlines and task success are reported as load rises.
- **Needs:** a Linux machine with a GPU that fits the speech and language models together. The policy can run on its own.

## Status

Updated 2026-12-26.

| Level | State |
|---|---|
| 1 Works | Code complete. Open: run the quickstart and `pytest -m gpu` on a CUDA machine. |
| 2 Measured | Comparison commands written. Open: fine-tune SmolVLA on the reach task, run both comparisons, fill the README tables. |
| 3 Hard part | Done: cancel on interruption, compute the next actions before the current ones end. Open: fall back to a smaller model when late. |
| 4 Proven | Done: safe stop. Open: many robots on one GPU, poor-network runs. |

What has been checked so far:

- Scheduler, gateway, voice pipeline, robot loop, recording and comparisons: tests with doubles, in CI on Linux and Windows.
- vLLM 0.36.0, LeRobot 0.7.1, Kokoro 0.9.4 and faster-whisper 1.2.1: the calls were written against the source of these versions. The workers have not run with real weights yet.

## Decisions

1. **The import name is `dars`.** Short for deadline-aware real-time serving.
2. **Least slack, not plain earliest deadline.** The plan said "deadline scheduler". Deadline alone ignores how much work is left.
3. **vLLM orders its own queue.** The plan assumed the scheduler could interleave sessions token by token. vLLM generates regardless of who reads, so the deadline is handed to it as a priority. Step-level interleaving still applies to the other models.
4. **The baseline is stronger than planned.** "One request after another" would leave vLLM idle between requests. The baseline uses vLLM batching in arrival order, without deadlines or cancellation.
5. **Reply audio is paced.** Sending it as fast as it was made ended the turn before the user heard it, so nothing was left to interrupt.
6. **A turn cut off in silence counts as missed** once its deadline has passed. The first version of the comparison left all such turns out, which hid the slowest ones.
7. **MuJoCo as the simulator.** The plan left this open. MuJoCo installs on Python 3.13 on Linux and Windows and renders cameras offscreen.
8. **Six joints and three cameras,** to match the inputs of `lerobot/smolvla_base`. The target drifts, because a still target forgives an old plan.
9. **SmolVLA has to be fine-tuned.** The plan did not mention it. The base checkpoint cannot do this task, so `dars robot-demos` records a dataset from an inverse-kinematics teacher.
10. **Windows timers.** asyncio sleeps there wake on a 15.6 ms tick by default. The package asks for a 1 ms timer and the selector event loop.
11. **Each model has its own queue.** Trading GPU time between models is the next part of the hard problem.
12. **Admission gates turns, not sentences.** Refusing one sentence left a hole in a reply that was already being spoken.
