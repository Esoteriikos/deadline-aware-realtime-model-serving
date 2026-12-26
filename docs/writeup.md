# Answering on time: one GPU, several people and robots

## The question

A spoken reply that starts two seconds late feels broken. A robot that waits for its next plan stands still or, worse, keeps following an old one. Both need an answer by a certain moment, and both usually share a GPU with others. Can one server give each of them their answer on time, and what does it take?

The hard part is that a GPU works through what it is given. If it treats all work alike, everyone's work finishes late together once there is too much of it.

## The design

One process holds a WebSocket gateway, a scheduler, and one worker per model: faster-whisper, vLLM, Kokoro and SmolVLA. A worker produces its output in steps, such as a token, a sentence of speech or a chunk of robot actions. Between steps the scheduler can switch to other work or stop.

### Who goes first

The scheduler runs the job with the least slack, which is the time to its deadline minus the work still to do. A streaming job counts only its next output. Once a reply has started, its next token is due when the listener needs it, so a long reply gives way to a new question.

vLLM is different. It batches requests itself and keeps generating whether or not anyone reads the output, so choosing whom to read from changes nothing. The deadline is therefore handed to vLLM as the request's priority, and a cancelled request is aborted inside the engine.

### What is not worth starting

- A voice turn that cannot make its deadline is refused when it arrives, before it makes others late.
- A robot plan can also expire in the queue. Under overload the latest plans have the least slack, so without this rule they would run first, for robots that have already stopped.
- A sentence in the middle of a reply is never refused. A late sentence is better than a hole.

### When the main model is late

A smaller language model waits next to the main one. It starts at the last moment it could still answer in time, or at once if the main one refuses or crashes. The first to produce a word wins and the other is cancelled. This needs no forecast of the queue inside vLLM, and costs nothing while the main model is on time.

### Being interrupted

Models finish a reply seconds before it has been spoken. If the server sent audio as fast as it was made, a turn would be over before the user heard it, and there would be nothing left to interrupt. So audio goes out at playback speed, at most 300 ms ahead. Speech from the user cancels every job of the turn.

### Never waiting for a plan

The robot's loop runs at 20 Hz and never waits. It asks for the next plan every ten ticks while it still follows the current one. A plan made from the observation at tick *k* gives an action for tick *k + i*; those that are already past are skipped. When the actions run out the arm holds its pose for five ticks and then brakes. After a stop it refuses plans made before the stop, since they start from a pose it no longer has.

### When something fails

| Failure | What happens |
|---|---|
| A model step hangs | The request fails after a time limit. The model's slot stays taken until the step returns, and new requests fail at once, so callers can react. |
| A model crashes | The turn ends, or the small model takes over. The session goes on. |
| The gateway goes away | The robot stops safely, reconnects and carries on. |
| A plan has missing or non-finite numbers | It is refused. Joint targets are also limited in range and speed. |
| A client sends garbage, too much, or stops reading | Only its own session ends. |

Each row has a test in `tests/test_failures.py`, along with forty sessions that come, interrupt and vanish at random and have to leave nothing behind.

## Measurements

These were taken on GitHub Actions (`ubuntu-latest`, 4 cores, MuJoCo 4.2.0) with the workflow `measure.yml`, at commit `b4ddca4`. The planner is inverse kinematics that is told the target's position and velocity. That removes a learned policy's own mistakes and leaves the cost of latency, sharing and the network. The latency of each plan is set by waiting, so these tables say how the system behaves at a given latency, not what latency a GPU reaches. The raw data, with every episode, is in [`results/`](../results/).

The task is to keep the tip of a six-joint arm within 3 cm of a target that circles at 5 cm/s. Success means doing so for a full second. "On target" and the mean error include the time to get there.

### Latency

| Latency ms | Planning | Success % | On target % | Mean error cm | Safe stops | Time stopped % | Time held % |
|---|---|---|---|---|---|---|---|
| 20 | one action per call | 100 | 91.3 | 2.13 | 0 | 0 | 49.5 |
| 20 | chunks, next when empty | 100 | 96 | 1.2 | 0 | 0 | 8.8 |
| 20 | chunks, planned early | 100 | 96 | 1.17 | 0 | 0 | 0 |
| 50 | one action per call | 100 | 87.3 | 3.04 | 0 | 0 | 65.6 |
| 50 | chunks, next when empty | 100 | 96 | 1.36 | 0 | 0 | 16.2 |
| 50 | chunks, planned early | 100 | 96 | 1.29 | 0 | 0 | 0 |
| 100 | one action per call | 100 | 82.6 | 4.04 | 0 | 0 | 73.1 |
| 100 | chunks, next when empty | 100 | 95.9 | 1.6 | 0 | 0 | 22.5 |
| 100 | chunks, planned early | 100 | 95.9 | 1.46 | 0 | 0 | 0 |
| 200 | one action per call | 0 | 22.5 | 10.06 | 220 | 55 | 34.4 |
| 200 | chunks, next when empty | 75 | 79.5 | 2.93 | 140 | 31.2 | 21.9 |
| 200 | chunks, planned early | 100 | 94.8 | 1.93 | 0 | 0 | 0 |
| 350 | one action per call | 0 | 5.7 | 12.36 | 180 | 61.2 | 28.1 |
| 350 | chunks, next when empty | 0 | 60.5 | 4.46 | 120 | 37.8 | 18.8 |
| 350 | chunks, planned early | 100 | 93 | 2.77 | 0 | 0 | 0 |
| 500 | one action per call | 0 | 1.6 | 14.43 | 160 | 63.1 | 25 |
| 500 | chunks, next when empty | 0 | 44.7 | 5.5 | 100 | 43.8 | 15.6 |
| 500 | chunks, planned early | 100 | 89.2 | 4.22 | 0 | 0 | 0 |
| 1000 | one action per call | 0 | 0 | 20.92 | 100 | 64.4 | 15.6 |
| 1000 | chunks, next when empty | 0 | 6.5 | 11.85 | 70 | 47.2 | 10.9 |
| 1000 | chunks, planned early | 0 | 11.3 | 9.34 | 0 | 0 | 0 |

One action per call works up to 100 ms, although the arm then waits 73% of the time. At 200 ms it breaks down: the arm runs out of actions on every step and brakes.

Chunks alone track as well as early planning up to 100 ms. The difference is that the arm pauses between them. At 200 ms the pause becomes long enough to trigger the safe stop, and success falls to 75%, then to 0% at 350 ms.

Asking early removes the pause altogether. The arm succeeds in every episode up to 500 ms, without one stop. What remains is the age of the plan: the mean error grows from 1.2 to 4.2 cm.

At 1000 ms every way of planning fails. The arm still never stops with early planning, but it follows plans that are one to one and a half seconds old, for a target that has turned away since. Planning ahead hides latency only as long as the plan stays true.

### Many robots on one planner

A plan takes 100 ms, so the planner makes ten per second. Each robot asks for up to two per second.

| Robots | Scheduler | Plans asked | Plans in time | Missed % | Plan p50 ms | Plan p95 ms | Success % | On target % | Mean error cm | Safe stops | Time stopped % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | arrival order | 60 | 60 | 0 | 101.79 | 101.86 | 100 | 97.2 | 1.23 | 0 | 0 |
| 1 | deadlines | 60 | 60 | 0 | 101.82 | 101.96 | 100 | 97.2 | 1.23 | 0 | 0 |
| 2 | arrival order | 120 | 120 | 0 | 101.76 | 192.63 | 100 | 96.6 | 1.39 | 0 | 0 |
| 2 | deadlines | 120 | 120 | 0 | 101.71 | 183.57 | 100 | 96.7 | 1.36 | 0 | 0 |
| 4 | arrival order | 240 | 240 | 0 | 101.79 | 183.78 | 100 | 96.5 | 1.37 | 0 | 0 |
| 4 | deadlines | 240 | 240 | 0 | 101.71 | 184.4 | 100 | 96.5 | 1.35 | 0 | 0 |
| 8 | arrival order | 309 | 309 | 0 | 782.15 | 808.61 | 91.7 | 58.9 | 3.74 | 0 | 0 |
| 8 | deadlines | 304 | 304 | 0 | 777.82 | 894.29 | 91.7 | 59.6 | 3.59 | 0 | 0 |
| 16 | arrival order | 316 | 129 | 59.2 | 1613.23 | 2589.18 | 4.2 | 6 | 14.14 | 122 | 54.2 |
| 16 | deadlines | 515 | 311 | 39.6 | 1214.76 | 1864.65 | 6.2 | 10.8 | 9.61 | 56 | 16.7 |
| 32 | arrival order | 319 | 78 | 75.5 | 3221.56 | 5355.53 | 3.1 | 2.3 | 20.12 | 73 | 54.5 |
| 32 | deadlines | 1713 | 312 | 81.8 | 1572.08 | 2212.46 | 13.5 | 7.6 | 15.62 | 150 | 43.8 |

Up to four robots the planner has time to spare and the two schedulers do the same. At eight the planner is saturated. Every plan still arrives in time, since a chunk lasts 2.5 s, and the order makes no difference: tracking suffers equally on both sides.

Beyond that the order matters. With 16 robots 311 plans arrive in time instead of 129, and with 32 robots 312 instead of 78. In arrival order most of the planner's work goes into plans for robots that have already stopped. The deadline scheduler drops those.

It does not rescue the task. The planner makes ten plans per second whatever the order, and the success rate stays at 6.2% for 16 robots and 13.5% for 32. The share of missed plans even goes up at 32, because a refused robot asks again after three ticks while in arrival order it waits. With 32 robots there are also more separate stops, since the arms start moving again more often. The time spent stopped is the fairer number.

### A poor network

Planning takes 100 ms, and three camera images cross the link with every request. The inverse-kinematics planner does not look at them, but a learned policy would need them. The relay adds delay, jitter, limited bandwidth and the waits TCP shows when packets are lost.

| Network | One-way delay | Mean jitter | Packet loss | Capacity |
|---|---|---|---|---|
| local | 0 ms | 0 ms | 0% | 1000 Mbit/s |
| wifi | 5 ms | 3 ms | 0.1% | 50 Mbit/s |
| mobile | 40 ms | 15 ms | 0.5% | 10 Mbit/s |
| congested | 80 ms | 40 ms | 2% | 4 Mbit/s |
| very poor | 150 ms | 80 ms | 5% | 1 Mbit/s |

| Network | Planning | Camera and network p50 ms | Success % | On target % | Mean error cm | Safe stops | Time stopped % | Time held % |
|---|---|---|---|---|---|---|---|---|
| local | one action per call | 130.25 | 0 | 30.8 | 9.37 | 156 | 48.1 | 40.6 |
| local | early, network subtracted | 131.07 | 100 | 94.8 | 1.93 | 0 | 0 | 0 |
| local | **early** (kept) | 131.03 | 100 | 94.8 | 1.93 | 0 | 0 | 0 |
| wifi | one action per call | 151.08 | 0 | 21.5 | 10.09 | 140 | 51.7 | 37.5 |
| wifi | early, network subtracted | 152.85 | 100 | 94.6 | 2.04 | 0 | 0 | 0 |
| wifi | **early** (kept) | 153.02 | 100 | 94.7 | 2.02 | 0 | 0 | 0 |
| mobile | one action per call | 264.49 | 0 | 8.5 | 11.65 | 124 | 55.8 | 32.7 |
| mobile | early, network subtracted | 270.63 | 100 | 93.2 | 2.72 | 0 | 0 | 0 |
| mobile | **early** (kept) | 270.27 | 100 | 93.2 | 2.72 | 0 | 0 | 0 |
| congested | one action per call | 465.84 | 0 | 1 | 14.37 | 98 | 61.6 | 26.2 |
| congested | early, network subtracted | 477.35 | 91.7 | 85.2 | 4.16 | 0 | 0 | 0 |
| congested | **early** (kept) | 475.76 | 91.7 | 85.4 | 4.14 | 0 | 0 | 0 |
| very poor | one action per call | 1022.31 | 0 | 0 | 20.08 | 62 | 67.3 | 16.2 |
| very poor | early, network subtracted | 1004.08 | 0 | 7.7 | 10.98 | 14 | 15.4 | 4.6 |
| very poor | **early** (kept) | 1063.56 | 0 | 10.6 | 10.05 | 6 | 7 | 3.2 |

The third column is everything outside the gateway: rendering three cameras in software, which takes about 130 ms on this machine, encoding them, and the way there and back. Together with 100 ms of planning, one action per call is past its limit even on the local network.

Early planning holds on all networks up to "congested", where 580 ms pass between looking and acting. It misses one episode of twelve there. On "very poor" it fails, as it does with 1000 ms of planning latency.

### On a GPU

Voice under load, the contribution of each part of the voice path, voice over a poor network, and the robot with SmolVLA are measured with the commands in the [GPU runbook](gpu-runbook.md). Their tables belong here once they have been run.

What the tests show so far, with test doubles that take a set time per step, is the direction of each effect and not its size: the same load generates fewer tokens and stops sooner with cancellation, starts replies sooner with deadlines, and misses fewer turns with the fallback (`tests/test_contribution.py`).

## What was rejected

- **A fixed priority per stage.** It cannot tell a session that is late from one that is early.
- **Interleaving language model sessions token by token in the scheduler.** This was the first plan. vLLM generates regardless of who reads.
- **Starting both language models at once.** It doubles the load exactly when the GPU is busy.
- **Averaging overlapping action chunks.** It smooths the motion but mixes in older observations.
- **Raw camera frames.** Three of them are 590 kB per request, which takes more than a second at 4 Mbit/s. JPEG brings that to about 17 kB.
- **WebRTC.** It would skip lost audio instead of waiting for it, and is the better transport for a product. It changes the client, not the scheduling question.
- **Taking the network out of the robot's deadline.** The gateway only starts counting when a request arrives, so the robot subtracted its recent network time from the deadline it sent. It gained nothing on four networks. On the worst one it caused 14 stops instead of 6, by refusing plans that would still have been useful. It was removed after this measurement, which is why the table has both rows.

## Where it loses

- **Early planning adds nothing when plans are fast.** Up to 100 ms, chunks that are asked for when the last one runs out reach the target as often and track within 0.15 cm as well.
- **Deadlines add nothing without overload.** Up to eight robots, arrival order does the same job.
- **Deadlines do not create capacity.** With 16 robots on a planner that can serve about five at full rate, nearly every episode fails under either scheduler.
- **Each model has its own queue.** The scheduler does not weigh speech-to-text work against language model work, although both use the same GPU.
- **Policy calls are not batched.** One plan at a time is a hard limit for fleets. The next step is to let the scheduler choose which robots share a batch.
- **A step cannot be cut short.** An interruption waits for the Whisper segment or Kokoro sentence being computed. Only vLLM stops midway.
- **Admission trusts estimates from startup.** Under heavy batching every request slows down, and the estimates become too optimistic.
- **The fallback covers a late first word.** If the main model stalls in mid-reply, the reply stalls.
- **A turn that both models refuse is silent.** The client is told why, but the user hears nothing.
- **Speech is detected by loudness.** A loud room can interrupt a reply, and the client has to cancel its own echo.
- **An interrupted exchange is forgotten,** and a voice session that loses its connection starts over.
- **There is no authentication or encryption.** The gateway listens on localhost unless told otherwise.
