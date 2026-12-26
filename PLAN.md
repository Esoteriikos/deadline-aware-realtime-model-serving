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
- **Needs:** a GPU that fits the speech, language and policy models you choose. Check this before starting.
