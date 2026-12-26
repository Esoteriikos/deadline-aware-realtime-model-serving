"""Command line entry point: ``dars serve``, and more as each part lands."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from dars.clock import enable_precise_timing


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dars",
        description="Deadline-aware real-time model serving.",
    )
    parser.add_argument("--version", action="store_true", help="print the version and exit")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="run the streaming gateway")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8790)
    add_scheduler_args(serve)
    add_worker_args(serve)
    serve.add_argument("--trace", default=None, help="write the trace JSON here on exit")
    serve.add_argument("--record", default=None, help="save each session's input in this folder")
    serve.set_defaults(func=cmd_serve)

    talk = sub.add_parser("talk", help="speak WAV files or text to a running gateway")
    talk.add_argument("utterances", nargs="+", help="WAV paths or text; later ones interrupt")
    talk.add_argument("--url", default="ws://127.0.0.1:8790")
    talk.add_argument("--out", default=None, help="write the reply audio to this WAV")
    talk.add_argument("--trace", default=None, help="write the stage records as a trace JSON")
    talk.add_argument("--rate", type=float, default=1.0, help="speak this many times real time")
    talk.add_argument("--interrupt-after", type=float, default=0.3, help="seconds into reply")
    talk.add_argument("--deadline-ms", type=float, default=1500.0)
    talk.add_argument("--budget", action="append", default=[], help="stage=ms, repeatable")
    talk.add_argument("--max-tokens", type=int, default=48)
    talk.set_defaults(func=cmd_talk)

    rep = sub.add_parser("replay", help="send a recorded session to a running gateway")
    rep.add_argument("recording", help="JSONL file written by serve --record")
    rep.add_argument("--url", default="ws://127.0.0.1:8790")
    rep.add_argument("--trace", default=None, help="write the stage records as a trace JSON")
    rep.set_defaults(func=cmd_replay)

    view = sub.add_parser("view", help="show where the time went in a trace")
    view.add_argument("trace", help="trace JSON written by serve or talk")
    view.add_argument("--html", default=None, help="write the viewer with this trace as one page")
    view.add_argument("--png", default=None, help="write a picture of it (extra: browser)")
    view.add_argument("--hash", default="", help="png: a view copied from the address bar")
    view.add_argument("--session", action="append", default=None, help="only this session")
    view.set_defaults(func=cmd_view)

    ui = sub.add_parser("ui", help="open the deadline viewer in a browser")
    ui.add_argument("traces", nargs="*", help="trace JSON files, or folders of them")
    ui.add_argument("--port", type=int, default=8791)
    ui.add_argument("--no-open", action="store_true", help="only print the address")
    ui.set_defaults(func=cmd_ui)

    robot = sub.add_parser("robot", help="run a MuJoCo arm against a running gateway")
    robot.add_argument("--url", default="ws://127.0.0.1:8790")
    robot.add_argument("--episodes", type=int, default=1)
    robot.add_argument("--seconds", type=float, default=8.0)
    robot.add_argument(
        "--planning",
        default="early",
        choices=["single", "chunks", "early"],
        help="single: one call per action; chunks: next plan when empty; early: before that",
    )
    robot.add_argument("--task", default="Reach the red target.")
    robot.add_argument("--robots", type=int, default=1, help="how many at the same time")
    robot.add_argument("--seed", type=int, default=0, help="where the first target starts")
    robot.add_argument(
        "--burst", type=int, default=0, help="this many more robots join for a while"
    )
    robot.add_argument("--burst-at", type=float, default=4.0, help="when they join, s")
    robot.add_argument("--burst-seconds", type=float, default=3.0, help="how long they stay")
    robot.add_argument("--trace", default=None, help="write plans and arm error as a trace JSON")
    robot.add_argument(
        "--planner",
        default="gateway",
        choices=["gateway", "ik"],
        help="ik: no server needed, plans with inverse kinematics that is told the target",
    )
    robot.add_argument("--latency", type=float, default=100.0, help="ik: ms each plan takes")
    robot.set_defaults(func=cmd_robot)

    demos = sub.add_parser("robot-demos", help="record a LeRobot dataset to fine-tune SmolVLA")
    demos.add_argument("root", help="new folder for the dataset")
    demos.add_argument("--episodes", type=int, default=100)
    demos.set_defaults(func=cmd_robot_demos)

    recs = sub.add_parser("make-recordings", help="speak the conversations to compare on")
    recs.add_argument("folder", nargs="?", default="recordings")
    recs.add_argument("--device", default="cuda")
    recs.set_defaults(func=cmd_make_recordings)

    voice = sub.add_parser("compare-voice", help="deadlines against arrival order, on replays")
    voice.add_argument("--recordings", default="recordings", help="folder of JSONL recordings")
    voice.add_argument("--sessions", type=_ints, default=[1, 2, 4, 8, 16], help="e.g. 1,2,4")
    voice.add_argument("--repeats", type=int, default=3)
    voice.add_argument(
        "--ablate", action="store_true", help="also leave out each part of the design in turn"
    )
    voice.add_argument("--out", default="results/voice.json")
    add_worker_args(voice)
    voice.set_defaults(func=cmd_compare_voice, order="slack")

    arm = sub.add_parser("compare-robot", help="task success as policy latency rises")
    arm.add_argument("--latencies", type=_ints, default=[20, 50, 100, 200, 350, 500], help="ms")
    arm.add_argument("--episodes", type=int, default=20, help="per latency and way of planning")
    add_planner_arg(arm)
    arm.add_argument("--task", default="Reach the red target.")
    arm.add_argument("--out", default="results/robot.json")
    add_worker_args(arm)
    arm.set_defaults(func=cmd_compare_robot, order="slack", workers="policy")

    fleet = sub.add_parser("compare-fleet", help="many robots sharing one policy")
    fleet.add_argument("--robots", type=_ints, default=[1, 2, 4, 8, 16, 32], help="e.g. 1,4,16")
    fleet.add_argument("--repeats", type=int, default=3)
    fleet.add_argument("--latency", type=float, default=0.0, help="pad each plan to this many ms")
    fleet.add_argument("--processes", type=int, default=4, help="processes that drive the robots")
    fleet.add_argument("--task", default="Reach the red target.")
    fleet.add_argument("--out", default="results/fleet.json")
    add_planner_arg(fleet)
    add_worker_args(fleet)
    fleet.set_defaults(func=cmd_compare_fleet, order="slack", workers="policy")

    net = sub.add_parser("compare-network", help="the same work over worse and worse networks")
    net.add_argument("path", choices=["voice", "robot"])
    net.add_argument(
        "--networks",
        type=lambda s: s.split(","),
        default=["local", "wifi", "mobile", "congested", "very poor"],
        help="names from dars.network.PROFILES",
    )
    net.add_argument("--out", default=None, help="default: results/network-<path>.json")
    net.add_argument("--recordings", default="recordings", help="voice: folder of recordings")
    net.add_argument("--leads", type=_ints, default=[100, 300, 800], help="voice: audio lead, ms")
    net.add_argument("--repeats", type=int, default=3, help="voice: runs of each recording")
    net.add_argument("--episodes", type=int, default=20, help="robot: per network and variant")
    net.add_argument("--latency", type=float, default=0.0, help="robot: pad each plan, ms")
    net.add_argument("--parallel", type=int, default=1, help="robot: ik episodes side by side")
    net.add_argument("--task", default="Reach the red target.")
    add_planner_arg(net)
    add_worker_args(net)
    net.set_defaults(func=cmd_compare_network, order="slack", workers="policy")
    return parser


def _planners(args: argparse.Namespace, count: int) -> list:
    if args.planner == "ik":
        from dars.robot.expert import IKPlanner

        return [IKPlanner() for _ in range(count)]
    return make_workers(args)


def add_planner_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--planner",
        default="smolvla",
        choices=["smolvla", "ik"],
        help="ik: inverse kinematics that is told where the target is, no cameras",
    )


def _ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",")]


def add_scheduler_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--order",
        default="slack",
        choices=["slack", "fifo"],
        help="slack: least slack first (design); fifo: arrival order (baseline)",
    )
    p.add_argument("--no-admission", action="store_true", help="never reject hopeless work")
    p.add_argument("--no-cancel", action="store_true", help="ignore cancellation (baseline)")


def make_scheduler(args: argparse.Namespace, workers):
    from dars.scheduler import Scheduler

    return Scheduler(
        workers,
        order=args.order,
        admission=not args.no_admission,
        honor_cancel=not args.no_cancel,
    )


WORKER_NAMES = ("stt", "llm", "tts", "policy")


def add_worker_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--workers",
        default="stt,llm,tts",
        help="comma-separated models to load: stt, llm, tts, policy",
    )
    p.add_argument("--stt-model", default="small", help="faster-whisper model size or path")
    p.add_argument("--llm-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--llm-memory", type=float, default=0.5, help="GPU fraction given to vLLM")
    p.add_argument(
        "--llm-small", default=None, help="smaller model that answers when --llm-model is late"
    )
    p.add_argument("--llm-small-memory", type=float, default=0.15, help="GPU fraction for it")
    p.add_argument("--tts-voice", default="af_heart", help="Kokoro voice")
    p.add_argument("--policy", default="lerobot/smolvla_base", help="SmolVLA checkpoint")
    p.add_argument("--device", default="cuda", help="device for speech and policy models")


def make_workers(args: argparse.Namespace) -> list:
    """Build the requested workers. Model libraries are imported at warmup."""
    from dars.workers.llm import VLLMWorker
    from dars.workers.policy import SmolVLAWorker
    from dars.workers.stt import WhisperWorker
    from dars.workers.tts import KokoroWorker

    build = {
        "stt": lambda: WhisperWorker(args.stt_model, device=args.device.split(":")[0]),
        "llm": lambda: VLLMWorker(
            args.llm_model,
            gpu_memory_utilization=args.llm_memory,
            use_deadlines=args.order == "slack",
        ),
        "llm-small": lambda: VLLMWorker(
            args.llm_small,
            gpu_memory_utilization=args.llm_small_memory,
            use_deadlines=args.order == "slack",
            name="llm-small",
        ),
        "tts": lambda: KokoroWorker(args.tts_voice, device=args.device),
        "policy": lambda: SmolVLAWorker(args.policy, device=args.device),
    }
    names = [n.strip() for n in args.workers.split(",") if n.strip()]
    if args.llm_small and "llm" in names:
        names.append("llm-small")
    unknown = sorted(set(names) - {*WORKER_NAMES, "llm-small"})
    if unknown:
        raise SystemExit(f"unknown workers: {', '.join(unknown)} (choose from {WORKER_NAMES})")
    return [build[n]() for n in names]


def cmd_serve(args: argparse.Namespace) -> int:
    from dars.compare.common import describe_run
    from dars.gateway import Gateway

    async def run() -> None:
        workers = make_workers(args)
        scheduler = make_scheduler(args, workers)
        scheduler.trace.meta["run"] = describe_run()
        models = (getattr(w, "model_name", None) or getattr(w, "checkpoint", "") for w in workers)
        named = (f"{w.name} {m}".strip() for w, m in zip(workers, models, strict=True))
        scheduler.trace.meta["about"] = f"Gateway with {', '.join(named)}."
        gateway = Gateway(scheduler, host=args.host, port=args.port, record_dir=args.record)
        async with gateway:
            print(f"dars gateway listening on {gateway.url} (workers={args.workers})", flush=True)
            try:
                await asyncio.Event().wait()
            except (KeyboardInterrupt, asyncio.CancelledError):
                pass
            finally:
                if args.trace:
                    scheduler.trace.save(args.trace)
                    print(f"trace written to {args.trace}")

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    return 0


def cmd_talk(args: argparse.Namespace) -> int:
    from dars.protocol import StartOptions
    from dars.voice.client import format_report, load_utterance, save_reply, talk

    budgets = {}
    for spec in args.budget:
        stage, _, ms = spec.partition("=")
        budgets[stage] = float(ms)
    options = StartOptions(
        mode="voice",
        deadline_ms=args.deadline_ms,
        budgets_ms=budgets,
        options={"max_tokens": args.max_tokens},
    )
    utterances = [load_utterance(u) for u in args.utterances]
    printed = {"tokens": False}

    def on_frame(frame) -> None:
        if isinstance(frame, dict) and frame["type"] == "token":
            print(frame["text"], end="", flush=True)
            printed["tokens"] = True
        elif isinstance(frame, dict) and frame["type"] == "done" and printed["tokens"]:
            print(flush=True)
            printed["tokens"] = False

    result = asyncio.run(
        talk(
            args.url,
            utterances,
            options,
            rate=args.rate,
            interrupt_after_s=args.interrupt_after,
            on_frame=on_frame,
        )
    )
    print(format_report(result))
    if args.out:
        save_reply(result, args.out)
        print(f"reply audio written to {args.out}")
    if args.trace:
        result.trace().save(args.trace)
        print(f"trace written to {args.trace}")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    from dars.recording import Recording, replay
    from dars.viewer import table

    result = asyncio.run(replay(args.url, Recording.load(args.recording)))
    for i, (reply, interrupted) in enumerate(
        zip(result.replies, result.interrupted, strict=True), 1
    ):
        print(f"turn {i}{' (interrupted)' if interrupted else ''}: {reply.strip()}")
    print(table(result.records))
    if args.trace:
        result.trace().save(args.trace)
        print(f"trace written to {args.trace}")
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    from pathlib import Path

    from dars.trace import Trace
    from dars.viewer import render_html, save_picture, table

    trace = Trace.load(args.trace)
    if args.html or args.png:
        page = render_html(trace, args.session, Path(args.trace).name)
        if args.html:
            Path(args.html).write_text(page, encoding="utf-8")
            print(f"page written to {args.html}")
        if args.png:
            save_picture(page, args.png, view=args.hash)
            print(f"picture written to {args.png}")
        return 0
    for sid in args.session or dict.fromkeys(r.session_id for r in trace.records):
        print(f"session {sid}")
        print(table(trace.for_session(sid).records))
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    import webbrowser

    from dars.viewer import make_server

    try:
        server = make_server(args.traces, args.port)
    except OSError as error:  # a missing file, or a port in use
        raise SystemExit(f"cannot start the viewer: {error}") from None
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"deadline viewer on {url} (Ctrl+C to stop)", flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


def cmd_robot(args: argparse.Namespace) -> int:
    from contextlib import AsyncExitStack

    from dars.client import Connection
    from dars.compare.common import describe_run
    from dars.gateway import Gateway
    from dars.protocol import StartOptions
    from dars.robot.arm import ReachArm
    from dars.robot.loop import run_episode
    from dars.scheduler import Scheduler
    from dars.trace import Trace

    ik = args.planner == "ik"
    log = Trace(meta={"run": describe_run()})
    log.meta["about"] = (
        f"{args.robots} MuJoCo arm{'s'[: args.robots > 1]} following a moving target. "
        + (
            "Planner: inverse kinematics that is told where the target is, "
            f"with every plan held back until {args.latency:g} ms have passed."
            if ik
            else f"Planner: the policy served at {args.url}."
        )
    )
    if args.burst:
        log.meta["about"] += (
            f" Burst: {args.burst} more arms join after {args.burst_at:g} s"
            f" for {args.burst_seconds:g} s."
        )

    async def drive(url: str, robot: int) -> None:
        """One arm. Those past ``--robots`` are the burst: they join late and leave early."""
        guest = robot - args.robots
        arm = ReachArm()
        try:
            # Robots do not start in step.
            await asyncio.sleep(robot * 0.07 if guest < 0 else args.burst_at + guest * 0.07)
            for episode in range(args.episodes if guest < 0 else 1):
                number = robot + episode * args.robots
                seed = args.seed + (number if guest < 0 else 1000 + guest)
                name = f"robot-{number + 1}" if guest < 0 else f"burst-{guest + 1}"
                options = StartOptions(mode="robot", session=name, options={"task": args.task})
                async with Connection(url, options) as c:
                    r = await run_episode(
                        c,
                        arm,
                        seed=seed,
                        seconds=args.seconds if guest < 0 else args.burst_seconds,
                        planning=args.planning,
                        cameras=not ik,
                        scene=ik,
                        log=log,
                    )
                print(
                    f"{options.session}: {'reached' if r.success else 'missed'}, "
                    f"on target {r.on_target:.0%}, mean error {r.mean_error_m * 100:.1f} cm, "
                    f"safe stops {r.safe_stops}, held {r.held_ticks} of {r.ticks} ticks"
                )
        finally:
            arm.close()

    async def run() -> None:
        async with AsyncExitStack() as stack:
            url = args.url
            if ik:
                from dars.compare.robot import PaddedWorker
                from dars.robot.expert import IKPlanner

                planner = PaddedWorker(IKPlanner())
                planner.latency_s = args.latency / 1000.0
                url = (await stack.enter_async_context(Gateway(Scheduler([planner]), port=0))).url
            await asyncio.gather(*(drive(url, i) for i in range(args.robots + args.burst)))

    asyncio.run(run())
    if args.trace:
        log.save(args.trace)
        print(f"trace written to {args.trace}")
    return 0


def cmd_robot_demos(args: argparse.Namespace) -> int:
    from dars.robot.expert import record_demonstrations

    record_demonstrations(args.root, episodes=args.episodes)
    print(f"{args.episodes} episodes written to {args.root}")
    return 0


def cmd_make_recordings(args: argparse.Namespace) -> int:
    from dars.compare.recordings import make_recordings

    for path in asyncio.run(make_recordings(args.folder, device=args.device)):
        print(path)
    return 0


def _load_recordings(folder: str) -> list:
    from pathlib import Path

    from dars.recording import Recording

    paths = sorted(Path(folder).glob("*.jsonl"))
    if not paths:
        raise SystemExit(f"no recordings in {folder}; run: dars make-recordings")
    return [Recording.load(p) for p in paths]


def cmd_compare_voice(args: argparse.Namespace) -> int:
    from dars.compare.common import markdown, write_results
    from dars.compare.voice import BASELINE_AND_OURS, COLUMNS, VARIANTS, compare

    recordings = _load_recordings(args.recordings)
    if args.ablate and not args.llm_small:
        raise SystemExit("--ablate needs --llm-small, or the fallback has nothing to fall back to")
    variants = tuple(VARIANTS) if args.ablate else BASELINE_AND_OURS
    rows = asyncio.run(
        compare(
            make_workers(args),
            recordings,
            args.sessions,
            args.repeats,
            variants=variants,
            report=print,
        )
    )
    write_results(args.out, rows, recordings=len(recordings), repeats=args.repeats)
    print(markdown(rows, COLUMNS))
    print(f"written to {args.out}")
    return 0


def cmd_compare_robot(args: argparse.Namespace) -> int:
    from dars.compare.common import markdown, write_results
    from dars.compare.robot import COLUMNS, compare

    planners = _planners(args, count=10)  # with ik, ten episodes side by side
    rows, episodes = asyncio.run(
        compare(
            planners,
            args.latencies,
            args.episodes,
            task=args.task,
            cameras=args.planner != "ik",
            report=print,
        )
    )
    planner = args.policy if args.planner == "smolvla" else args.planner
    write_results(args.out, rows, planner=planner, episodes=episodes)
    print(markdown(rows, COLUMNS))
    print(f"written to {args.out}")
    return 0


def cmd_compare_fleet(args: argparse.Namespace) -> int:
    from dars.compare.common import markdown, write_results
    from dars.compare.fleet import COLUMNS, compare

    (planner,) = _planners(args, count=1)
    rows, episodes = asyncio.run(
        compare(
            planner,
            args.robots,
            args.repeats,
            latency_ms=args.latency,
            task=args.task,
            cameras=args.planner != "ik",
            processes=args.processes,
            report=print,
        )
    )
    name = args.policy if args.planner == "smolvla" else args.planner
    write_results(args.out, rows, planner=name, latency_ms=args.latency, episodes=episodes)
    print(markdown(rows, COLUMNS))
    print(f"written to {args.out}")
    return 0


def cmd_compare_network(args: argparse.Namespace) -> int:
    from dars.compare import network
    from dars.compare.common import markdown, write_results

    if args.path == "robot":
        rows, episodes = asyncio.run(
            network.compare_robot(
                _planners(args, count=args.parallel if args.planner == "ik" else 1),
                args.networks,
                args.episodes,
                latency_ms=args.latency,
                task=args.task,
                scene=args.planner == "ik",
                report=print,
            )
        )
        columns, detail = network.ROBOT_COLUMNS, {"planner": args.planner, "episodes": episodes}
    else:
        recordings = _load_recordings(args.recordings)
        args.workers = "stt,llm,tts"
        rows = asyncio.run(
            network.compare_voice(
                make_workers(args),
                recordings,
                args.networks,
                args.leads,
                args.repeats,
                report=print,
            )
        )
        columns, detail = network.VOICE_COLUMNS, {"repeats": args.repeats}
    out = args.out or f"results/network-{args.path}.json"
    write_results(out, rows, **detail)
    print(markdown(rows, columns))
    print(f"written to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    enable_precise_timing()
    if args.version:
        from dars import __version__

        print(__version__)
        return 0
    if args.command is None:
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
