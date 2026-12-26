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
    serve.add_argument("--port", type=int, default=8765)
    add_scheduler_args(serve)
    serve.add_argument(
        "--workers",
        default="fake",
        choices=["fake", "cpu"],
        help="fake: deterministic workers; cpu: real speech, language and policy models",
    )
    serve.add_argument("--trace", default=None, help="write the trace JSON here on exit")
    serve.set_defaults(func=cmd_serve)
    return parser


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


def make_workers(kind: str):
    from dars.workers.fake import FakeWorker

    if kind == "fake":
        return [
            FakeWorker("fake", step_seconds=0.02),
            FakeWorker("stt", step_seconds=0.05, default_steps=1),
            FakeWorker("llm", step_seconds=0.02, default_steps=20),
            FakeWorker("tts", step_seconds=0.03, default_steps=1),
            FakeWorker("policy", step_seconds=0.03, default_steps=1),
        ]
    raise SystemExit(f"workers {kind!r} are not available yet")


def cmd_serve(args: argparse.Namespace) -> int:
    from dars.gateway import Gateway

    async def run() -> None:
        scheduler = make_scheduler(args, make_workers(args.workers))
        gateway = Gateway(scheduler, host=args.host, port=args.port)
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
