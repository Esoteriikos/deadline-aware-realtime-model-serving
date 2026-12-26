"""Model workers. Every worker speaks the interface in :mod:`dars.workers.base`."""

from dars.workers.base import CancelToken, Worker, WorkerError

__all__ = ["CancelToken", "Worker", "WorkerError"]
