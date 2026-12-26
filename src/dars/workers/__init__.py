"""Model workers. Every worker speaks the interface in :mod:`dars.workers.base`."""

from dars.workers.base import CancelToken, Worker, WorkerError
from dars.workers.fake import FakeWorker

__all__ = ["CancelToken", "FakeWorker", "Worker", "WorkerError"]
