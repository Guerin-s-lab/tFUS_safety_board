"""Background jobs for the long tasks (data preparation, pre-calculation).

A job runs a function in a thread; the caller polls its status, reads its log and can cancel it.
"""

import collections
import threading
import time
import traceback


class Cancelled(Exception):
    """Raised inside a job when it was cancelled."""


class Job:
    """One background task."""

    def __init__(self, job_id, kind, description):
        """Create a job in the `queued` state."""
        self.id = job_id
        self.kind = kind
        self.description = description
        self.state = "queued"          # queued, running, done, failed, cancelled
        self.progress = {"done": 0, "total": 0}
        self.logs = collections.deque(maxlen=300)
        self.result = None
        self.error = None
        self.started = None
        self.finished = None
        self._cancel = threading.Event()
        self.thread = None

    # --- used by the task function ---------------------------------------------------------------

    def log(self, text):
        """Add a line to the job log."""
        self.logs.append(f"{time.strftime('%H:%M:%S')} {text}")

    def set_progress(self, done, total):
        """Record progress as done / total steps."""
        self.progress = {"done": int(done), "total": int(total)}

    def is_cancelled(self):
        """True once cancellation was requested."""
        return self._cancel.is_set()

    # --- used by the API -------------------------------------------------------------------------

    def cancel(self):
        """Ask the task to stop."""
        self._cancel.set()

    def summary(self, log_lines=20):
        """Status dictionary with the last `log_lines` log lines."""
        end = self.finished or time.time()
        return {
            "job_id": self.id, "kind": self.kind, "description": self.description, "state": self.state,
            "progress": self.progress, "elapsed_s": round(end - self.started, 1) if self.started else 0.0,
            "log": list(self.logs)[-log_lines:], "result": self.result, "error": self.error,
        }


class JobManager:
    """Starts jobs and keeps them for inspection."""

    def __init__(self):
        """Empty manager."""
        self.jobs = {}
        self.counter = 0
        self.lock = threading.Lock()

    def launch(self, kind, description, task):
        """Run `task(job)` in a thread and return the job; its return value becomes `job.result`."""
        with self.lock:
            running = [job for job in self.jobs.values() if job.state in ("queued", "running")]
            if running:
                raise RuntimeError(f"job {running[0].id} ({running[0].kind}) is still running: wait for it or cancel it")
            self.counter += 1
            job = Job(f"job{self.counter}", kind, description)
            self.jobs[job.id] = job

        def run():
            job.state, job.started = "running", time.time()
            try:
                job.result = task(job)
                job.state = "cancelled" if job.is_cancelled() else "done"
            except Cancelled:
                job.state = "cancelled"
            except Exception as error:  # reported to the caller, never raised in the thread
                job.state = "cancelled" if job.is_cancelled() else "failed"
                job.error = f"{type(error).__name__}: {error}"
                job.log(traceback.format_exc(limit=3).strip().splitlines()[-1])
            finally:
                job.finished = time.time()

        job.thread = threading.Thread(target=run, name=job.id, daemon=True)
        job.thread.start()
        return job

    def get(self, job_id):
        """The job named `job_id`."""
        if job_id not in self.jobs:
            raise KeyError(f"no job {job_id!r}; known jobs: {sorted(self.jobs)}")
        return self.jobs[job_id]
