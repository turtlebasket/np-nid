"""Run nucleus detection + identification in a child process so it can be cancelled.

The heavy steps (SciPy filtering in ``scan_from_stack`` and the ID solvers) are
long C calls that a thread cannot interrupt, so the plugin runs them in a
``spawn``-ed process and terminates it when the person cancels the task.  The
image travels through shared memory; only the small ``ScanResult`` (nuclei
positions, colours and IDs, with the image stripped) is sent back.

This module must not import the Vizi SDK: it is what the child process runs.
"""

from __future__ import annotations

import dataclasses
import multiprocessing as mp
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import shared_memory
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

import numpy as np

from neuron_id.orientation import NoseDirection, VncOrientation

POLL_S = 0.2
TERMINATE_GRACE_S = 2.0


class ComputeCancelled(Exception):
    """The person cancelled the run; the child process was terminated."""


class ComputeFailed(RuntimeError):
    """The child process raised, or died without a result."""


@dataclass(frozen=True)
class ComputeJob:
    shm_name: str
    shape_zcyx: tuple[int, int, int, int]
    voxel_size_um: tuple[float, float, float]
    channel_labels: tuple[str, ...]
    atlas_path: str
    source: str
    nose: NoseDirection | None
    vnc: VncOrientation | None
    method: str


class SharedStack:
    """A float32 ``(Z, C, Y, X)`` array in shared memory, owned by the parent."""

    def __init__(self, shape_zcyx: tuple[int, int, int, int]) -> None:
        self.shape = tuple(int(s) for s in shape_zcyx)
        nbytes = int(np.prod(self.shape)) * np.dtype(np.float32).itemsize
        self._shm = shared_memory.SharedMemory(create=True, size=max(1, nbytes))
        self.array = np.ndarray(self.shape, dtype=np.float32, buffer=self._shm.buf)

    @property
    def name(self) -> str:
        return self._shm.name

    def close(self) -> None:
        del self.array
        self._shm.close()
        try:
            self._shm.unlink()
        except FileNotFoundError:
            pass

    def __enter__(self) -> SharedStack:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def compute_in_process(
    job: ComputeJob,
    *,
    on_stage: Callable[[str, Any], None] | None = None,
    on_warn: Callable[[str], None] | None = None,
) -> Any:
    """Detect and identify nuclei for ``job`` in this process; return a light ``ScanResult``.

    The returned result's ``scan.stack.data`` is empty: the image stays in shared memory.
    """
    import neuron_id as nid
    from neuron_id.composite_tiff import ZStack
    from neuron_id.orientation import WormOrientation

    # Attach without registering with this process's resource tracker:
    # the parent owns (and unlinks) the segment.
    shm = shared_memory.SharedMemory(name=job.shm_name, track=False)
    try:
        data = np.ndarray(job.shape_zcyx, dtype=np.float32, buffer=shm.buf)
        if on_stage is not None:
            on_stage("detect", None)
        loaded_atlas = nid.load_any_atlas(Path(job.atlas_path))
        stack = ZStack(data=data, voxel_size_um=job.voxel_size_um, channels=job.channel_labels)
        scan = nid.scan_from_stack(
            stack,
            atlas=loaded_atlas,
            source=job.source,
            kind="in_memory",
            nose=job.nose,
            vnc=job.vnc,
            warn=on_warn,
        )

        if on_stage is not None:
            on_stage("identify", len(scan.zyx))
        orientation = (
            WormOrientation(nose=job.nose, vnc=job.vnc)
            if (job.nose is not None or job.vnc is not None)
            else None
        )
        result = nid.identify_scan(
            scan, method=job.method, atlas=loaded_atlas, orientation=orientation
        )
        result.atlas = Path(job.atlas_path).name

        # Drop the image (it lives in shared memory) so the result is small and
        # holds no view into the segment.
        empty = np.zeros((0, job.shape_zcyx[1], 0, 0), dtype=np.float32)
        result.scan = dataclasses.replace(scan, stack=dataclasses.replace(stack, data=empty))
        del data, stack, scan
        return result
    finally:
        try:
            shm.close()
        except BufferError:
            pass


def _exit_if_orphaned(parent_pid: int) -> None:
    """Exit this child as soon as the plugin process that started it is gone.

    If Vizi stops the plugin mid-run, nothing else would ever stop a child
    stuck in a long SciPy call, and it would keep a CPU core busy indefinitely.
    """
    import os
    import threading

    def _watch() -> None:
        while True:
            if os.getppid() != parent_pid:
                os._exit(1)
            time.sleep(1.0)

    threading.Thread(target=_watch, name="np-nid-orphan-watch", daemon=True).start()


def _child_main(job: ComputeJob, conn: Connection, parent_pid: int | None = None) -> None:
    """Entry point of the child process: run the job, send the result or error."""
    if parent_pid is not None:
        _exit_if_orphaned(parent_pid)
    try:
        result = compute_in_process(
            job,
            on_stage=lambda stage, extra: conn.send(("stage", stage, extra)),
            on_warn=lambda msg: conn.send(("warn", msg, None)),
        )
        conn.send(("ok", result, None))
    except BaseException as exc:  # noqa: BLE001 — report everything to the parent
        try:
            conn.send(("error", f"{type(exc).__name__}: {exc}", None))
        except Exception:  # noqa: BLE001
            pass
    finally:
        conn.close()


def _stop(proc: BaseProcess) -> None:
    if not proc.is_alive():
        proc.join(0)
        return
    proc.terminate()
    proc.join(TERMINATE_GRACE_S)
    if proc.is_alive():
        proc.kill()
        proc.join(TERMINATE_GRACE_S)


def run_compute(
    job: ComputeJob,
    *,
    cancelled: Callable[[], bool],
    on_stage: Callable[[str, Any], None] | None = None,
    on_warn: Callable[[str], None] | None = None,
) -> Any:
    """Run ``job`` in a child process and return its ``ScanResult``.

    Polls ``cancelled`` every :data:`POLL_S` seconds; when it turns true the
    child is terminated and :class:`ComputeCancelled` is raised.
    """
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_child_main,
        args=(job, child_conn, os.getpid()),
        name="np-nid-compute",
        daemon=True,
    )
    proc.start()
    child_conn.close()
    try:
        while True:
            if cancelled():
                raise ComputeCancelled()
            try:
                ready = parent_conn.poll(POLL_S)
            except (EOFError, OSError):
                ready = False
            if ready:
                try:
                    kind, payload, extra = parent_conn.recv()
                except (EOFError, OSError):
                    proc.join(TERMINATE_GRACE_S)
                    raise ComputeFailed(
                        f"identification process exited unexpectedly (code {proc.exitcode})"
                    ) from None
                if kind == "ok":
                    return payload
                if kind == "error":
                    raise ComputeFailed(str(payload))
                if kind == "stage" and on_stage is not None:
                    on_stage(str(payload), extra)
                elif kind == "warn" and on_warn is not None:
                    on_warn(str(payload))
            elif not proc.is_alive():
                # Drain anything sent just before exit.
                if parent_conn.poll(0):
                    continue
                raise ComputeFailed(
                    f"identification process exited unexpectedly (code {proc.exitcode})"
                )
    finally:
        _stop(proc)
        parent_conn.close()


__all__ = [
    "ComputeCancelled",
    "ComputeFailed",
    "ComputeJob",
    "SharedStack",
    "compute_in_process",
    "run_compute",
]
