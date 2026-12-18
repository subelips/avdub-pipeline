"""Utility helpers shared by all three phase kernels.

Contains: logging, generic retry, CUDA cache hygiene, and a spawn-based
multi-GPU fan-out helper.  The fan-out helper remaps each worker's visible GPU
to ``cuda:0`` via CUDA_VISIBLE_DEVICES, so worker functions should always use
``device="cuda:0"`` internally.
"""
from __future__ import annotations

import functools
import gc
import logging
import os
import time
import traceback
from multiprocessing.connection import wait
from typing import Any, Callable, Dict, Iterable, List, Sequence

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(name: str = "avdub", level: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, (level or os.environ.get("LOG_LEVEL", "INFO")).upper(), logging.INFO))
    logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


logger = setup_logging()


# --------------------------------------------------------------------------- #
# Retry
# --------------------------------------------------------------------------- #
def retry(
    attempts: int = 5,
    backoff: float = 1.0,
    max_backoff: float = 30.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
    on_retry: Callable[[BaseException, int], None] | None = None,
) -> Callable:
    """Decorator: exponential backoff with jitter-free capped delay."""

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            last: BaseException | None = None
            for attempt in range(1, attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions as exc:  # noqa: BLE001 - intentional catch-all
                    last = exc
                    if attempt == attempts:
                        break
                    delay = min(max_backoff, backoff * (2 ** (attempt - 1)))
                    if on_retry:
                        on_retry(exc, attempt)
                    else:
                        logger.warning(
                            "%s failed (attempt %d/%d): %s - retrying in %.1fs",
                            fn.__name__, attempt, attempts, exc, delay,
                        )
                    time.sleep(delay)
            assert last is not None
            raise last

        return wrapper

    return decorator


def utcnow_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


# --------------------------------------------------------------------------- #
# Audio resampling (scipy-optional)
# --------------------------------------------------------------------------- #
def resample_audio(audio, source_sr: int, target_sr: int = 16000):
    """Resample a waveform to ``target_sr`` along axis 0.

    Prefers ``scipy.signal.resample_poly`` (polyphase, high quality). Some Kaggle
    Python 3.13 images ship a scipy whose ``array_api_compat`` import dies on
    the numpy 1.26.4 that PaddleOCR pins (``No module named 'numpy.rec'``). To
    keep perception fail-open on that environment skew, fall back to numpy
    linear interpolation when scipy is unavailable - the downstream Fbank/CTC
    stages tolerate the interpolation and integrity gates still apply.
    """
    if int(source_sr) == int(target_sr):
        return audio
    try:
        from scipy.signal import resample_poly

        return resample_poly(audio, target_sr, source_sr)
    except (ImportError, ModuleNotFoundError):  # pragma: no cover - env-specific
        import numpy as np

        samples = np.asarray(audio, dtype=float)
        n_out = int(round(samples.shape[0] * float(target_sr) / float(source_sr)))
        if n_out < 1:
            raise ValueError("Resample produced an empty waveform")
        src_pos = np.linspace(0, samples.shape[0], n_out, endpoint=False)
        i0 = np.floor(src_pos).astype(int)
        i1 = np.minimum(i0 + 1, samples.shape[0] - 1)
        weight = (src_pos - i0).reshape((-1,) + (1,) * (samples.ndim - 1))
        return samples[i0] * (1.0 - weight) + samples[i1] * weight


# --------------------------------------------------------------------------- #
# VRAM hygiene
# --------------------------------------------------------------------------- #
def empty_cache() -> None:
    """Release cached GPU memory between sequential models on the same card."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


def assert_gpus(count: int) -> None:
    try:
        import torch

        available = torch.cuda.device_count()
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyTorch with CUDA support is required") from exc
    if available < count:
        raise RuntimeError(f"Expected at least {count} GPUs, found {available}")


def freeze_and_unload(*objects: Any) -> None:
    """Drop references to models before calling :func:`empty_cache`."""
    for obj in objects:
        del obj
    empty_cache()


# --------------------------------------------------------------------------- #
# Multi-GPU fan-out (spawn context - safe with CUDA)
# --------------------------------------------------------------------------- #
def _load_worker_module(module_name: str, module_path: str | None):
    """Import a worker module, preferring a file path (spawn-safe for scripts)."""
    import importlib
    import sys

    if module_path:
        import importlib.util

        spec = importlib.util.spec_from_file_location("avdub_worker_module", module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load worker module from {module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    return importlib.import_module(module_name)


def _gpu_worker(
    module_name: str,
    module_path: str | None,
    func_name: str,
    physical_gpu: int,
    chunk: List[Dict[str, Any]],
    kwargs: Dict[str, Any],
    conn,
) -> None:
    """Child-process entry point. Must stay at module level for ``spawn``."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)
    payload: Dict[str, Any] = {"gpu": physical_gpu, "ok": False, "data": None, "traceback": None}
    try:
        module = _load_worker_module(module_name, module_path)
        fn = getattr(module, func_name)
        # Every worker sees exactly one GPU, addressed as cuda:0.
        payload["data"] = fn(chunk, **kwargs)
        payload["ok"] = True
    except BaseException:  # noqa: BLE001 - serialize any failure to the parent
        payload["traceback"] = traceback.format_exc(limit=15)
    finally:
        empty_cache()
    try:
        conn.send(payload)
    finally:
        conn.close()


def run_on_gpus(
    module_name: str,
    func_name: str | Dict[int, str],
    tasks: Sequence[Dict[str, Any]],
    gpus: Sequence[int] = (0, 1),
    timeout: int = 7200,
    module_path: str | None = None,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Run one worker function per GPU concurrently.

    ``func_name`` may be a single name (all GPUs run the same worker) or a dict
    mapping physical GPU ids to different worker names, e.g.
    ``{0: "worker_audio", 1: "worker_visual"}`` - that is how Perception phase keeps the
    perception models on separate cards.

    ``tasks`` are distributed round-robin, so with two GPUs an even index lands
    on ``gpus[0]`` and an odd index on ``gpus[1]``. Each task MUST carry an
    ``index`` key; results are returned sorted by it.

    Workers see their assigned card remapped to ``cuda:0`` through
    CUDA_VISIBLE_DEVICES. Pass ``module_path=__file__`` when calling from a
    script so ``spawn`` can reload the module under a stable name.
    """
    import multiprocessing as mp

    gpus = list(gpus)
    if not gpus:
        raise ValueError("gpus must contain at least one device id")
    chunks: List[List[Dict[str, Any]]] = [[] for _ in gpus]
    for pos, task in enumerate(tasks):
        chunks[pos % len(gpus)].append(task)

    ctx = mp.get_context("spawn")
    jobs = []
    for gpu, chunk in zip(gpus, chunks):
        name = func_name.get(gpu) if isinstance(func_name, dict) else func_name
        if not chunk or not name:
            continue
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=_gpu_worker,
            args=(module_name, module_path, name, gpu, chunk, kwargs, child_conn),
            name=f"pipeline-gpu{gpu}",
            daemon=False,
        )
        proc.start()
        child_conn.close()  # only the child keeps the write end
        jobs.append({"gpu": gpu, "proc": proc, "conn": parent_conn})

    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    deadline = time.time() + timeout
    pending = list(jobs)

    while pending and time.time() < deadline:
        ready = wait([j["conn"] for j in pending], timeout=10)
        if not ready:
            if all(not j["proc"].is_alive() for j in pending):
                break  # all children exited without sending (crash before send)
            continue
        for conn in ready:
            job = next(j for j in pending if j["conn"] is conn)
            pending.remove(job)
            try:
                payload = conn.recv()
            except EOFError:
                errors.append(f"GPU {job['gpu']}: worker exited without a result")
                continue
            if payload["ok"]:
                logger.info("GPU %d returned %d result(s)", payload["gpu"], len(payload["data"] or []))
                results.extend(payload["data"] or [])
            else:
                errors.append(f"GPU {job['gpu']} failed:\n{payload['traceback']}")

    # Clean up any worker that overran the deadline.
    for job in pending:
        if job["proc"].is_alive():
            logger.error("Terminating timed-out worker on GPU %d", job["gpu"])
            job["proc"].terminate()
        errors.append(f"GPU {job['gpu']}: timeout after {timeout}s")
    for job in jobs:
        job["proc"].join(timeout=15)
        job["conn"].close()

    if errors:
        raise RuntimeError("Multi-GPU worker failure(s):\n" + "\n".join(errors))
    return sorted(results, key=lambda r: r["index"])
