"""FastAPI service exposing Qwen2.5-Math-PRM scoring."""

# uvicorn api:app
# uvicorn api:app --host 127.0.0.2 --port 8025
from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import threading
import time
from statistics import geometric_mean
from argparse import Namespace
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

try:
    from transformers import __version__ as transformers_version
except ImportError:  # pragma: no cover - runtime dependency
    transformers_version = "unknown"

try:
    # type: ignore[import]
    # pragma: no cover - optional dependency
    import psutil
except Exception:  # pragma: no cover - integrity safeguard
    psutil = None  # type: ignore[assignment]

try:
    from fastapi import __version__ as fastapi_version
except ImportError:  # pragma: no cover
    fastapi_version = "unknown"

from src.prm_cli import (  # type: ignore[import-not-found]
    DEFAULT_SYSTEM_PROMPT,
    bootstrap_hf_environment,
    load_prm_model,
    render_chat_template,
    score_steps,
)

APP_START_TIME = time.time()
DEFAULT_MODEL_PATH = os.environ.get(
    "PRM_MODEL_PATH",
    "/root/autodl-tmp/.autodl/deployQwenMathPRM/model",
)
DEFAULT_DTYPE = os.environ.get("PRM_DTYPE", "bfloat16")
DEFAULT_DEVICE_MAP = os.environ.get("PRM_DEVICE_MAP", "auto")
DEFAULT_LOAD_IN_4BIT = os.environ.get("PRM_LOAD_IN_4BIT", "true").lower() == "true"
DEFAULT_MAX_SEQ_LENGTH = int(os.environ.get("PRM_MAX_SEQ_LENGTH", "4096"))
DEFAULT_MAX_INPUT_TOKENS = int(os.environ.get("PRM_MAX_INPUT_TOKENS", "4096"))
DEFAULT_LOAD_IN_8BIT = os.environ.get("PRM_LOAD_IN_8BIT", "false").lower() == "true"
DEFAULT_OFFLOAD_FOLDER = os.environ.get(
    "PRM_OFFLOAD_FOLDER",
    "/root/autodl-tmp/.cache/prm-offload",
)
DEFAULT_MAX_GPU_MEM = os.environ.get("PRM_MAX_GPU_MEM")  # e.g. "8GiB"

app = FastAPI(title="Qwen2.5-Math-PRM API", version="1.0.0")

# Configure logging to output to file only
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Create file handler
log_file_path = "/root/autodl-tmp/.autodl/deployPRM/PRMapi.log"
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel(logging.INFO)

# Create formatter
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
file_handler.setFormatter(formatter)

# Add handler to logger
logger.addHandler(file_handler)

_MODEL_LOCK = threading.Lock()
_MODEL = None
_TOKENIZER = None
_MODEL_INFO: Dict[str, Any] = {}

# Concurrency & rate limiting controls
MAX_CONCURRENCY = int(os.environ.get("PRM_MAX_CONCURRENCY", "2"))
QUEUE_TIMEOUT_SECONDS = float(os.environ.get("PRM_QUEUE_TIMEOUT", "30"))
RATE_LIMIT_PER_MINUTE = float(os.environ.get("PRM_RATE_LIMIT_PER_MINUTE", "120"))
RATE_LIMIT_BURST = float(os.environ.get("PRM_RATE_LIMIT_BURST", "60"))

_CONCURRENCY_SEM = threading.Semaphore(MAX_CONCURRENCY if MAX_CONCURRENCY > 0 else 1)
_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: Dict[str, Dict[str, float]] = {}

# Global variables for request statistics
recent_latencies = []
MAX_RECENT = 10
total_requests = 0
request_timestamps = []


class ScoreRequest(BaseModel):
    question: str = Field(
        ..., description="Problem statement provided to the student model."
    )
    steps: List[str] = Field(..., description="Ordered reasoning steps to score.")
    system_prompt: Optional[str] = Field(
        None,
        description=(
            "Optional override of the system prompt used in the conversation "
            "template."
        ),
    )
    extra_token: str = Field(
        "<extra_0>",
        description="Separator token inserted between reasoning steps.",
        min_length=1,
    )


class ScoreResponse(BaseModel):
    scores: List[float]
    average: float
    geometric_mean: float
    minimum: float
    maximum: float
    last: float
    latency_seconds: float
    model: Dict[str, Any]


class BatchItemResult(BaseModel):
    index: int
    ok: bool
    latency_seconds: float
    response: Optional["ScoreResponse"] = None
    error: Optional[str] = None


class BatchScoreRequest(BaseModel):
    items: List[ScoreRequest] = Field(..., description="List of scoring requests")
    parallelism: Optional[int] = Field(
        None,
        description=(
            "Max in-flight items for this batch; " "defaults to PRM_MAX_CONCURRENCY"
        ),
    )
    per_item_queue_timeout: Optional[float] = Field(
        None,
        description=(
            "Optional override for queue timeout per item (seconds). "
            "Defaults to PRM_QUEUE_TIMEOUT."
        ),
        ge=0.0,
    )


class BatchStats(BaseModel):
    count: int
    success: int
    failure: int
    duration_seconds: float
    throughput_rps: float
    mean_latency: float
    p50_latency: float
    p95_latency: float
    p99_latency: float
    min_latency: float
    max_latency: float


class BatchScoreResponse(BaseModel):
    results: List[BatchItemResult]
    stats: BatchStats
    model: Dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    uptime_seconds: float
    hardware: Dict[str, Any]
    software: Dict[str, str]
    model: Dict[str, Any]


def _ensure_model_loaded() -> None:
    global _MODEL, _TOKENIZER

    if _MODEL is not None and _TOKENIZER is not None:
        return

    with _MODEL_LOCK:
        if _MODEL is not None and _TOKENIZER is not None:
            return

        bootstrap_hf_environment()
        args = Namespace(
            dtype=DEFAULT_DTYPE,
            model_name=DEFAULT_MODEL_PATH,
            device_map=DEFAULT_DEVICE_MAP,
            load_in_4bit=DEFAULT_LOAD_IN_4BIT,
            max_seq_length=DEFAULT_MAX_SEQ_LENGTH,
            load_in_8bit=DEFAULT_LOAD_IN_8BIT,
            max_input_tokens=DEFAULT_MAX_INPUT_TOKENS,
            offload_folder=DEFAULT_OFFLOAD_FOLDER,
            max_gpu_mem=DEFAULT_MAX_GPU_MEM,
        )
        model, tokenizer = load_prm_model(args)

        _MODEL = model
        _TOKENIZER = tokenizer
        _MODEL_INFO.update(
            {
                "model_name": DEFAULT_MODEL_PATH,
                "dtype": DEFAULT_DTYPE,
                "device_map": DEFAULT_DEVICE_MAP,
                "load_in_4bit": DEFAULT_LOAD_IN_4BIT,
                "load_in_8bit": DEFAULT_LOAD_IN_8BIT,
                "max_seq_length": DEFAULT_MAX_SEQ_LENGTH,
                "max_input_tokens": DEFAULT_MAX_INPUT_TOKENS,
                "offload_folder": DEFAULT_OFFLOAD_FOLDER,
                "max_gpu_mem": DEFAULT_MAX_GPU_MEM,
                "backend": type(model).__name__,
            }
        )


def _collect_hardware_info() -> Dict[str, Any]:
    hardware: Dict[str, Any] = {
        "cpu_count": os.cpu_count(),
    }

    if hasattr(os, "getloadavg"):
        try:
            load1, load5, load15 = os.getloadavg()
            hardware["load_average"] = {
                "1m": round(load1, 2),
                "5m": round(load5, 2),
                "15m": round(load15, 2),
            }
        except OSError:  # pragma: no cover - platform dependent
            pass

    if psutil is not None:
        try:
            mem = psutil.virtual_memory()
            hardware["memory"] = {
                "total_gb": round(mem.total / (1024**3), 2),
                "available_gb": round(mem.available / (1024**3), 2),
                "percent_used": mem.percent,
            }
            hardware["cpu_percent"] = psutil.cpu_percent(interval=None)
        except Exception:  # pragma: no cover - psutil runtime guard
            pass

    try:
        disk = shutil.disk_usage("/")
        hardware["disk"] = {
            "total_gb": round(disk.total / (1024**3), 2),
            "used_gb": round(disk.used / (1024**3), 2),
            "free_gb": round(disk.free / (1024**3), 2),
        }
    except FileNotFoundError:  # pragma: no cover
        pass

    if torch.cuda.is_available():
        gpus: List[Dict[str, Any]] = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            gpus.append(
                {
                    "index": idx,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / (1024**3), 2),
                    "multi_processor_count": props.multi_processor_count,
                }
            )
        hardware["gpus"] = gpus
    else:
        hardware["gpus"] = []

    return hardware


def _collect_software_info() -> Dict[str, str]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers_version,
        "fastapi": fastapi_version,
    }


def _client_ip(req: Request) -> str:
    # Prefer X-Forwarded-For if behind a proxy, take the first hop
    xff = req.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    # Fallback to connection peer
    if req.client and req.client.host:
        return req.client.host
    return "unknown"


def _rate_limit_allow(ip: str) -> bool:
    # Simple token-bucket per IP
    now = time.time()
    with _RATE_LOCK:
        bucket = _RATE_BUCKETS.get(ip)
        if bucket is None:
            bucket = {"tokens": RATE_LIMIT_BURST, "last": now}
            _RATE_BUCKETS[ip] = bucket
        # Refill
        elapsed = max(0.0, now - bucket["last"])
        rate_per_sec = RATE_LIMIT_PER_MINUTE / 60.0
        bucket["tokens"] = min(
            RATE_LIMIT_BURST, bucket["tokens"] + elapsed * rate_per_sec
        )
        bucket["last"] = now
        if bucket["tokens"] >= 1.0:
            bucket["tokens"] -= 1.0
            return True
        return False


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1)))))
    return s[k]


def print_request_stats(response: ScoreResponse):
    print(f"Current time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    geo_mean = response.geometric_mean
    latency = response.latency_seconds
    print(f"Geometric Mean: {geo_mean:.4f}, Latency: {latency:.4f}s")
    if recent_latencies:
        p50 = _percentile(recent_latencies, 50)
        p90 = _percentile(recent_latencies, 90)
        p99 = _percentile(recent_latencies, 99)
        print(
            f"Recent stats (last {len(recent_latencies)}): p50: {p50:.4f}s, p90: {p90:.4f}s, p99: {p99:.4f}s, Total requests: {total_requests}"
        )
        now = time.time()
        recent_minute_count = sum(1 for ts in request_timestamps if now - ts <= 60)
        print(f"Requests in last minute: {recent_minute_count}")


def _score_core(request: ScoreRequest) -> ScoreResponse:
    start_time = time.perf_counter()
    _ensure_model_loaded()
    assert _MODEL is not None and _TOKENIZER is not None  # for type checkers

    cleaned_steps = [step.strip() for step in request.steps]
    if not cleaned_steps:
        raise HTTPException(status_code=400, detail="Steps array must not be empty.")
    if any(not step for step in cleaned_steps):
        raise HTTPException(
            status_code=400, detail="All steps must be non-empty strings."
        )

    conversation = render_chat_template(
        tokenizer=_TOKENIZER,
        system_prompt=request.system_prompt or DEFAULT_SYSTEM_PROMPT,
        question=request.question,
        steps=cleaned_steps,
        extra_token=request.extra_token,
    )

    try:
        scores = score_steps(
            _MODEL,
            _TOKENIZER,
            conversation,
            request.extra_token,
            DEFAULT_MAX_INPUT_TOKENS,
        )
    except Exception as exc:  # pragma: no cover - runtime safeguard
        raise HTTPException(status_code=500, detail=f"Scoring failed: {exc}") from exc

    elapsed = time.perf_counter() - start_time
    average = sum(scores) / len(scores) if scores else 0.0
    geo = geometric_mean(scores) if scores else 0.0
    minimum = min(scores) if scores else 0.0
    maximum = max(scores) if scores else 0.0
    last = scores[-1] if scores else 0.0

    response = ScoreResponse(
        scores=scores,
        average=average,
        geometric_mean=geo,
        minimum=minimum,
        maximum=maximum,
        last=last,
        latency_seconds=elapsed,
        model={**_MODEL_INFO, "loaded": True},
    )
    return response


@app.on_event("startup")
def _startup_event() -> None:
    _ensure_model_loaded()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        uptime_seconds=time.time() - APP_START_TIME,
        hardware=_collect_hardware_info(),
        software=_collect_software_info(),
        model={
            **_MODEL_INFO,
            "loaded": _MODEL is not None,
        },
    )


@app.post("/score", response_model=ScoreResponse)
def score(payload: ScoreRequest, request: Request) -> ScoreResponse:
    # Rate limit check
    ip = _client_ip(request)
    if not _rate_limit_allow(ip):
        raise HTTPException(status_code=429, detail="Too Many Requests")

    # Concurrency control with bounded wait
    acquired = _CONCURRENCY_SEM.acquire(timeout=QUEUE_TIMEOUT_SECONDS)
    if not acquired:
        raise HTTPException(status_code=503, detail="Server busy, please retry later")
    try:
        response = _score_core(payload)
        global total_requests
        total_requests += 1
        recent_latencies.append(response.latency_seconds)
        if len(recent_latencies) > MAX_RECENT:
            recent_latencies.pop(0)
        request_timestamps.append(time.time())
        print_request_stats(response)
        return response
    finally:
        _CONCURRENCY_SEM.release()


@app.post("/score_batch", response_model=BatchScoreResponse)
def score_batch(batch: BatchScoreRequest, request: Request) -> BatchScoreResponse:
    # Rate limit per batch request
    ip = _client_ip(request)
    if not _rate_limit_allow(ip):
        raise HTTPException(status_code=429, detail="Too Many Requests")

    items = batch.items
    if not items:
        raise HTTPException(status_code=400, detail="Batch 'items' must be non-empty")

    start = time.perf_counter()
    latencies: List[float] = []
    results: List[BatchItemResult] = [
        BatchItemResult(index=i, ok=False, latency_seconds=0.0, error="pending")
        for i in range(len(items))
    ]

    max_workers = max(1, min(batch.parallelism or MAX_CONCURRENCY, len(items)))
    per_item_timeout = batch.per_item_queue_timeout or QUEUE_TIMEOUT_SECONDS

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def worker(i: int, item: ScoreRequest) -> BatchItemResult:
        t0 = time.perf_counter()
        acquired = _CONCURRENCY_SEM.acquire(timeout=per_item_timeout)
        if not acquired:
            return BatchItemResult(
                index=i,
                ok=False,
                latency_seconds=time.perf_counter() - t0,
                error="Server busy (queue timeout)",
            )
        try:
            resp = _score_core(item)
            dt = time.perf_counter() - t0
            return BatchItemResult(index=i, ok=True, latency_seconds=dt, response=resp)
        except HTTPException as he:
            dt = time.perf_counter() - t0
            return BatchItemResult(
                index=i, ok=False, latency_seconds=dt, error=str(he.detail)
            )
        except Exception as exc:  # pragma: no cover
            dt = time.perf_counter() - t0
            return BatchItemResult(
                index=i,
                ok=False,
                latency_seconds=dt,
                error=f"Scoring failed: {exc}",
            )
        finally:
            _CONCURRENCY_SEM.release()

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(worker, i, item): i for i, item in enumerate(items)}
        for fut in as_completed(futs):
            res = fut.result()
            results[res.index] = res
            latencies.append(res.latency_seconds)

    duration = time.perf_counter() - start
    success = sum(1 for r in results if r.ok)
    failure = len(results) - success
    mean_latency = sum(latencies) / len(latencies) if latencies else 0.0
    stats = BatchStats(
        count=len(results),
        success=success,
        failure=failure,
        duration_seconds=duration,
        throughput_rps=(len(results) / duration) if duration > 0 else 0.0,
        mean_latency=mean_latency,
        p50_latency=_percentile(latencies, 50),
        p95_latency=_percentile(latencies, 95),
        p99_latency=_percentile(latencies, 99),
        min_latency=min(latencies) if latencies else 0.0,
        max_latency=max(latencies) if latencies else 0.0,
    )

    resp = BatchScoreResponse(
        results=results,
        stats=stats,
        model={**_MODEL_INFO, "loaded": _MODEL is not None},
    )
    logging.info(json.dumps(resp.dict()))
    return resp


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(
        "api:app",
        host=os.environ.get("PRM_API_HOST", "127.0.0.2"),
        port=int(os.environ.get("PRM_API_PORT", "8025")),
        reload=os.environ.get("PRM_API_RELOAD", "false").lower() == "true",
    )
