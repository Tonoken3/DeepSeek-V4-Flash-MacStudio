"""MLX-backed Codex/OpenAI-compatible server for DeepSeek-V4-Flash-0731."""

import os
from pathlib import Path

from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler

from api_server import create_http_server
from encoding_dsv4 import encode_messages
from inference_queue import InferenceQueue
from model_utils import load_bundle
from process_lock import AlreadyRunningError, ProcessLock
from response_utils import resolve_max_tokens


HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "7777"))
MODEL_ID = os.environ.get("MODEL_ID", "deepseek-v4-flash-0731-mlx")
MAX_GENERATION_TOKENS = int(os.environ.get("MAX_TOKENS", "16384"))
MAX_PENDING_REQUESTS = int(os.environ.get("MAX_PENDING_REQUESTS", "2"))
QUEUE_WAIT_TIMEOUT = float(os.environ.get("QUEUE_WAIT_TIMEOUT", "300"))
MODEL_LOAD_TIMEOUT = float(os.environ.get("MODEL_LOAD_TIMEOUT", "600"))
MAX_REQUEST_BYTES = int(os.environ.get("MAX_REQUEST_BYTES", str(16 * 1024 * 1024)))
MODEL_LOCK_PATH = Path(
    os.environ.get(
        "MODEL_LOCK_PATH",
        str(
            Path.home()
            / "Library"
            / "Caches"
            / "deepseek-v4-flash-mlx"
            / "server.lock"
        ),
    )
)


def build_generator(model, tokenizer):
    def generate(messages, request):
        reasoning_effort = request.get("reasoning", {}).get("effort", "low")
        if reasoning_effort not in {"low", "high", "max"}:
            reasoning_effort = "low"
        prompt = encode_messages(
            messages,
            thinking_mode="thinking",
            reasoning_effort=reasoning_effort,
        )
        sampler = make_sampler(
            temp=float(request.get("temperature", 1.0)),
            top_p=float(request.get("top_p", 0.95)),
        )
        text = ""
        final_chunk = None
        for chunk in stream_generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=resolve_max_tokens(request, MAX_GENERATION_TOKENS),
            sampler=sampler,
        ):
            text += chunk.text or ""
            final_chunk = chunk
        if final_chunk is None:
            raise RuntimeError("generation returned no chunks")
        return {
            "text": text,
            "finish_reason": final_chunk.finish_reason,
            "prompt_tokens": final_chunk.prompt_tokens,
            "generation_tokens": final_chunk.generation_tokens,
            "prompt_tps": final_chunk.prompt_tps,
            "generation_tps": final_chunk.generation_tps,
            "peak_memory_gb": final_chunk.peak_memory,
        }

    return generate


def main():
    process_lock = ProcessLock(MODEL_LOCK_PATH)
    try:
        process_lock.acquire()
    except AlreadyRunningError as exc:
        print(f"server already running: {exc}")
        return

    inference_queue = InferenceQueue(
        max_pending=MAX_PENDING_REQUESTS,
        wait_timeout=QUEUE_WAIT_TIMEOUT,
    )
    server = None
    try:
        print("loading DeepSeek-V4-Flash-0731 on inference worker...")
        model, tokenizer = inference_queue.submit(
            load_bundle,
            timeout=MODEL_LOAD_TIMEOUT,
        )
        server = create_http_server(
            HOST,
            PORT,
            build_generator(model, tokenizer),
            model_id=MODEL_ID,
            max_pending=MAX_PENDING_REQUESTS,
            wait_timeout=QUEUE_WAIT_TIMEOUT,
            max_request_bytes=MAX_REQUEST_BYTES,
            inference_queue=inference_queue,
        )
        print(
            f"model loaded; API listening on http://{HOST}:{PORT}/v1 "
            f"queue_capacity={MAX_PENDING_REQUESTS}"
        )
        server.serve_forever()
    finally:
        inference_queue.shutdown()
        if server is not None:
            server.server_close()
        process_lock.release()


if __name__ == "__main__":
    main()
