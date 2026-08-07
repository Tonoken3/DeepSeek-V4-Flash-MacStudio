"""Concurrent HTTP frontend with serialized MLX inference."""

import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from inference_queue import InferenceQueue, QueueBusyError, QueueWaitTimeoutError
from response_utils import (
    build_models_payload,
    build_responses_output,
    build_responses_sse_events,
    CompletionParseError,
    normalize_request_path,
    parse_generated_completion,
)


DEFAULT_MAX_REQUEST_BYTES = 16 * 1024 * 1024


def messages_from_responses(request):
    messages = []
    instructions = request.get("instructions")
    if instructions:
        messages.append({"role": "system", "content": instructions})

    input_items = request.get("input", "")
    if isinstance(input_items, str):
        messages.append({"role": "user", "content": input_items})
    else:
        for item in input_items:
            item_type = item.get("type", "message")
            if item_type == "function_call":
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": item.get("call_id", ""),
                                "type": "function",
                                "function": {
                                    "name": item.get("name", ""),
                                    "arguments": item.get("arguments", "{}"),
                                },
                            }
                        ],
                    }
                )
                continue
            if item_type == "function_call_output":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": item.get("call_id", ""),
                        "content": item.get("output", ""),
                    }
                )
                continue
            if item_type != "message":
                continue
            role = item.get("role", "user")
            content = item.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    part.get("text", "")
                    for part in content
                    if part.get("type") in {"input_text", "text"}
                )
            if not content:
                continue
            messages.append({"role": role, "content": content})

    tools = request.get("tools")
    if tools:
        functions = []
        for tool in tools:
            if tool.get("type") != "function":
                continue
            functions.append(
                {
                    "name": tool.get("name", ""),
                    "description": tool.get("description", ""),
                    "parameters": tool.get(
                        "parameters", {"type": "object", "properties": {}}
                    ),
                }
            )
        if functions:
            encoded_tools = [
                {"type": "function", "function": function}
                for function in functions
            ]
            if messages and messages[0].get("role") == "system":
                messages[0]["tools"] = encoded_tools
            else:
                messages.insert(
                    0,
                    {"role": "system", "content": "", "tools": encoded_tools},
                )
    return messages


class CodexHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_http_server(
    host,
    port,
    generate,
    *,
    model_id="deepseek-v4-flash-0731-mlx",
    max_pending=2,
    wait_timeout=300,
    max_request_bytes=DEFAULT_MAX_REQUEST_BYTES,
    inference_queue=None,
):
    if inference_queue is None:
        inference_queue = InferenceQueue(
            max_pending=max_pending,
            wait_timeout=wait_timeout,
        )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[{time.strftime('%H:%M:%S')}] {fmt % args}")

        def respond(self, status, payload, *, headers=None):
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                print("client disconnected before JSON response completed")

        def respond_sse(self, events):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                for event in events:
                    body = json.dumps(event, ensure_ascii=False)
                    self.wfile.write(
                        f"event: {event['type']}\ndata: {body}\n\n".encode()
                    )
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                print("client disconnected before SSE response completed")

        def do_GET(self):
            request_path = normalize_request_path(self.path)
            if request_path == "/health":
                state = inference_queue.snapshot()
                self.respond(200, {"status": "ok", "model_loaded": True, **state})
            elif request_path == "/v1/models":
                self.respond(200, build_models_payload(model_id))
            else:
                self.respond(404, {"error": {"message": "not found"}})

        def do_POST(self):
            request_path = normalize_request_path(self.path)
            if request_path not in {"/v1/responses", "/v1/chat/completions"}:
                self.respond(404, {"error": {"message": "not found"}})
                return

            raw_length = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_length)
            except ValueError:
                self.respond(
                    400,
                    {"error": {"message": "invalid Content-Length", "type": "invalid_request_error"}},
                )
                return
            if length < 1:
                self.respond(
                    400,
                    {"error": {"message": "request body is required", "type": "invalid_request_error"}},
                )
                return
            if length > max_request_bytes:
                self.respond(
                    413,
                    {"error": {"message": "request body is too large", "type": "invalid_request_error"}},
                )
                return
            try:
                request = json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self.respond(
                    400,
                    {"error": {"message": "invalid JSON", "type": "invalid_request_error"}},
                )
                return
            if not isinstance(request, dict):
                self.respond(
                    400,
                    {"error": {"message": "JSON object required", "type": "invalid_request_error"}},
                )
                return

            if request_path == "/v1/chat/completions":
                messages = request.get("messages", [])
            else:
                messages = messages_from_responses(request)
            try:
                generation = inference_queue.submit(
                    lambda: generate(messages, request)
                )
            except QueueBusyError:
                self.respond(
                    429,
                    {"error": {"message": "inference queue is full", "type": "server_busy"}},
                    headers={"Retry-After": "1"},
                )
                return
            except QueueWaitTimeoutError:
                self.respond(
                    504,
                    {"error": {"message": "timed out waiting for inference", "type": "queue_timeout"}},
                )
                return
            except Exception as exc:
                print(f"generation failed: {type(exc).__name__}: {exc}")
                self.respond(
                    500,
                    {"error": {"message": "inference failed", "type": "server_error"}},
                )
                return

            print(
                "generation complete: "
                f"finish_reason={generation['finish_reason']} "
                f"prompt_tokens={generation['prompt_tokens']} "
                f"prompt_tps={generation['prompt_tps']:.2f} "
                f"tokens={generation['generation_tokens']} "
                f"generation_tps={generation['generation_tps']:.2f} "
                f"peak_memory_gb={generation['peak_memory_gb']:.2f}"
            )
            try:
                parsed = parse_generated_completion(
                    generation["text"],
                    thinking_mode="thinking",
                    finish_reason=generation["finish_reason"],
                )
            except CompletionParseError as exc:
                print(f"completion parse failed: {exc}")
                self.respond(
                    422,
                    {"error": {"message": "model returned malformed output", "type": "invalid_model_output"}},
                )
                return

            incomplete = parsed.pop("incomplete")
            response_id = f"resp_{uuid.uuid4().hex[:16]}"
            usage = {
                "input_tokens": generation["prompt_tokens"],
                "output_tokens": generation["generation_tokens"],
                "total_tokens": generation["prompt_tokens"]
                + generation["generation_tokens"],
            }
            if request_path == "/v1/chat/completions":
                message = {"role": "assistant", "content": parsed.get("content", "")}
                if parsed.get("reasoning_content"):
                    message["reasoning_content"] = parsed["reasoning_content"]
                if parsed.get("tool_calls"):
                    message["tool_calls"] = parsed["tool_calls"]
                finish_reason = (
                    "tool_calls"
                    if parsed.get("tool_calls")
                    else "length"
                    if incomplete
                    else "stop"
                )
                self.respond(
                    200,
                    {
                        "id": response_id,
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": message,
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": usage,
                    },
                )
                return

            output = build_responses_output(parsed)
            payload = {
                "id": response_id,
                "object": "response",
                "created_at": int(time.time()),
                "model": model_id,
                "output": output,
                "status": "incomplete" if incomplete else "completed",
                "output_text": parsed.get("content", ""),
                "usage": usage,
            }
            if incomplete:
                payload["incomplete_details"] = {"reason": "max_output_tokens"}
            if request.get("stream"):
                self.respond_sse(build_responses_sse_events(payload))
            else:
                self.respond(200, payload)

    server = CodexHTTPServer((host, port), Handler)
    server.inference_queue = inference_queue
    return server
