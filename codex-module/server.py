"""Single-threaded OpenAI-compatible server for DeepSeek-V4-Flash-0731."""

import json
import os
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler

from encoding_dsv4 import encode_messages
from model_utils import load_bundle
from response_utils import (
    build_models_payload,
    build_responses_sse_events,
    CompletionParseError,
    normalize_request_path,
    parse_generated_completion,
)


HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "7777"))
MODEL_ID = os.environ.get("MODEL_ID", "deepseek-v4-flash-0731-mlx")
DEFAULT_MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "4096"))

print("loading DeepSeek-V4-Flash-0731...")
model, tokenizer = load_bundle()
print(f"model loaded; API listening on http://{HOST}:{PORT}/v1")


def messages_from_responses(req):
    messages = []
    instructions = req.get("instructions")
    if instructions:
        messages.append({"role": "system", "content": instructions})

    input_items = req.get("input", "")
    if isinstance(input_items, str):
        messages.append({"role": "user", "content": input_items})
    else:
        for item in input_items:
            role = item.get("role", "user")
            content = item.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    part.get("text", "") for part in content if part.get("type") in {"input_text", "text"}
                )
            messages.append({"role": role, "content": content})

    tools = req.get("tools")
    if tools:
        functions = []
        for tool in tools:
            if tool.get("type") != "function":
                continue
            functions.append({
                "name": tool.get("name", ""),
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
            })
        if functions:
            if messages and messages[0].get("role") == "system":
                messages[0]["tools"] = [{"type": "function", "function": fn} for fn in functions]
            else:
                messages.insert(0, {"role": "system", "content": "", "tools": [{"type": "function", "function": fn} for fn in functions]})
    return messages


def generate_text(messages, req):
    reasoning_effort = req.get("reasoning", {}).get("effort", "low")
    if reasoning_effort not in {"low", "high", "max"}:
        reasoning_effort = "low"
    prompt = encode_messages(messages, thinking_mode="thinking", reasoning_effort=reasoning_effort)
    sampler = make_sampler(temp=float(req.get("temperature", 1.0)), top_p=float(req.get("top_p", 0.95)))
    text = ""
    final_chunk = None
    for chunk in stream_generate(model, tokenizer, prompt=prompt, max_tokens=int(req.get("max_tokens", DEFAULT_MAX_TOKENS)), sampler=sampler):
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


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[{time.strftime('%H:%M:%S')}] {fmt % args}")

    def respond(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def respond_sse(self, events):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for event in events:
            body = json.dumps(event, ensure_ascii=False)
            self.wfile.write(f"event: {event['type']}\ndata: {body}\n\n".encode())
        self.wfile.flush()

    def do_GET(self):
        request_path = normalize_request_path(self.path)
        if request_path == "/health":
            self.respond(200, {"status": "ok"})
        elif request_path == "/v1/models":
            self.respond(200, build_models_payload(MODEL_ID))
        else:
            self.respond(404, {"error": {"message": "not found"}})

    def do_POST(self):
        request_path = normalize_request_path(self.path)
        if request_path not in {"/v1/responses", "/v1/chat/completions"}:
            self.respond(404, {"error": {"message": "not found"}})
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            req = json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            self.respond(400, {"error": {"message": "invalid JSON", "type": "invalid_request_error"}})
            return
        if request_path == "/v1/chat/completions":
            messages = req.get("messages", [])
        else:
            messages = messages_from_responses(req)
        generation = generate_text(messages, req)
        print(
            "generation complete: "
            f"finish_reason={generation['finish_reason']} "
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
            self.respond(422, {"error": {"message": "model returned malformed output", "type": "invalid_model_output"}})
            return
        incomplete = parsed.pop("incomplete")
        response_id = f"resp_{uuid.uuid4().hex[:16]}"
        usage = {
            "input_tokens": generation["prompt_tokens"],
            "output_tokens": generation["generation_tokens"],
            "total_tokens": generation["prompt_tokens"] + generation["generation_tokens"],
        }
        if request_path == "/v1/chat/completions":
            message = {"role": "assistant", "content": parsed.get("content", "")}
            if parsed.get("reasoning_content"):
                message["reasoning_content"] = parsed["reasoning_content"]
            if parsed.get("tool_calls"):
                message["tool_calls"] = parsed["tool_calls"]
            finish_reason = "tool_calls" if parsed.get("tool_calls") else "length" if incomplete else "stop"
            self.respond(200, {"id": response_id, "object": "chat.completion", "created": int(time.time()), "model": MODEL_ID, "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}], "usage": usage})
            return

        output = [{"type": "message", "id": f"msg_{uuid.uuid4().hex[:16]}", "role": "assistant", "content": [{"type": "output_text", "text": parsed.get("content", ""), "annotations": []}]}]
        payload = {"id": response_id, "object": "response", "created_at": int(time.time()), "model": MODEL_ID, "output": output, "status": "incomplete" if incomplete else "completed", "output_text": parsed.get("content", ""), "usage": usage}
        if incomplete:
            payload["incomplete_details"] = {"reason": "max_output_tokens"}
        if req.get("stream"):
            self.respond_sse(build_responses_sse_events(payload))
        else:
            self.respond(200, payload)


HTTPServer((HOST, PORT), Handler).serve_forever()
