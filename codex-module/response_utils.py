"""Normalize and parse MLX generation results for API responses."""

from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit
import uuid

from encoding_dsv4 import (
    eos_token,
    parse_message_from_completion_text,
    thinking_end_token,
)


class CompletionParseError(ValueError):
    """Raised when a completed model response violates the output contract."""


def resolve_max_tokens(request: Dict[str, Any], configured_limit: int) -> int:
    """Resolve Chat/Responses token fields without exceeding the server limit."""
    requested = request.get("max_tokens", request.get("max_output_tokens"))
    if requested is None:
        return configured_limit
    try:
        requested = int(requested)
    except (TypeError, ValueError):
        return configured_limit
    return max(1, min(requested, configured_limit))


def normalize_request_path(raw_path: str) -> str:
    """Return the API path without client query parameters."""
    return urlsplit(raw_path).path


def build_models_payload(model_id: str) -> Dict[str, Any]:
    """Build a model list understood by both Codex and OpenAI-style clients."""
    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "owned_by": "local",
            }
        ],
        "models": [
            {
                "base_instructions": "",
                "context_window": 1_048_576,
                "default_verbosity": "low",
                "display_name": "DeepSeek V4 Flash 0731 MLX",
                "experimental_supported_tools": [],
                "input_modalities": ["text"],
                "priority": 0,
                "shell_type": "default",
                "slug": model_id,
                "support_verbosity": True,
                "supported_in_api": True,
                "supported_reasoning_levels": [],
                "supports_parallel_tool_calls": False,
                "supports_reasoning_summaries": False,
                "truncation_policy": {"limit": 10_000, "mode": "bytes"},
                "visibility": "list",
            }
        ],
    }


def build_responses_output(parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
    output = []
    content = parsed.get("content", "")
    tool_calls = parsed.get("tool_calls", [])

    if content or not tool_calls:
        output.append(
            {
                "type": "message",
                "id": f"msg_{uuid.uuid4().hex[:16]}",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": content, "annotations": []}
                ],
            }
        )

    for tool_call in tool_calls:
        function = tool_call.get("function", {})
        output.append(
            {
                "type": "function_call",
                "id": f"fc_{uuid.uuid4().hex[:16]}",
                "call_id": tool_call.get("id") or f"call_{uuid.uuid4().hex[:16]}",
                "name": function.get("name", ""),
                "arguments": function.get("arguments", "{}"),
                "status": "completed",
            }
        )
    return output


def build_responses_sse_events(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build a buffered Responses API event stream for Codex clients."""
    created_response = dict(payload)
    created_response["status"] = "in_progress"
    created_response["output"] = []
    created_response["output_text"] = ""

    events = [{"type": "response.created", "response": created_response}]
    for output_index, item in enumerate(payload["output"]):
        events.append(
            {
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": item,
            }
        )
        if item["type"] == "message":
            part = item["content"][0]
            text = part.get("text", "")
            events.extend(
                [
                    {
                        "type": "response.content_part.added",
                        "item_id": item["id"],
                        "output_index": output_index,
                        "content_index": 0,
                        "part": part,
                    },
                    {
                        "type": "response.output_text.delta",
                        "item_id": item["id"],
                        "output_index": output_index,
                        "content_index": 0,
                        "delta": text,
                        "logprobs": [],
                    },
                    {
                        "type": "response.output_text.done",
                        "item_id": item["id"],
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                        "logprobs": [],
                    },
                    {
                        "type": "response.content_part.done",
                        "item_id": item["id"],
                        "output_index": output_index,
                        "content_index": 0,
                        "part": part,
                    },
                ]
            )
        elif item["type"] == "function_call":
            events.extend(
                [
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": item["id"],
                        "output_index": output_index,
                        "delta": item["arguments"],
                    },
                    {
                        "type": "response.function_call_arguments.done",
                        "item_id": item["id"],
                        "output_index": output_index,
                        "arguments": item["arguments"],
                    },
                ]
            )
        events.append(
            {
                "type": "response.output_item.done",
                "output_index": output_index,
                "item": item,
            }
        )
    events.append({"type": "response.completed", "response": payload})
    for sequence_number, event in enumerate(events):
        event["sequence_number"] = sequence_number
    return events


def parse_generated_completion(
    text: str,
    *,
    thinking_mode: str,
    finish_reason: Optional[str],
) -> Dict[str, Any]:
    """Parse MLX output while preserving stop-vs-length semantics.

    ``mlx_lm.stream_generate`` consumes the EOS token and reports it through
    ``finish_reason="stop"`` instead of including it in ``text``. A length
    stop may also end in the middle of the thinking block, which is valid
    partial output rather than malformed completed output.
    """
    if finish_reason not in {"stop", "length"}:
        raise CompletionParseError(f"Unsupported finish reason: {finish_reason!r}")

    incomplete = finish_reason == "length"
    if incomplete and thinking_mode == "thinking" and thinking_end_token not in text:
        return {
            "role": "assistant",
            "content": "",
            "reasoning_content": text,
            "tool_calls": [],
            "incomplete": True,
        }

    normalized_text = text if text.endswith(eos_token) else text + eos_token
    try:
        parsed = parse_message_from_completion_text(normalized_text, thinking_mode)
    except (AssertionError, ValueError) as exc:
        raise CompletionParseError(str(exc)) from exc

    parsed["incomplete"] = incomplete
    return parsed
