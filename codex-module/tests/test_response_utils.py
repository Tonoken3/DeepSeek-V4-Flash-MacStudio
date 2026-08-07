import unittest

from response_utils import (
    build_models_payload,
    build_responses_output,
    build_responses_sse_events,
    CompletionParseError,
    normalize_request_path,
    parse_generated_completion,
    resolve_max_tokens,
)


class ParseGeneratedCompletionTests(unittest.TestCase):
    def test_resolves_chat_and_responses_token_limits(self):
        self.assertEqual(16384, resolve_max_tokens({}, 16384))
        self.assertEqual(8000, resolve_max_tokens({"max_output_tokens": 8000}, 16384))
        self.assertEqual(4096, resolve_max_tokens({"max_tokens": 4096}, 16384))
        self.assertEqual(16384, resolve_max_tokens({"max_tokens": 99999}, 16384))
        self.assertEqual(1, resolve_max_tokens({"max_tokens": 0}, 16384))

    def test_builds_responses_stream_through_completed_event(self):
        payload = {
            "id": "resp_test",
            "status": "completed",
            "output_text": "2",
            "output": [
                {
                    "type": "message",
                    "id": "msg_test",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "2", "annotations": []}
                    ],
                }
            ],
        }

        events = build_responses_sse_events(payload)

        self.assertEqual("response.created", events[0]["type"])
        self.assertEqual("response.output_text.delta", events[3]["type"])
        self.assertEqual("2", events[3]["delta"])
        self.assertEqual("response.completed", events[-1]["type"])
        self.assertEqual(payload, events[-1]["response"])

    def test_builds_function_call_output_and_sse_events(self):
        output = build_responses_output(
            {
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": '{"path":"index.html"}',
                        },
                    }
                ],
            }
        )

        self.assertEqual("function_call", output[0]["type"])
        self.assertEqual("write_file", output[0]["name"])
        self.assertTrue(output[0]["call_id"].startswith("call_"))

        payload = {
            "id": "resp_tool",
            "status": "completed",
            "output_text": "",
            "output": output,
        }
        events = build_responses_sse_events(payload)
        event_types = [event["type"] for event in events]

        self.assertIn("response.function_call_arguments.delta", event_types)
        self.assertIn("response.function_call_arguments.done", event_types)
        self.assertEqual("response.completed", event_types[-1])

    def test_builds_codex_and_openai_models_payload(self):
        payload = build_models_payload("deepseek-v4-flash-0731-mlx")

        self.assertEqual("deepseek-v4-flash-0731-mlx", payload["data"][0]["id"])
        self.assertEqual("deepseek-v4-flash-0731-mlx", payload["models"][0]["slug"])
        self.assertEqual(1_048_576, payload["models"][0]["context_window"])
        self.assertFalse(payload["models"][0]["supports_parallel_tool_calls"])

    def test_normalizes_codex_models_query_path(self):
        self.assertEqual(
            "/v1/models",
            normalize_request_path("/v1/models?client_version=0.146.1"),
        )

    def test_accepts_mlx_stop_without_eos_text(self):
        result = parse_generated_completion(
            "checked</think>2",
            thinking_mode="thinking",
            finish_reason="stop",
        )

        self.assertEqual("checked", result["reasoning_content"])
        self.assertEqual("2", result["content"])
        self.assertFalse(result["incomplete"])

    def test_returns_partial_reasoning_when_length_stops_before_think_end(self):
        result = parse_generated_completion(
            "still reasoning",
            thinking_mode="thinking",
            finish_reason="length",
        )

        self.assertEqual("still reasoning", result["reasoning_content"])
        self.assertEqual("", result["content"])
        self.assertTrue(result["incomplete"])

    def test_returns_partial_content_when_length_stops_after_think_end(self):
        result = parse_generated_completion(
            "checked</think>partial answer",
            thinking_mode="thinking",
            finish_reason="length",
        )

        self.assertEqual("checked", result["reasoning_content"])
        self.assertEqual("partial answer", result["content"])
        self.assertTrue(result["incomplete"])

    def test_rejects_malformed_stop_without_think_end(self):
        with self.assertRaises(CompletionParseError):
            parse_generated_completion(
                "malformed reasoning",
                thinking_mode="thinking",
                finish_reason="stop",
            )

    def test_accepts_chat_stop_without_eos_text(self):
        result = parse_generated_completion(
            "hello",
            thinking_mode="chat",
            finish_reason="stop",
        )

        self.assertEqual("hello", result["content"])
        self.assertFalse(result["incomplete"])

    def test_rejects_unknown_finish_reason(self):
        with self.assertRaises(CompletionParseError):
            parse_generated_completion(
                "hello",
                thinking_mode="chat",
                finish_reason=None,
            )


if __name__ == "__main__":
    unittest.main()
