import json
import threading
import time
import unittest
import urllib.error
import urllib.request

from api_server import create_http_server, messages_from_responses
from inference_queue import InferenceQueue


def generation_result(content="checked</think>OK"):
    return {
        "text": content,
        "finish_reason": "stop",
        "prompt_tokens": 10,
        "generation_tokens": 1,
        "prompt_tps": 10.0,
        "generation_tps": 10.0,
        "peak_memory_gb": 1.0,
    }


class APIServerConcurrencyTests(unittest.TestCase):
    def tearDown(self):
        server = getattr(self, "server", None)
        if server is not None:
            server.shutdown()
            server.server_close()
            server.inference_queue.shutdown(timeout=1)

    def start_server(self, generate, *, max_pending=1, wait_timeout=1):
        self.server = create_http_server(
            "127.0.0.1",
            0,
            generate,
            max_pending=max_pending,
            wait_timeout=wait_timeout,
        )
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def post_chat(self):
        body = json.dumps(
            {"messages": [{"role": "user", "content": "test"}], "max_tokens": 1}
        ).encode()
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            return response.status, json.load(response)

    def get_health(self):
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=1) as response:
            return json.load(response)

    def test_health_stays_responsive_and_full_queue_returns_429(self):
        release = threading.Event()
        started = threading.Event()
        active = 0
        max_active = 0
        lock = threading.Lock()

        def generate(messages, request):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            started.set()
            release.wait(2)
            with lock:
                active -= 1
            return generation_result()

        self.start_server(generate)
        first = threading.Thread(target=self.post_chat)
        second = threading.Thread(target=self.post_chat)
        first.start()
        self.assertTrue(started.wait(1))

        health = self.get_health()
        self.assertTrue(health["busy"])
        self.assertEqual(0, health["queue_depth"])

        second.start()
        time.sleep(0.05)
        health = self.get_health()
        self.assertEqual(1, health["queue_depth"])

        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post_chat()
        self.assertEqual(429, error.exception.code)
        self.assertEqual("1", error.exception.headers["Retry-After"])
        error.exception.close()

        release.set()
        first.join(1)
        second.join(1)
        self.assertEqual(1, max_active)

    def test_queue_wait_timeout_returns_504(self):
        release = threading.Event()
        started = threading.Event()

        def generate(messages, request):
            started.set()
            release.wait(2)
            return generation_result()

        self.start_server(generate, wait_timeout=0.05)
        first_status = []

        def post_first():
            try:
                self.post_chat()
            except urllib.error.HTTPError as error:
                first_status.append(error.code)
                error.close()

        first = threading.Thread(target=post_first)
        first.start()
        self.assertTrue(started.wait(1))

        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post_chat()
        self.assertEqual(504, error.exception.code)
        error.exception.close()

        release.set()
        first.join(1)
        self.assertEqual([504], first_status)

    def test_uses_supplied_queue_for_model_load_and_generation_thread(self):
        queue = InferenceQueue(max_pending=1, wait_timeout=1)
        model_thread = queue.submit(threading.get_ident)

        def generate(messages, request):
            self.assertEqual(model_thread, threading.get_ident())
            return generation_result()

        self.server = create_http_server(
            "127.0.0.1",
            0,
            generate,
            inference_queue=queue,
        )
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

        status, response = self.post_chat()

        self.assertEqual(200, status)
        self.assertEqual("OK", response["choices"][0]["message"]["content"])

    def test_converts_responses_function_call_history_to_model_messages(self):
        messages = messages_from_responses(
            {
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "make a game"}],
                    },
                    {
                        "type": "function_call",
                        "call_id": "call_123",
                        "name": "write_file",
                        "arguments": '{"path":"index.html"}',
                    },
                    {
                        "type": "function_call_output",
                        "call_id": "call_123",
                        "output": "done",
                    },
                    {"type": "reasoning", "summary": []},
                ]
            }
        )

        self.assertEqual(["user", "assistant", "tool"], [item["role"] for item in messages])
        self.assertEqual("call_123", messages[1]["tool_calls"][0]["id"])
        self.assertEqual("call_123", messages[2]["tool_call_id"])
        self.assertEqual("done", messages[2]["content"])

    def test_skips_empty_responses_messages_rejected_by_mlx_template(self):
        messages = messages_from_responses(
            {
                "input": [
                    {"type": "message", "role": "developer", "content": ""},
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "make a game"}],
                    },
                ]
            }
        )

        self.assertEqual([{"role": "user", "content": "make a game"}], messages)


if __name__ == "__main__":
    unittest.main()
