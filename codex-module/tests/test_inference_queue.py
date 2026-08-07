import threading
import time
import unittest

from inference_queue import (
    InferenceQueue,
    QueueBusyError,
    QueueWaitTimeoutError,
)


class InferenceQueueTests(unittest.TestCase):
    def tearDown(self):
        queue = getattr(self, "queue", None)
        if queue is not None:
            queue.shutdown(timeout=1)

    def test_serializes_concurrent_inference(self):
        self.queue = InferenceQueue(max_pending=2, wait_timeout=1)
        release_first = threading.Event()
        first_started = threading.Event()
        active = 0
        max_active = 0
        lock = threading.Lock()
        results = []

        def task(name, release=None):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            if name == "first":
                first_started.set()
            if release is not None:
                release.wait(1)
            with lock:
                active -= 1
            return name

        first = threading.Thread(
            target=lambda: results.append(self.queue.submit(lambda: task("first", release_first)))
        )
        second = threading.Thread(
            target=lambda: results.append(self.queue.submit(lambda: task("second")))
        )
        first.start()
        self.assertTrue(first_started.wait(1))
        second.start()
        time.sleep(0.05)

        self.assertEqual(1, max_active)
        self.assertEqual(1, self.queue.snapshot()["queue_depth"])

        release_first.set()
        first.join(1)
        second.join(1)

        self.assertCountEqual(["first", "second"], results)
        self.assertEqual(1, max_active)

    def test_rejects_when_pending_queue_is_full(self):
        self.queue = InferenceQueue(max_pending=1, wait_timeout=1)
        release = threading.Event()
        started = threading.Event()

        def blocking_task():
            started.set()
            release.wait(1)
            return "done"

        active = threading.Thread(target=lambda: self.queue.submit(blocking_task))
        pending = threading.Thread(target=lambda: self.queue.submit(lambda: "pending"))
        active.start()
        self.assertTrue(started.wait(1))
        pending.start()
        time.sleep(0.05)

        with self.assertRaises(QueueBusyError):
            self.queue.submit(lambda: "rejected")

        release.set()
        active.join(1)
        pending.join(1)

    def test_times_out_while_waiting_for_inference(self):
        self.queue = InferenceQueue(max_pending=1, wait_timeout=0.05)
        release = threading.Event()
        started = threading.Event()

        def blocking_task():
            started.set()
            release.wait(1)
            return "done"

        active = threading.Thread(target=lambda: self.queue.submit(blocking_task, timeout=1))
        active.start()
        self.assertTrue(started.wait(1))

        with self.assertRaises(QueueWaitTimeoutError):
            self.queue.submit(lambda: "too late")

        release.set()
        active.join(1)

    def test_snapshot_reports_capacity_and_busy_state(self):
        self.queue = InferenceQueue(max_pending=3, wait_timeout=1)
        snapshot = self.queue.snapshot()

        self.assertEqual(3, snapshot["queue_capacity"])
        self.assertEqual(0, snapshot["queue_depth"])
        self.assertFalse(snapshot["busy"])


if __name__ == "__main__":
    unittest.main()
