import tempfile
import unittest
from pathlib import Path

from process_lock import AlreadyRunningError, ProcessLock


class ProcessLockTests(unittest.TestCase):
    def test_prevents_a_second_model_process_before_loading(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            lock_path = Path(temp_dir) / "server.lock"
            first = ProcessLock(lock_path)
            second = ProcessLock(lock_path)
            first.acquire()
            try:
                with self.assertRaises(AlreadyRunningError):
                    second.acquire()
            finally:
                first.release()

            second.acquire()
            second.release()


if __name__ == "__main__":
    unittest.main()
