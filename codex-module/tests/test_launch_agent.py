import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from launch_agent import build_launch_agent_config, start, stop


class LaunchAgentConfigTests(unittest.TestCase):
    def test_builds_login_agent_for_one_persistent_model_process(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            module_dir = Path(temp_dir) / "codex-module"
            model_path = Path(temp_dir) / "models" / "DeepSeek V4 Flash"
            config = build_launch_agent_config(module_dir, model_path)

        self.assertEqual(
            "com.takahirome.deepseek-v4-flash-mlx",
            config["Label"],
        )
        self.assertEqual(
            [str(module_dir.resolve() / "launch.sh")],
            config["ProgramArguments"],
        )
        self.assertEqual(str(module_dir.resolve()), config["WorkingDirectory"])
        self.assertEqual(
            str(model_path.resolve()),
            config["EnvironmentVariables"]["MODEL_PATH"],
        )
        self.assertEqual("1", config["EnvironmentVariables"]["PYTHONUNBUFFERED"])
        self.assertTrue(config["RunAtLoad"])
        self.assertEqual({"SuccessfulExit": False}, config["KeepAlive"])
        self.assertIn(os.path.expanduser("~/Library/Logs/"), config["StandardOutPath"])

    @patch("launch_agent.wait_for_health")
    @patch("launch_agent.launchctl")
    @patch("launch_agent.agent_path")
    def test_start_bootstraps_agent_and_waits_for_health(
        self, mock_agent_path, mock_launchctl, mock_wait_for_health
    ):
        mock_agent_path.return_value = Path("/tmp/test-agent.plist")

        start()

        mock_launchctl.assert_any_call(
            "bootstrap", f"gui/{os.getuid()}", "/tmp/test-agent.plist", check=False
        )
        mock_launchctl.assert_any_call(
            "kickstart", "-k", f"gui/{os.getuid()}/com.takahirome.deepseek-v4-flash-mlx"
        )
        mock_wait_for_health.assert_called_once()

    @patch("launch_agent.launchctl")
    @patch("launch_agent.agent_path")
    def test_stop_boots_out_agent_without_deleting_plist(
        self, mock_agent_path, mock_launchctl
    ):
        mock_agent_path.return_value = Path("/tmp/test-agent.plist")

        stop()

        mock_launchctl.assert_called_once_with(
            "bootout", f"gui/{os.getuid()}", "/tmp/test-agent.plist", check=False
        )


if __name__ == "__main__":
    unittest.main()
