"""Manage the per-user launchd agent for the local MLX server."""

import argparse
import os
import plistlib
import subprocess
import time
import urllib.request
from pathlib import Path


LABEL = "com.takahirome.deepseek-v4-flash-mlx"
DEFAULT_MODEL_PATH = Path(
    "/Volumes/Storage SSD/LMStudioModels/Vontra/DeepSeek-V4-Flash-0731-MXFP4-MLX"
)
DEFAULT_HEALTH_URL = "http://127.0.0.1:7777/health"


def build_launch_agent_config(module_dir: Path, model_path: Path):
    module_dir = module_dir.resolve()
    model_path = model_path.resolve()
    logs_dir = Path.home() / "Library" / "Logs"
    return {
        "Label": LABEL,
        "ProgramArguments": [str(module_dir / "launch.sh")],
        "WorkingDirectory": str(module_dir),
        "EnvironmentVariables": {
            "MODEL_PATH": str(model_path),
            "PYTHONUNBUFFERED": "1",
        },
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 30,
        "StandardOutPath": str(logs_dir / f"{LABEL}.out.log"),
        "StandardErrorPath": str(logs_dir / f"{LABEL}.err.log"),
    }


def agent_path():
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def launchctl(*arguments, check=True):
    return subprocess.run(
        ["launchctl", *arguments],
        check=check,
        text=True,
        capture_output=True,
    )


def wait_for_health(url=DEFAULT_HEALTH_URL, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError(f"server did not become healthy within {timeout} seconds")


def launchd_domain():
    return f"gui/{os.getuid()}"


def launchd_target():
    return f"{launchd_domain()}/{LABEL}"


def start():
    destination = agent_path()
    launchctl("bootstrap", launchd_domain(), str(destination), check=False)
    launchctl("kickstart", "-k", launchd_target())
    wait_for_health()
    print(f"started and healthy: {launchd_target()}")


def stop():
    destination = agent_path()
    launchctl("bootout", launchd_domain(), str(destination), check=False)
    print(f"stopped: {launchd_target()}")


def restart():
    stop()
    start()


def install(module_dir: Path, model_path: Path):
    destination = agent_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    (Path.home() / "Library" / "Logs").mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as file:
        plistlib.dump(build_launch_agent_config(module_dir, model_path), file)

    launchctl("bootout", launchd_domain(), str(destination), check=False)
    launchctl("bootstrap", launchd_domain(), str(destination))
    launchctl("kickstart", "-k", launchd_target())
    wait_for_health()
    print(f"installed and healthy: {destination}")


def uninstall():
    destination = agent_path()
    launchctl("bootout", launchd_domain(), str(destination), check=False)
    if destination.exists():
        destination.unlink()
    print(f"uninstalled: {destination}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices={"install", "start", "stop", "restart", "status", "uninstall"},
    )
    parser.add_argument("--module-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    if args.command == "install":
        install(args.module_dir, args.model_path)
    elif args.command == "start":
        start()
    elif args.command == "stop":
        stop()
    elif args.command == "restart":
        restart()
    elif args.command == "uninstall":
        uninstall()
    else:
        result = launchctl("print", launchd_target(), check=False)
        print(result.stdout or result.stderr, end="")
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
