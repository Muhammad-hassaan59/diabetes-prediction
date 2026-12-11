"""Launch both services from any directory; Ctrl+C shuts down both process trees."""

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def wait_for_backend(backend: subprocess.Popen, port: int) -> None:
    url = f"http://127.0.0.1:{port}/ready"
    deadline = time.monotonic() + 30
    while (remaining := deadline - time.monotonic()) > 0:
        if backend.poll() is not None:
            raise SystemExit(f"Backend exited before readiness (code {backend.returncode}).")
        try:
            with urlopen(url, timeout=min(0.3, remaining)) as response:
                if response.status == 200 and backend.poll() is None:
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(max(0, min(0.3, deadline - time.monotonic())))
    raise SystemExit(f"Backend did not become ready within 30 seconds at {url}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--frontend-port", "--port", type=int, default=int(os.getenv("PORT", "5173"))
    )
    parser.add_argument("--strictPort", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--backend-port", type=int, default=8000)
    args = parser.parse_args()
    print("Starting Diabetes Prediction…", flush=True)
    venv_python = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = str(venv_python) if venv_python.is_file() else sys.executable
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        raise SystemExit(
            "Node.js/npm is required. Install Node 24 LTS, then npm ci --prefix frontend."
        )
    env = {
        **os.environ,
        "API_PROXY_TARGET": f"http://127.0.0.1:{args.backend_port}",
        "PYTHONUNBUFFERED": "1",
    }
    options = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    children = []

    def stop(signum=None, frame=None):
        for child in reversed(children):
            if child.poll() is not None:
                continue
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(child.pid), "/T", "/F"],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                os.killpg(child.pid, signal.SIGTERM)
        for child in children:
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    os.killpg(child.pid, signal.SIGKILL)
        if signum is not None:
            raise SystemExit(0)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        children.append(
            subprocess.Popen(
                [
                    python,
                    "-m",
                    "uvicorn",
                    "backend.app.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(args.backend_port),
                    "--no-access-log",
                ],
                cwd=ROOT,
                env=env,
                **options,
            )
        )
        wait_for_backend(children[0], args.backend_port)
        children.append(
            subprocess.Popen(
                [
                    npm,
                    "run",
                    "dev",
                    "--",
                    "--host",
                    args.host,
                    "--port",
                    str(args.frontend_port),
                    "--strictPort",
                ],
                cwd=ROOT / "frontend",
                env=env,
                **options,
            )
        )
        print(
            f"Open http://{args.host}:{args.frontend_port} once both servers are ready.",
            flush=True,
        )
        while all(child.poll() is None for child in children):
            time.sleep(0.25)
        raise SystemExit(next((child.returncode for child in children if child.returncode), 0))
    finally:
        stop()


if __name__ == "__main__":
    main()
