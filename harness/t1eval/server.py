"""Start and stop llama-server in WSL from Windows (scripts/serve.sh).

serve.sh verifies the GGUF sha256 and llama.cpp commit, prints a launch
manifest as its first stdout line, then execs the server. The manifest is
returned so every record can carry the exact model identity.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from t1eval.paths import EVAL_ROOT, eval_home

logger = logging.getLogger(__name__)


def _wsl_path(path: Path) -> str:
    drive, rest = str(path.resolve()).split(":", 1)
    return f"/mnt/{drive.lower()}{rest.replace(chr(92), '/')}"


# Not "localhost": on Windows it resolves to ::1 first and falls back to IPv4
# only after ~2 s, which would add 2 s to every measured TTFT.
@dataclass
class Server:
    variant: str
    mode: str
    port: int
    proc: subprocess.Popen
    log_path: Path
    manifest: dict

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"


def stop_all(distro: str) -> None:
    subprocess.run(
        ["wsl.exe", "-d", distro, "-u", "root", "--exec", "bash", "-c", "pkill -f llama-server; sleep 1"],
        check=False,
        capture_output=True,
    )


def _port_busy(port: int) -> bool:
    try:
        httpx.get(f"http://127.0.0.1:{port}/health", timeout=2)
        return True
    except httpx.HTTPError:
        return False


def healthy(port: int) -> bool:
    try:
        return httpx.get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200
    except httpx.HTTPError:
        return False


def _read_manifest(log_path: Path, distro: str) -> dict | None:
    """serve.sh logs `manifest: <wsl path>` on stderr; read that file from WSL.

    (Its stdout copy of the manifest does not survive the wsl.exe relay into a
    redirected file, so the file is the source.)
    """
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("manifest: "):
            path = line.removeprefix("manifest: ").strip()
            out = subprocess.run(
                ["wsl.exe", "-d", distro, "-u", "root", "--exec", "cat", path],
                capture_output=True,
                timeout=30,
            )
            if out.returncode == 0 and out.stdout.strip():
                return json.loads(out.stdout.decode("utf-8"))
    return None


def start(
    variant: str,
    mode: str,
    *,
    port: int,
    distro: str,
    timeout_s: float,
    extra_args: list[str] | None = None,
) -> Server:
    stop_all(distro)
    if _port_busy(port):
        raise RuntimeError(f"port {port} still answers after stopping llama-server")
    logs = eval_home() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    log_path = logs / f"server_{variant}_{mode}_{stamp}.log"
    script = _wsl_path(EVAL_ROOT / "scripts" / "serve.sh")
    cmd = [
        "wsl.exe",
        "-d",
        distro,
        "-u",
        "root",
        "--exec",
        "bash",
        script,
        "--variant",
        variant,
        "--mode",
        mode,
        "--port",
        str(port),
        *(extra_args or []),
    ]
    env = {**os.environ, "MSYS_NO_PATHCONV": "1"}
    fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    deadline = time.monotonic() + timeout_s
    manifest: dict | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited ({proc.returncode}); see {log_path}")
        if manifest is None:
            manifest = _read_manifest(log_path, distro)
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200 and manifest:
                if manifest.get("mode") != mode or manifest.get("variant") != variant:
                    raise RuntimeError(f"server manifest does not match request: {manifest}")
                if not manifest.get("sha256_verified"):
                    raise RuntimeError(f"GGUF checksum not verified: {manifest}")
                logger.info("llama-server %s/%s ready on :%d", variant, mode, port)
                return Server(variant, mode, port, proc, log_path, manifest)
        except httpx.HTTPError:
            pass
        time.sleep(2)
    proc.kill()
    raise TimeoutError(f"llama-server not healthy after {timeout_s}s; see {log_path}")


def stop(server: Server, distro: str) -> None:
    stop_all(distro)
    try:
        server.proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        server.proc.kill()
