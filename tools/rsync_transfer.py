"""On-demand rsync execution with streaming output and process-group cleanup."""

from __future__ import annotations

import codecs
import os
import re
import selectors
import shlex
import signal
import subprocess
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

DEFAULT_EXCLUDES = [".git", "build/", ".vscode/", "__pycache__/", "*.egg-info/"]
_PROGRESS = re.compile(r"^\s*(\S+)\s+(\d+)%\s+.*$")


def build_rsync_command(host: dict, path: dict, excludes: list[str], *, dry_run: bool) -> list[str]:
    source = Path(path["local_path"])
    source_text = str(source)
    if source.is_dir():
        source_text = source_text.rstrip("/") + "/"
    ssh = ["ssh", "-o", "BatchMode=yes"]
    if host["port"] is not None:
        ssh.extend(("-p", str(host["port"])))
    command = [
        "rsync",
        "--archive",
        "--verbose",
        "--human-readable",
        "--protect-args",
        "--info=progress2",
        "--outbuf=L",
        "-e",
        shlex.join(ssh),
    ]
    command.extend(f"--exclude={pattern}" for pattern in excludes)
    if dry_run:
        command.append("--dry-run")
    command.extend(("--", source_text, f"{host['target']}:{path['remote_path']}"))
    return command


def run_rsync(command: list[str], progress: Callable[[dict], None]) -> None:
    """Read both CR progress and newline logs; empty updates allow cancellation."""
    tail: deque[str] = deque(maxlen=20)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""

    def emit(line: str) -> None:
        line = line.strip()
        if not line:
            return
        tail.append(line)
        fields = {"log": line}
        match = _PROGRESS.match(line)
        if match:
            fields.update(percent=int(match[2]), transferred=match[1], progress_text=line)
        progress(fields)

    with subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        bufsize=0,
    ) as process:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while selector.get_map():
                    progress({})
                    for key, _ in selector.select(timeout=0.25):
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            pending += decoder.decode(b"", final=True)
                            break
                        pending += decoder.decode(chunk)
                        lines = re.split(r"[\r\n]", pending)
                        pending = lines.pop()
                        for line in lines:
                            emit(line)
            if pending:
                emit(pending)
            while process.poll() is None:
                progress({})
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=0.25)
            if process.returncode:
                detail = "\n".join(tail)
                raise RuntimeError(f"rsync 失败，退出码 {process.returncode}\n{detail}")
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
