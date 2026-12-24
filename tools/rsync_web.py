#!/usr/bin/env python3
"""Local web interface for model pulls and outbound rsync transfers."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import signal
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mujoco_sim.tools.remote_file_sync import (  # noqa: E402
    RemoteFileSyncConfig,
    parse_sftp_url,
    sync_latest_remote_file,
)
from mujoco_sim.tools.rsync_transfer import DEFAULT_EXCLUDES, build_rsync_command, run_rsync  # noqa: E402

DEFAULT_CONFIG = PROJECT_ROOT / "mujoco_sim/configs/rsync_web.json"
TERMINAL = {"completed", "skipped", "failed"}


def default_config() -> dict:
    """Seed a custom configuration file from the repository configuration."""
    return json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))


def sync_config(host: dict, path: dict) -> RemoteFileSyncConfig:
    target = host["target"]
    # This field is an OpenSSH destination, never an option or shell command.
    if not isinstance(target, str) or not re.fullmatch(r"[\w.][\w.@:\[\]-]*", target, flags=re.ASCII):
        raise ValueError("SSH 目标应为主机别名、主机名或 user@host")
    port = host["port"]
    if port is not None and (type(port) is not int or not 1 <= port <= 65535):
        raise ValueError("SSH 端口必须介于 1 和 65535 之间")
    if not path["remote_dir"].startswith("/") or not Path(path["local_dir"]).is_absolute():
        raise ValueError("远端和本地目录必须为绝对路径")
    remote_url = f"sftp://{target}{f':{port}' if port else ''}{quote(path['remote_dir'], safe='/')}"
    parse_sftp_url(remote_url)
    return RemoteFileSyncConfig(
        remote_url=remote_url, local_dir=Path(path["local_dir"]), file_pattern=path["file_pattern"]
    )


def normalize_config(config: dict) -> dict:
    """Add the documented defaults for older custom JSON files."""
    result = copy.deepcopy(config)
    result.setdefault("exclude_patterns", list(DEFAULT_EXCLUDES))
    for host in result["hosts"]:
        host.setdefault("sync_paths", [])
    return result


def validate_config(config: dict) -> None:
    if not isinstance(config, dict) or not isinstance(config.get("hosts"), list):
        raise ValueError("配置需要 hosts 列表")
    excludes = config["exclude_patterns"]
    if not isinstance(excludes, list) or any(
        not isinstance(pattern, str) or not pattern or any(c in pattern for c in "\x00\r\n") for pattern in excludes
    ):
        raise ValueError("忽略规则必须为非空文本列表，每条规则不能包含换行或 NUL")
    ids = set()
    for host in config["hosts"]:
        for item in [host, *host["paths"], *host["sync_paths"]]:
            if not isinstance(item["id"], str) or not item["id"] or item["id"] in ids:
                raise ValueError("主机和路径 ID 必须唯一且非空")
            ids.add(item["id"])
            if not isinstance(item["name"], str) or not item["name"].strip():
                raise ValueError("名称不能为空")
        # Validate the SSH destination even when a host has no saved paths.
        sync_config(host, {"remote_dir": "/", "local_dir": "/", "file_pattern": "*"})
        for path in host["paths"]:
            for key in ("remote_dir", "local_dir", "file_pattern"):
                if not isinstance(path[key], str) or not path[key] or any(c in path[key] for c in "\x00\r\n"):
                    raise ValueError("路径和文件匹配规则不能为空或包含换行/NUL")
            sync_config(host, path)

        for path in host["sync_paths"]:
            local, remote = path["local_path"], path["remote_path"]
            if any(
                not isinstance(value, str) or not value or any(c in value for c in "\x00\r\n")
                for value in (local, remote)
            ):
                raise ValueError("同步路径必须为非空文本，不能包含换行或 NUL")
            if not Path(local).is_absolute() or not remote.startswith("/"):
                raise ValueError("同步源路径和远端目标路径必须为绝对路径")


class App:
    def __init__(self, config_path: Path):
        self.config_path = config_path
        self.condition = threading.Condition()
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None
        self.task: dict | None = None
        self.version = 0
        self.logs: deque[str] = deque(maxlen=2000)
        self.log_count = 0
        if config_path.exists():
            self.config = normalize_config(json.loads(config_path.read_text(encoding="utf-8")))
            validate_config(self.config)
        else:
            self.config = default_config()
            self.save(self.config)

    def save(self, config: dict) -> None:
        config = normalize_config(config)
        validate_config(config)
        with self.condition:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, name = tempfile.mkstemp(dir=self.config_path.parent, suffix=".tmp")
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                    json.dump(config, stream, ensure_ascii=False, indent=2)
                    stream.write("\n")
                os.replace(name, self.config_path)
            finally:
                Path(name).unlink(missing_ok=True)
            self.config = copy.deepcopy(config)

    def update(self, fields: dict) -> None:
        with self.condition:
            updated = {**self.task, **fields}
            if updated != self.task:
                self.task = updated
                self.version += 1
                self.condition.notify_all()

    def start(self, request: dict) -> dict:
        with self.condition:
            if self.task and self.task["status"] == "running":
                raise RuntimeError("已有拉取或同步任务正在运行")
            host = next(h for h in self.config["hosts"] if h["id"] == request["host_id"])
            mode = request.get("mode", "pull")
            if mode == "sync":
                return self.start_sync(host, request)
            if mode != "pull":
                raise ValueError("任务类型必须为 pull 或 sync")
            path = next(p for p in host["paths"] if p["id"] == request["path_id"])
            config = sync_config(host, path)
            overwrite = request["overwrite"]
            if type(overwrite) is not bool:
                raise ValueError("overwrite 必须为布尔值")
            self.cancel.clear()
            self.task = {
                "id": uuid.uuid4().hex,
                "mode": "pull",
                "status": "running",
                "stage": "starting",
                "host": host["name"],
                "path": path["name"],
                "overwrite": overwrite,
                "downloaded": 0,
                "total": 0,
                "percent": 0,
            }
            self.version += 1
            self.condition.notify_all()
            self.thread = threading.Thread(target=self.run, args=(config, overwrite), daemon=True)
            self.thread.start()
            return copy.deepcopy(self.task)

    def start_sync(self, host: dict, request: dict) -> dict:
        ids = request["path_ids"]
        if not isinstance(ids, list) or not ids or any(not isinstance(item, str) for item in ids):
            raise ValueError("请至少勾选一组同步路径")
        selected = set(ids)
        if len(selected) != len(ids):
            raise ValueError("同步路径不能重复选择")
        paths = [path for path in host["sync_paths"] if path["id"] in selected]
        if len(paths) != len(selected):
            raise ValueError("所选同步路径不存在")
        dry_run = request["dry_run"]
        if type(dry_run) is not bool:
            raise ValueError("dry_run 必须为布尔值")
        self.cancel.clear()
        self.logs.clear()
        self.log_count = 0
        self.task = {
            "id": uuid.uuid4().hex,
            "mode": "sync",
            "status": "running",
            "stage": "starting",
            "host": host["name"],
            "dry_run": dry_run,
            "completed_paths": 0,
            "path_count": len(paths),
            "path_index": 0,
            "percent": None,
            "logs": [],
            "dropped_logs": 0,
            "items": [{**path, "status": "not_started"} for path in paths],
        }
        self.version += 1
        self.condition.notify_all()
        self.thread = threading.Thread(
            target=self.run_sync,
            args=(copy.deepcopy(host), copy.deepcopy(paths), list(self.config["exclude_patterns"]), dry_run),
            daemon=True,
        )
        self.thread.start()
        return copy.deepcopy(self.task)

    def run_sync(self, host: dict, paths: list[dict], excludes: list[str], dry_run: bool) -> None:
        items = [{**path, "status": "not_started"} for path in paths]

        def progress(fields: dict) -> None:
            if self.cancel.is_set():
                raise InterruptedError("服务退出，同步已中止")
            fields = dict(fields)
            line = fields.pop("log", None)
            if line is not None:
                self.logs.append(line)
                self.log_count += 1
                fields.update(logs=list(self.logs), dropped_logs=self.log_count - len(self.logs))
            if fields:
                self.update(fields)

        current = None
        try:
            for index, path in enumerate(paths):
                current = items[index]
                current["status"] = "running"
                self.update(
                    {
                        "stage": "syncing",
                        "path_index": index + 1,
                        "path": path["name"],
                        "local_path": path["local_path"],
                        "remote_path": path["remote_path"],
                        "percent": None,
                        "progress_text": "",
                        "items": copy.deepcopy(items),
                    }
                )
                progress({"log": f"[{index + 1}/{len(paths)}] {path['local_path']} → {path['remote_path']}"})
                run_rsync(build_rsync_command(host, path, excludes, dry_run=dry_run), progress)
                current["status"] = "completed"
                self.update({"completed_paths": index + 1, "items": copy.deepcopy(items)})
            self.update({"status": "completed", "stage": "completed"})
        except Exception as exc:
            if current is not None:
                current.update(status="failed", error=str(exc))
            self.update({"status": "failed", "stage": "failed", "error": str(exc), "items": copy.deepcopy(items)})

    def run(self, config: RemoteFileSyncConfig, overwrite: bool) -> None:
        def progress(fields: dict) -> None:
            if self.cancel.is_set():
                raise InterruptedError("服务退出，拉取已中止")
            self.update(fields)

        try:
            copied = sync_latest_remote_file(config, overwrite=overwrite, progress=progress)
            self.update({"status": "completed" if copied else "skipped"})
        except Exception as exc:
            self.update({"status": "failed", "stage": "failed", "error": str(exc)})

    def close(self) -> None:
        self.cancel.set()
        if self.thread:
            self.thread.join()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def __init__(self, address: tuple, app: App):
        self.app = app
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    server: Server
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        pass

    def reply(self, payload, status: int = 200, content_type: str = "application/json; charset=utf-8") -> None:
        data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def allowed(self) -> bool:
        host = self.headers.get("Host", "")
        if host not in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}:
            self.reply({"error": "仅允许本机访问"}, 403)
            return False
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{host}":
            self.reply({"error": "不允许跨域请求"}, 403)
            return False
        return True

    def do_GET(self) -> None:
        if not self.allowed():
            return
        route = urlsplit(self.path).path
        app = self.server.app
        if route == "/":
            self.reply(Path(__file__).with_suffix(".html").read_bytes(), content_type="text/html; charset=utf-8")
        elif route in {"/api/config", "/api/task"}:
            with app.condition:
                snapshot = copy.deepcopy(app.config if route == "/api/config" else app.task)
            self.reply(snapshot)
        elif route == "/api/events":
            self.events()
        else:
            self.reply({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        if not self.allowed():
            self.close_connection = True
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("请求必须使用 application/json")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("请求大小必须介于 1 字节和 1 MiB 之间")
            request = json.loads(self.rfile.read(length))
            if self.path == "/api/config":
                self.server.app.save(request)
                self.reply({"saved": True})
            elif self.path == "/api/task":
                self.reply(self.server.app.start(request), HTTPStatus.ACCEPTED)
            else:
                self.reply({"error": "Not found"}, 404)
        except RuntimeError as exc:
            self.reply({"error": str(exc)}, 409)
        except (ValueError, KeyError, TypeError, StopIteration, AttributeError) as exc:
            self.close_connection = True
            self.reply({"error": str(exc) or "主机或路径不存在"}, 400)
        except OSError as exc:
            self.reply({"error": str(exc)}, 500)

    def events(self) -> None:
        app = self.server.app
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        version = -1
        try:
            while True:
                with app.condition:
                    app.condition.wait_for(lambda previous=version: app.version != previous, timeout=15)
                    task, version = copy.deepcopy(app.task), app.version
                self.wfile.write(f"data: {json.dumps(task, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()
                if task is None or task["status"] in TERMINAL:
                    return
                if task.get("mode") == "sync":
                    time.sleep(0.1)  # Batch log bursts only while a sync task is running.
        except (BrokenPipeError, ConnectionResetError):
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    app = App(args.config.expanduser())
    server = Server(("127.0.0.1", args.port), app)

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    print(f"文件同步与模型拉取 Web：http://127.0.0.1:{server.server_port}  配置：{app.config_path}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        server.server_close()


if __name__ == "__main__":
    main()
