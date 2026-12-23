#!/usr/bin/env python3
"""Local web interface for URDF to MJCF conversion, without saved form settings."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing.connection import Connection
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mujoco_sim.utils.urdf2xml import convert_urdf_to_mjcf  # noqa: E402

DEFAULTS = {
    "urdf_path": "",
    "base_body_name": "",
    "output_path": "",
    "overwrite": False,
    "fix_mesh_paths": True,
    "keep_visuals": True,
    "add_motor_actuators": True,
    "motor_force_limit": 99.0,
    "keep_temp": False,
    "allow_missing_meshes": False,
    "package_roots": [],
    "package_map_items": [],
}
LOG_LIMIT = 2000


def conversion_options(request: dict) -> dict:
    """Translate the web form to the existing converter's arguments."""
    options = {key: request[key] for key in DEFAULTS}
    for key in ("urdf_path", "base_body_name", "output_path"):
        if not isinstance(options[key], str):
            raise ValueError(f"{key} 必须为文本")
    if not options["urdf_path"].strip() or not options["base_body_name"].strip():
        raise ValueError("输入 URDF 和基座名称不能为空")
    for key, value in DEFAULTS.items():
        if isinstance(value, bool) and type(options[key]) is not bool:
            raise ValueError(f"{key} 必须为布尔值")
    for key in ("package_roots", "package_map_items"):
        if not isinstance(options[key], list) or any(not isinstance(item, str) for item in options[key]):
            raise ValueError(f"{key} 必须为文本列表")
    limit = options["motor_force_limit"]
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("motor 力矩上限必须为有限正数")
    source = Path(options["urdf_path"]).expanduser().resolve()
    output = (
        Path(options["output_path"]).expanduser().resolve() if options["output_path"] else source.with_suffix(".xml")
    )
    if source == output:
        raise ValueError("输出 XML 不能与输入 URDF 为同一文件")
    if options["keep_temp"] and source == output.with_name(output.stem + "_resolved_mesh_paths.urdf").resolve():
        raise ValueError("中间 URDF 的保存路径不能覆盖输入 URDF")
    options.update(urdf_path=source, output_path=output, base_body_name=options["base_body_name"].strip())
    return options


def browse_directory(directory: str, mode: str) -> dict:
    if mode not in {"urdf", "directory"}:
        raise ValueError("目录浏览模式无效")
    path = Path(directory).expanduser().resolve()
    entries = []
    with os.scandir(path) as iterator:
        for entry in iterator:
            is_directory = entry.is_dir()
            if is_directory or (mode == "urdf" and entry.name.lower().endswith(".urdf") and entry.is_file()):
                entries.append({"name": entry.name, "path": entry.path, "directory": is_directory})
    entries.sort(key=lambda item: (not item["directory"], item["name"].casefold()))
    return {"path": str(path), "parent": str(path.parent), "entries": entries}


class LogStream:
    """Capture Python conversion output inside its isolated worker process."""

    def __init__(self, connection: Connection):
        self.connection = connection
        self.pending = ""

    def write(self, text: str) -> int:
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            self.connection.send({"log": line})
        return len(text)

    def flush(self) -> None:
        if self.pending:
            self.connection.send({"log": self.pending})
            self.pending = ""


def conversion_worker(connection: Connection, options: dict, work_dir: Path) -> None:
    stream = LogStream(connection)
    try:
        with redirect_stdout(stream), redirect_stderr(stream):
            convert_urdf_to_mjcf(**options, work_dir=work_dir, progress=lambda stage: connection.send({"stage": stage}))
        stream.flush()
        connection.send({"result": "completed"})
    except Exception as exc:
        stream.flush()
        connection.send({"result": "failed", "error": str(exc)})
    finally:
        connection.close()


class App:
    def __init__(self):
        self.condition = threading.Condition()
        self.task: dict | None = None
        self.logs: deque[str] = deque(maxlen=LOG_LIMIT)
        self.log_count = 0
        self.version = 0
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None
        self.context = multiprocessing.get_context("spawn")

    def snapshot(self) -> dict | None:
        with self.condition:
            if self.task is None:
                return None
            return {**self.task, "logs": list(self.logs), "dropped_logs": self.log_count - len(self.logs)}

    def update(self, **fields) -> None:
        with self.condition:
            self.task.update(fields)
            self.version += 1
            self.condition.notify_all()

    def log(self, line: str) -> None:
        with self.condition:
            self.logs.append(line)
            self.log_count += 1
            self.version += 1
            self.condition.notify_all()

    def start(self, request: dict) -> dict:
        with self.condition:
            if self.task and self.task["status"] == "running":
                raise RuntimeError("已有转换任务正在运行")
            options = conversion_options(request)
            self.cancel.clear()
            self.logs.clear()
            self.log_count = 0
            self.task = {
                "id": uuid.uuid4().hex,
                "status": "running",
                "stage": "starting",
                "urdf_path": str(options["urdf_path"]),
                "output_path": str(options["output_path"]),
            }
            self.version += 1
            self.condition.notify_all()
            self.thread = threading.Thread(target=self.run, args=(options,), daemon=True)
            self.thread.start()
            return self.snapshot()

    def run(self, options: dict) -> None:
        process = None
        receiver = sender = None
        stage = sidecar = None
        work_dir = None
        try:
            output = options["output_path"]
            if not options["overwrite"] and os.path.lexists(output):
                raise FileExistsError(f"输出已存在，请勾选覆盖：{output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            descriptor, name = tempfile.mkstemp(prefix=f".{output.stem}.", suffix=".xml", dir=output.parent)
            os.close(descriptor)
            stage = Path(name)
            sidecar = stage.with_name(stage.stem + "_resolved_mesh_paths.urdf")
            work_dir = Path(tempfile.mkdtemp(prefix="urdf2xml_"))
            worker_options = {**options, "output_path": stage, "overwrite": True}
            receiver, sender = self.context.Pipe(duplex=False)
            process = self.context.Process(
                target=conversion_worker, args=(sender, worker_options, work_dir), daemon=True
            )
            process.start()
            sender.close()
            result = None
            eof = False
            while True:
                if self.cancel.is_set():
                    raise InterruptedError("服务退出，转换已中止")
                if not eof and receiver.poll(0.1):
                    try:
                        event = receiver.recv()
                    except EOFError:
                        eof = True
                    else:
                        if "log" in event:
                            self.log(event["log"])
                        elif "stage" in event:
                            self.update(stage=event["stage"])
                        elif "result" in event:
                            result = event
                elif eof:
                    process.join(0.1)
                if not process.is_alive() and (eof or not receiver.poll()):
                    break
            process.join()
            if self.cancel.is_set():
                raise InterruptedError("服务退出，转换已中止")
            if process.exitcode != 0:
                raise RuntimeError(f"转换进程异常退出，退出码：{process.exitcode}")
            if result is None:
                raise RuntimeError("转换进程未返回结果")
            if result["result"] == "failed":
                raise RuntimeError(result["error"])
            self.update(stage="publishing")
            # All compilation and validation finished before any existing XML is replaced.
            if options["keep_temp"]:
                retained = output.with_name(output.stem + "_resolved_mesh_paths.urdf")
                shutil.copy2(sidecar, retained)
            if options["overwrite"]:
                os.replace(stage, output)
            else:
                os.link(stage, output)
            self.log(f"[OK] 转换完成：{output}")
            terminal = {"status": "completed", "stage": "completed"}
        except Exception as exc:
            terminal = {"status": "failed", "stage": "failed", "error": str(exc)}
        finally:
            if process is not None and process.pid is not None:
                if process.is_alive():
                    process.terminate()
                    process.join(2)
                    if process.is_alive():
                        process.kill()
                process.join()
                process.close()
            for connection in (receiver, sender):
                if connection is not None:
                    connection.close()
            for temporary in (stage, sidecar):
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            if work_dir is not None:
                shutil.rmtree(work_dir)
        self.update(**terminal)

    def close(self) -> None:
        self.cancel.set()
        if self.thread is not None:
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
        origin = self.headers.get("Origin")
        if host not in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"} or (
            origin and origin != f"http://{host}"
        ):
            self.close_connection = True
            self.reply({"error": "仅允许本机同源访问"}, 403)
            return False
        return True

    def do_GET(self) -> None:
        if not self.allowed():
            return
        url = urlsplit(self.path)
        try:
            if url.path == "/":
                self.reply(Path(__file__).with_suffix(".html").read_bytes(), content_type="text/html; charset=utf-8")
            elif url.path == "/api/defaults":
                self.reply({"form": DEFAULTS, "browse_root": str(PROJECT_ROOT)})
            elif url.path == "/api/browse":
                query = parse_qs(url.query)
                self.reply(browse_directory(query.get("path", [str(PROJECT_ROOT)])[0], query.get("mode", ["urdf"])[0]))
            elif url.path == "/api/task":
                self.reply(self.server.app.snapshot())
            elif url.path == "/api/events":
                self.events()
            else:
                self.reply({"error": "Not found"}, 404)
        except (OSError, ValueError) as exc:
            self.reply({"error": str(exc)}, 400)

    def do_POST(self) -> None:
        if not self.allowed():
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("请求必须使用 application/json")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("请求大小必须介于 1 字节和 1 MiB 之间")
            request = json.loads(self.rfile.read(length))
            if self.path != "/api/task":
                self.reply({"error": "Not found"}, 404)
                return
            self.reply(self.server.app.start(request), 202)
        except RuntimeError as exc:
            self.reply({"error": str(exc)}, 409)
        except (ValueError, KeyError, TypeError) as exc:
            self.close_connection = True
            self.reply({"error": str(exc)}, 400)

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
                    version = app.version
                    task = app.snapshot()
                self.wfile.write(f"data: {json.dumps(task, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()
                if task is None or task["status"] != "running":
                    return
                # Batch bursts of log lines; never run this timer while idle.
                time.sleep(0.1)
        except (BrokenPipeError, ConnectionResetError):
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    app = App()
    server = Server(("127.0.0.1", args.port), app)

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    print(f"URDF 转换 Web：http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        server.server_close()


if __name__ == "__main__":
    main()
