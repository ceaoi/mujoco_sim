"""Local web service for inspecting and replacing PT Actor subnetworks."""

from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from mujoco_sim.tools.core.pt_model import LoadedModel, check_mappings, export_model, load_model

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PAGE_PATH = Path(__file__).resolve().parents[1] / "templates/pt_model_web.html"


def browse_directory(directory: str, mode: str) -> dict:
    if mode not in {"pt", "directory"}:
        raise ValueError("目录浏览模式无效")
    path = Path(directory).expanduser().resolve()
    entries = []
    with os.scandir(path) as iterator:
        for entry in iterator:
            is_directory = entry.is_dir()
            if is_directory or (mode == "pt" and entry.name.lower().endswith(".pt") and entry.is_file()):
                entries.append({"name": entry.name, "path": entry.path, "directory": is_directory})
    entries.sort(key=lambda item: (not item["directory"], item["name"].casefold()))
    return {"path": str(path), "parent": str(path.parent), "entries": entries}


class App:
    def __init__(self):
        self.condition = threading.Condition()
        self.models: dict[str, LoadedModel] = {}
        self.main_id: str | None = None
        self.task: dict | None = None
        self.thread: threading.Thread | None = None
        self.cancel = threading.Event()
        self.version = 0

    def idle(self) -> None:
        if self.task and self.task["status"] == "running":
            raise RuntimeError("已有模型任务正在运行")

    def state(self) -> dict:
        with self.condition:
            return {
                "main_id": self.main_id,
                "models": [{"id": key, **model.summary} for key, model in self.models.items()],
                "task": copy.deepcopy(self.task),
                "browse_root": str(PROJECT_ROOT),
            }

    def snapshot(self) -> dict | None:
        with self.condition:
            return copy.deepcopy(self.task)

    def update(self, **fields) -> None:
        with self.condition:
            self.task.update(fields)
            self.version += 1
            self.condition.notify_all()

    def progress(self, stage: str) -> None:
        if self.cancel.is_set():
            raise InterruptedError("服务退出，模型任务已中止")
        self.update(stage=stage)

    def check(self, mappings: list) -> list:
        with self.condition:
            self.idle()
            if self.main_id is None:
                raise ValueError("请先加载主模型")
            return check_mappings(self.models[self.main_id], self.models, mappings)

    def clear(self, model_id: str | None = None) -> None:
        with self.condition:
            self.idle()
            if model_id is None:
                self.models.clear()
                self.main_id = None
                self.task = None
            else:
                del self.models[model_id]
                if model_id == self.main_id:
                    self.main_id = None

    def start(self, request: dict) -> dict:
        with self.condition:
            self.idle()
            action = request["action"]
            if action == "load":
                if request["role"] not in {"main", "source"}:
                    raise ValueError("模型角色必须为 main 或 source")
                if not isinstance(request["path"], str) or not request["path"].strip():
                    raise ValueError("模型路径不能为空")
            elif action == "export":
                self.check(request["mappings"])
                if type(request["overwrite"]) is not bool or not isinstance(request["output_path"], str):
                    raise ValueError("输出路径应为文本，overwrite 应为布尔值")
            else:
                raise ValueError("任务类型必须为 load 或 export")
            self.cancel.clear()
            self.task = {"id": uuid.uuid4().hex, "action": action, "stage": "starting", "status": "running"}
            self.version += 1
            self.condition.notify_all()
            self.thread = threading.Thread(target=self.run, args=(copy.deepcopy(request),), daemon=True)
            self.thread.start()
            return self.snapshot()

    def run(self, request: dict) -> None:
        try:
            if request["action"] == "load":
                self.progress("loading")
                model = load_model(Path(request["path"]))
                self.progress("analyzing")
                model_id = uuid.uuid4().hex
                with self.condition:
                    if request["role"] == "main":
                        if self.main_id is not None:
                            del self.models[self.main_id]
                        self.main_id = model_id
                    self.models[model_id] = model
                result = {"model_id": model_id, "role": request["role"]}
            else:
                main = self.models[self.main_id]
                output = (
                    Path(request["output_path"])
                    if request["output_path"]
                    else main.path.with_name(main.path.stem + "_reloaded.pt")
                )
                result = export_model(
                    main,
                    self.models,
                    request["mappings"],
                    output,
                    overwrite=request["overwrite"],
                    progress=self.progress,
                )
            self.update(status="completed", stage="completed", result=result)
        except Exception as exc:
            self.update(status="failed", stage="failed", error=str(exc))

    def close(self) -> None:
        self.cancel.set()
        if self.thread is not None:
            self.thread.join()
        with self.condition:
            self.models.clear()
            self.main_id = None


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
                self.reply(PAGE_PATH.read_bytes(), content_type="text/html; charset=utf-8")
            elif url.path == "/api/state":
                self.reply(self.server.app.state())
            elif url.path == "/api/task":
                self.reply(self.server.app.snapshot())
            elif url.path == "/api/browse":
                query = parse_qs(url.query)
                self.reply(browse_directory(query.get("path", [str(PROJECT_ROOT)])[0], query.get("mode", ["pt"])[0]))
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
            app = self.server.app
            if self.path == "/api/task":
                self.reply(app.start(request), 202)
            elif self.path == "/api/check":
                self.reply(app.check(request["mappings"]))
            elif self.path == "/api/clear":
                app.clear()
                self.reply({"cleared": True})
            elif self.path == "/api/remove":
                app.clear(request["model_id"])
                self.reply({"removed": True})
            else:
                self.reply({"error": "Not found"}, 404)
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
                    version, task = app.version, app.snapshot()
                self.wfile.write(f"data: {json.dumps(task, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()
                if task is None or task["status"] != "running":
                    return
        except (BrokenPipeError, ConnectionResetError):
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    app = App()
    server = Server(("127.0.0.1", args.port), app)

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    print(f"PT 子网络替换 Web：http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        server.server_close()
