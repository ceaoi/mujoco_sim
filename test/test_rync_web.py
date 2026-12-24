"""Tests use temporary configuration, fake transports, and a loopback HTTP server."""

import copy
import http.client
import json
import subprocess
import sys
import threading
from contextlib import contextmanager

import pytest

from mujoco_sim.tools.core import remote_file_sync as sync
from mujoco_sim.tools.core.remote_file_sync import RemoteFileSyncConfig
from mujoco_sim.tools.web import rsync_app as web


@pytest.fixture
def app(tmp_path):
    instance = web.App(tmp_path / "config.json")
    yield instance
    instance.close()


def request_for(app, overwrite=False):
    host = app.config["hosts"][0]
    return {"host_id": host["id"], "path_id": host["paths"][0]["id"], "overwrite": overwrite}


def test_config_initializes_from_repository_json_and_roundtrips(app):
    defaults = web.default_config()
    host = app.config["hosts"][0]
    config = web.sync_config(host, host["paths"][0])
    assert app.config == defaults
    assert config.remote_url == "sftp://l40/data/chensj/isaac_ws/logs/rsl_rl/zg_teacher"
    draft = copy.deepcopy(app.config)
    draft["hosts"][0]["name"] = "编辑后的主机"
    other = copy.deepcopy(draft["hosts"][0])
    other["id"] = "other"
    for index, path in enumerate(other["paths"]):
        path["id"] = f"other-path-{index}"
    for index, path in enumerate(other["sync_paths"]):
        path["id"] = f"other-sync-{index}"
    draft["hosts"].append(other)
    app.save(draft)
    assert web.App(app.config_path).config == draft
    draft["hosts"][0]["paths"] = []
    app.save(draft)
    draft["hosts"].pop()
    app.save(draft)
    app.save({"hosts": []})
    assert web.App(app.config_path).config == web.normalize_config({"hosts": []})


def test_invalid_config_is_not_reset(app):
    app.config_path.write_text("broken", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        web.App(app.config_path)
    assert app.config_path.read_text() == "broken"


def test_failed_save_preserves_old_config(app, monkeypatch):
    original = app.config_path.read_bytes()
    draft = copy.deepcopy(app.config)
    draft["hosts"][0]["name"] = "changed"

    def fail(*args):
        raise OSError("disk failure")

    monkeypatch.setattr(web.os, "replace", fail)
    with pytest.raises(OSError, match="disk failure"):
        app.save(draft)
    assert app.config_path.read_bytes() == original
    assert app.config != draft
    assert not list(app.config_path.parent.glob("*.tmp"))


@pytest.mark.parametrize("target", ["-oProxyCommand=bad", "host;echo", "host\nnext"])
def test_target_rejects_options_and_commands(app, target):
    draft = copy.deepcopy(app.config)
    draft["hosts"][0]["target"] = target
    with pytest.raises(ValueError):
        app.save(draft)


@pytest.mark.parametrize("result", [True, False, "error"])
def test_worker_terminal_states(app, monkeypatch, result):
    def pull(config, *, overwrite, progress):
        assert overwrite is True
        progress({"stage": "downloading", "downloaded": 8, "total": 8})
        if result == "error":
            raise OSError("permission denied")
        return result

    monkeypatch.setattr(web, "sync_latest_remote_file", pull)
    app.start(request_for(app, True))
    app.thread.join(timeout=2)
    assert not app.thread.is_alive()
    assert app.task["status"] == {True: "completed", False: "skipped", "error": "failed"}[result]
    if result == "error":
        assert app.task["error"] == "permission denied"


def test_single_task_snapshot_and_shutdown(app, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    observed = []

    def pull(config, *, overwrite, progress):
        observed.append(config)
        entered.set()
        assert release.wait(2)
        progress({"stage": "downloading"})

    monkeypatch.setattr(web, "sync_latest_remote_file", pull)
    request = request_for(app)
    host = app.config["hosts"][0]
    expected = web.sync_config(host, host["paths"][0])
    app.start(request)
    assert entered.wait(2)
    with pytest.raises(RuntimeError, match="正在运行"):
        app.start(request)
    app.save({"hosts": []})
    assert observed[0] == expected
    app.cancel.set()
    release.set()
    app.close()
    assert app.task["status"] == "failed"
    assert "中止" in app.task["error"]


@pytest.fixture
def remote_file(tmp_path, monkeypatch):
    entries = [
        [sync.RemoteEntry("run", "/logs/run", 1)],
        [sync.RemoteEntry("model_1.pt", "/logs/run/model_1.pt", 2, 4)],
    ]
    monkeypatch.setattr(sync, "_list_remote_entries", lambda *args, **kwargs: entries.pop(0))
    return tmp_path / "model_1.pt"


@pytest.mark.parametrize("overwrite", [False, True])
def test_existing_file_skip_or_replace(remote_file, monkeypatch, overwrite):
    remote_file.write_bytes(b"old")
    events = []
    calls = []

    def get(location, remote_path, local_path, *, on_wait):
        calls.append(remote_path)
        local_path.write_bytes(b"new!")
        on_wait()

    monkeypatch.setattr(sync, "_run_sftp_get", get)
    copied = sync.sync_latest_remote_file(
        RemoteFileSyncConfig(remote_url="sftp://host/logs", local_dir=remote_file.parent),
        overwrite=overwrite,
        progress=events.append,
    )
    assert copied is overwrite
    assert remote_file.read_bytes() == (b"new!" if overwrite else b"old")
    assert bool(calls) is overwrite
    assert events[-1]["stage"] == ("completed" if overwrite else "skipped")
    assert list(remote_file.parent.iterdir()) == [remote_file]
    if overwrite:
        progress = next(e for e in events if e["stage"] == "downloading")
        assert progress["downloaded"] == progress["total"] == 4
        assert events[-1]["percent"] == 100


def test_failed_overwrite_preserves_destination(remote_file, monkeypatch):
    remote_file.write_bytes(b"old")

    def fail(location, remote_path, local_path, *, on_wait):
        local_path.write_bytes(b"partial")
        raise sync.RemoteFileSyncError("transfer failed")

    monkeypatch.setattr(sync, "_run_sftp_get", fail)
    with pytest.raises(sync.RemoteFileSyncError, match="transfer failed"):
        sync.sync_latest_remote_file(
            RemoteFileSyncConfig(remote_url="sftp://host/logs", local_dir=remote_file.parent), overwrite=True
        )
    assert remote_file.read_bytes() == b"old"
    assert list(remote_file.parent.iterdir()) == [remote_file]


def test_progress_download_preserves_racing_file(remote_file, monkeypatch):
    def get(location, remote_path, local_path, *, on_wait):
        local_path.write_bytes(b"new!")
        remote_file.write_bytes(b"racing")

    monkeypatch.setattr(sync, "_run_sftp_get", get)
    assert not sync.sync_latest_remote_file(
        RemoteFileSyncConfig(remote_url="sftp://host/logs", local_dir=remote_file.parent), progress=lambda e: None
    )
    assert remote_file.read_bytes() == b"racing"
    assert list(remote_file.parent.iterdir()) == [remote_file]


def test_empty_file_progress(tmp_path, monkeypatch):
    events = []

    def get(location, remote_path, local_path, *, on_wait):
        on_wait()

    monkeypatch.setattr(sync, "_run_sftp_get", get)
    assert sync._download_with_progress(
        sync.SftpLocation("host", "/"),
        sync.RemoteEntry("empty", "/empty", 1),
        tmp_path / "empty",
        overwrite=False,
        progress=events.append,
    )
    assert events[0]["total"] == 0
    assert (tmp_path / "empty").read_bytes() == b""


def test_process_drains_output_and_reports_progress():
    ticks = []
    result = sync._run_process(
        [sys.executable, "-c", "import time; print('x'*100000); time.sleep(.3)"], on_wait=lambda: ticks.append(1)
    )
    assert result.returncode == 0
    assert len(result.stdout) == 100001
    assert len(ticks) >= 2


def test_process_cancellation_reaps_child(monkeypatch):
    processes = []
    original = subprocess.Popen

    def popen(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)
        return process

    def cancel():
        raise InterruptedError("cancel")

    monkeypatch.setattr(sync.subprocess, "Popen", popen)
    with pytest.raises(InterruptedError):
        sync._run_process([sys.executable, "-c", "import time; time.sleep(60)"], on_wait=cancel)
    assert processes[0].poll() is not None


def test_cancellation_stops_descendant_processes():
    ticks = []

    def cancel():
        ticks.append(1)
        if len(ticks) > 1:
            raise InterruptedError("cancel process group")

    command = (
        "import subprocess,sys,time; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "time.sleep(30)"
    )
    with pytest.raises(InterruptedError, match="process group"):
        sync._run_process([sys.executable, "-c", command], on_wait=cancel)


@contextmanager
def serving(app):
    server = web.Server(("127.0.0.1", 0), app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def http_request(server, method, route, data=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    merged = {"Content-Type": "application/json", **(headers or {})}
    conn.request(method, route, body=json.dumps(data) if data is not None else None, headers=merged)
    response = conn.getresponse()
    body = response.read()
    conn.close()
    return response.status, body


def test_http_idle_config_and_origin(app, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("idle must not launch SSH")

    monkeypatch.setattr(sync.subprocess, "Popen", unexpected)
    with serving(app) as server:
        assert http_request(server, "GET", "/")[0] == 200
        assert http_request(server, "GET", "/api/task") == (200, b"null")
        assert json.loads(http_request(server, "GET", "/api/config")[1]) == app.config
        assert http_request(server, "POST", "/api/config", {"hosts": []})[0] == 200
        assert http_request(server, "POST", "/api/config", {"hosts": []}, {"Origin": "http://evil.test"})[0] == 403
        assert http_request(server, "GET", "/", headers={"Host": "evil.test"})[0] == 403
        assert http_request(server, "POST", "/api/config", {}, {"Content-Type": "text/plain"})[0] == 400
    assert app.thread is None


def test_http_task_sse_refresh_and_failure(app, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def pull(config, *, overwrite, progress):
        entered.set()
        assert release.wait(3)
        progress({"stage": "downloading", "downloaded": 4, "total": 4})
        return True

    monkeypatch.setattr(web, "sync_latest_remote_file", pull)
    with serving(app) as server:
        assert http_request(server, "POST", "/api/task", request_for(app))[0] == 202
        assert entered.wait(2)
        assert http_request(server, "POST", "/api/task", request_for(app))[0] == 409
        assert json.loads(http_request(server, "GET", "/api/task")[1])["status"] == "running"
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        conn.request("GET", "/api/events")
        response = conn.getresponse()
        first = json.loads(response.readline().decode().removeprefix("data: "))
        assert first["status"] == "running"
        release.set()
        app.thread.join(2)
        remaining = response.read().decode()
        assert '"status": "completed"' in remaining
        conn.close()
        assert json.loads(http_request(server, "GET", "/api/task")[1])["status"] == "completed"
        assert http_request(server, "POST", "/api/task", {"host_id": "missing"})[0] == 400


def test_full_pull_with_fake_openssh_processes(tmp_path, monkeypatch):
    """Exercise actual subprocesses, scan metadata, SFTP stdin, and atomic publication."""
    tools = tmp_path / "bin"
    tools.mkdir()
    ssh = tools / "ssh"
    ssh.write_text(
        f"#!{sys.executable}\nimport subprocess, sys, shlex\n"
        "result = subprocess.run(shlex.split(sys.argv[-1]))\n"
        "sys.exit(result.returncode)\n"
    )
    sftp = tools / "sftp"
    sftp.write_text(
        f"#!{sys.executable}\nimport sys, shlex, shutil, time\n"
        "parts = shlex.split(sys.stdin.readline())\n"
        "assert parts[0] == 'get'\ntime.sleep(.3)\n"
        "shutil.copyfile(parts[1], parts[2])\n"
    )
    ssh.chmod(0o755)
    sftp.chmod(0o755)
    monkeypatch.setenv("PATH", str(tools) + ":" + str(web.Path(sys.executable).parent))
    remote = tmp_path / "remote logs"
    run = remote / "run 1"
    run.mkdir(parents=True)
    source = run / "model_1.pt"
    source.write_bytes(b"checkpoint" * 1000)
    destination = tmp_path / "local models"
    destination.mkdir()
    app = web.App(tmp_path / "web.json")
    try:
        config = copy.deepcopy(app.config)
        config["hosts"][0]["target"] = "fake-host"
        config["hosts"][0]["paths"][0].update(remote_dir=str(remote), local_dir=str(destination))
        app.save(config)
        app.start(request_for(app))
        app.thread.join(5)
        assert app.task["status"] == "completed", app.task
        assert app.task["percent"] == 100
        assert app.task["total"] == source.stat().st_size
        assert (destination / source.name).read_bytes() == source.read_bytes()
        assert not list(destination.glob("*.part"))
        app.start(request_for(app))
        app.thread.join(5)
        assert app.task["status"] == "skipped"
    finally:
        app.close()


def test_repository_json_contains_all_original_paths():
    assert web.DEFAULT_CONFIG == web.PROJECT_ROOT / "mujoco_sim/configs/rsync_web.json"
    config = web.default_config()
    web.validate_config(config)
    hosts = {host["target"]: host for host in config["hosts"]}
    assert set(hosts) == {"l40", "zb5090"}
    expected_names = {
        "l40": {"zg_teacher"},
        "zb5090": {"zg_teacher", "zg_student", "xg_teacher", "xg_student", "gyrate_base", "gyrate_upright"},
    }
    remote_roots = {"l40": "/data/chensj/isaac_ws", "zb5090": "/home/chensj/proj/isaac_ws"}
    for target, names in expected_names.items():
        paths = hosts[target]["paths"]
        assert names <= {path["name"] for path in paths}
        for path in paths:
            assert path["remote_dir"] == f"{remote_roots[target]}/logs/rsl_rl/{path['name']}"
            assert path["local_dir"] == str(web.PROJECT_ROOT / f"logs/rsl_rl/{path['name']}/100_model")
            assert isinstance(path["file_pattern"], str) and path["file_pattern"]


def test_missing_repository_json_is_reported_without_fallback(tmp_path, monkeypatch):
    missing = tmp_path / "missing-default.json"
    monkeypatch.setattr(web, "DEFAULT_CONFIG", missing)
    with pytest.raises(FileNotFoundError):
        web.App(tmp_path / "new-config.json")
    assert not missing.exists()
    assert not (tmp_path / "new-config.json").exists()


def test_web_script_entry_point_help(monkeypatch, capsys):
    import runpy

    entry = web.PROJECT_ROOT / "mujoco_sim/tools/rsync_web.py"
    monkeypatch.setattr(sys, "argv", [str(entry), "--help"])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(entry), run_name="__main__")
    assert result.value.code == 0
    assert "--config" in capsys.readouterr().out
    assert not web.Path(web.__file__).with_name("pull_file.py").exists()


def test_http_sync_progress_and_mutex(app, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []

    def stream(command, progress):
        calls.append(command)
        progress({"log": "sending files", "percent": 25, "progress_text": "1.00K 25%"})
        entered.set()
        assert release.wait(3)
        progress({"log": "sent", "percent": 100, "progress_text": "4.00K 100%"})

    monkeypatch.setattr(web, "run_rsync", stream)
    host = app.config["hosts"][0]
    request = {
        "mode": "sync",
        "host_id": host["id"],
        "path_ids": [path["id"] for path in host["sync_paths"][:2]],
        "dry_run": True,
    }
    with serving(app) as server:
        try:
            assert http_request(server, "POST", "/api/task", request)[0] == 202
            assert entered.wait(2)
            assert http_request(server, "POST", "/api/task", request_for(app))[0] == 409
            current = json.loads(http_request(server, "GET", "/api/task")[1])
            assert current["mode"] == "sync"
            assert current["dry_run"] is True
            assert current["percent"] == 25
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            connection.request("GET", "/api/events")
            response = connection.getresponse()
            first = json.loads(response.readline().decode().removeprefix("data: "))
            assert first["status"] == "running"
            release.set()
            remaining = response.read().decode()
            assert '"status": "completed"' in remaining
            connection.close()
            app.thread.join(3)
            assert app.task["completed_paths"] == 2
            assert len(calls) == 2
            assert all("--dry-run" in command for command in calls)
            assert all(item["status"] == "completed" for item in app.task["items"])
            assert "sending files" in app.task["logs"]
        finally:
            release.set()
