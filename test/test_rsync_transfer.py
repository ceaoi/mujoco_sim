"""Rsync tests use local temporary destinations or a fake SSH transport."""

import copy
import json
import os
import shlex
import sys
import threading

import pytest

from mujoco_sim.tools.core import rsync_transfer as transfer
from mujoco_sim.tools.web import rsync_app as web


@pytest.fixture
def app(tmp_path):
    instance = web.App(tmp_path / "config.json")
    yield instance
    instance.close()


def sync_request(app, **fields):
    host = app.config["hosts"][0]
    return {
        "mode": "sync",
        "host_id": host["id"],
        "path_ids": [p["id"] for p in host["sync_paths"]],
        "dry_run": False,
        **fields,
    }


def join(app):
    app.thread.join(5)
    assert not app.thread.is_alive()
    return app.task


def test_initial_sync_paths_and_excludes():
    config = web.default_config()
    assert config["exclude_patterns"] == transfer.DEFAULT_EXCLUDES
    expected = {
        "l40": ["proj/abt_zg", "proj/velocity_zg", "proj/velocity_xg", "wl_locox"],
        "zb5090": ["proj/velocity_xg", "wl_locox"],
    }
    roots = {"l40": "/data/chensj/isaac_ws", "zb5090": "/home/chensj/proj/isaac_ws"}
    for host in config["hosts"]:
        paths = host["sync_paths"]
        assert [path["name"] for path in paths] == expected[host["target"]]
        for path in paths:
            assert path["local_path"] == str(web.PROJECT_ROOT / path["name"])
            assert path["remote_path"] == f"{roots[host['target']]}/{path['name']}"
    assert not (web.PROJECT_ROOT / "rsync_sync.sh").exists()
    assert not (web.PROJECT_ROOT / "rsync_l40.sh").exists()


def test_old_config_compatibility_and_empty_excludes(tmp_path):
    original = web.default_config()
    original.pop("exclude_patterns")
    for host in original["hosts"]:
        host.pop("sync_paths")
    path = tmp_path / "old.json"
    path.write_text(json.dumps(original))
    app = web.App(path)
    try:
        assert app.config["exclude_patterns"] == transfer.DEFAULT_EXCLUDES
        assert all(host["sync_paths"] == [] for host in app.config["hosts"])
        assert json.loads(path.read_text()) == original
        edited = copy.deepcopy(app.config)
        edited["exclude_patterns"] = []
        app.save(edited)
        assert web.App(path).config["exclude_patterns"] == []
        assert app.config["hosts"][0]["paths"] == original["hosts"][0]["paths"]
    finally:
        app.close()


def test_sync_config_crud_and_shared_excludes(app):
    draft = copy.deepcopy(app.config)
    draft["hosts"][0]["sync_paths"].append(
        {"id": "new-sync", "name": "new", "local_path": "/tmp/source", "remote_path": "/tmp/destination"}
    )
    draft["exclude_patterns"] = [".git", "*.pt", "folder with spaces/"]
    app.save(draft)
    assert web.App(app.config_path).config == draft
    draft["hosts"][0]["sync_paths"][-1]["name"] = "edited"
    app.save(draft)
    assert app.config["hosts"][0]["sync_paths"][-1]["name"] == "edited"
    draft["hosts"][0]["sync_paths"].pop()
    app.save(draft)
    assert app.config["exclude_patterns"] == draft["exclude_patterns"]


@pytest.mark.parametrize(
    "field,value", [("exclude_patterns", "*.pt"), ("exclude_patterns", ["a\nb"]), ("exclude_patterns", [""])]
)
def test_invalid_excludes(app, field, value):
    draft = copy.deepcopy(app.config)
    draft[field] = value
    with pytest.raises(ValueError):
        app.save(draft)


def test_command_handles_spaces_ports_and_file_vs_directory(tmp_path):
    source = tmp_path / "source folder"
    source.mkdir()
    path = {"local_path": str(source), "remote_path": "/remote folder/target"}
    host = {"target": "alice@host", "port": 2222}
    command = transfer.build_rsync_command(host, path, ["--not-an-option", "*.pt"], dry_run=True)
    assert command[-2:] == [str(source) + "/", "alice@host:/remote folder/target"]
    assert "--exclude=--not-an-option" in command
    assert shlex.split(command[command.index("-e") + 1]) == ["ssh", "-o", "BatchMode=yes", "-p", "2222"]
    assert "--dry-run" in command
    assert "--delete" not in command
    file = tmp_path / "source file"
    file.touch()
    path["local_path"] = str(file)
    assert transfer.build_rsync_command(host, path, [], dry_run=False)[-2] == str(file)


@pytest.mark.parametrize("dry_run", [False, True])
def test_real_local_rsync_excludes_overwrite_and_no_deletion(tmp_path, dry_run):
    source = tmp_path / "source folder"
    destination = tmp_path / "remote folder"
    source.mkdir()
    destination.mkdir()
    for ignored in [".git", "build", ".vscode", "__pycache__", "project.egg-info"]:
        (source / ignored).mkdir()
        (source / ignored / "ignored").write_text("excluded")
    (source / "payload.txt").write_text("new data")
    (source / "file with spaces.txt").write_text("spaces")
    (destination / "payload.txt").write_text("old")
    (destination / "extra.txt").write_text("keep")
    command = transfer.build_rsync_command(
        {"target": "unused", "port": None},
        {"local_path": str(source), "remote_path": str(destination)},
        transfer.DEFAULT_EXCLUDES,
        dry_run=dry_run,
    )
    # Only replace the destination operand; test the exact rsync options without SSH/network.
    command[-1] = str(destination)
    events = []
    transfer.run_rsync(command, events.append)
    assert (destination / "payload.txt").read_text() == ("old" if dry_run else "new data")
    assert (destination / "extra.txt").read_text() == "keep"
    assert not any(
        (destination / name).exists() for name in [".git", "build", ".vscode", "__pycache__", "project.egg-info"]
    )
    assert (destination / "file with spaces.txt").exists() is not dry_run
    assert not (destination / source.name).exists()
    assert any("log" in event for event in events)
    if not dry_run:
        assert any("percent" in event for event in events)


def test_real_local_file_sync(tmp_path):
    source = tmp_path / "source file"
    source.write_text("contents")
    destination = tmp_path / "target file"
    command = transfer.build_rsync_command(
        {"target": "unused", "port": None},
        {"local_path": str(source), "remote_path": str(destination)},
        [],
        dry_run=False,
    )
    command[-1] = str(destination)
    transfer.run_rsync(command, lambda fields: None)
    assert destination.read_text() == "contents"


def test_fake_ssh_receives_arguments_and_transfers(tmp_path, monkeypatch):
    source = tmp_path / "source folder"
    source.mkdir()
    (source / "payload").write_text("actual rsync protocol")
    destination = tmp_path / "remote folder"
    destination.mkdir()
    executable = tmp_path / "ssh"
    log = tmp_path / "ssh-args.json"
    executable.write_text(
        f"#!{sys.executable}\nimport sys,os,json\n"
        "open(os.environ['TEST_SSH_LOG'], 'w').write(json.dumps(sys.argv[1:]))\n"
        "position = sys.argv.index('rsync')\n"
        "os.execv('/usr/bin/rsync', sys.argv[position:])\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("TEST_SSH_LOG", str(log))
    command = transfer.build_rsync_command(
        {"target": "fake-host", "port": 2222},
        {"local_path": str(source), "remote_path": str(destination)},
        [],
        dry_run=False,
    )
    transfer.run_rsync(command, lambda fields: None)
    assert (destination / "payload").read_text() == "actual rsync protocol"
    args = json.loads(log.read_text())
    assert "fake-host" in args
    assert args[:4] == ["-o", "BatchMode=yes", "-p", "2222"]


def test_cr_progress_and_stderr_and_failure():
    events = []
    code = (
        "import sys; sys.stdout.write('file\\n  1.00K  25%  1MB/s\\r  4.00K 100% 1MB/s\\r'); "
        "sys.stdout.flush(); sys.stderr.write('denied\\n'); sys.exit(23)"
    )
    with pytest.raises(RuntimeError, match="23") as result:
        transfer.run_rsync([sys.executable, "-c", code], events.append)
    assert "denied" in str(result.value)
    assert [event["percent"] for event in events if "percent" in event] == [25, 100]


def test_cancellation_kills_process_group():
    ready = False

    def progress(event):
        nonlocal ready
        if "log" in event:
            ready = True
        if ready:
            raise InterruptedError("stop")

    code = (
        "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']); "
        "print('ready',flush=True); time.sleep(60)"
    )
    with pytest.raises(InterruptedError, match="stop"):
        transfer.run_rsync([sys.executable, "-c", code], progress)


def test_sync_order_subset_and_shared_excludes(app, monkeypatch):
    calls = []
    command = web.build_rsync_command

    def build(host, path, excludes, *, dry_run):
        calls.append((path["id"], excludes, dry_run))
        return command(host, path, excludes, dry_run=dry_run)

    monkeypatch.setattr(web, "build_rsync_command", build)
    monkeypatch.setattr(web, "run_rsync", lambda command, progress: progress({"log": "sent", "percent": 50}))
    host = app.config["hosts"][0]
    ids = [path["id"] for path in host["sync_paths"]]
    for current in app.config["hosts"]:
        selected = [path["id"] for path in current["sync_paths"]][::-1]
        app.start(sync_request(app, host_id=current["id"], path_ids=selected, dry_run=True))
        result = join(app)
        assert result["status"] == "completed"
        assert result["completed_paths"] == len(selected)
        assert all(item["status"] == "completed" for item in result["items"])
        assert all(excludes == app.config["exclude_patterns"] and dry_run is True for _, excludes, dry_run in calls)
    assert [id for id, _, _ in calls[: len(ids)]] == ids
    calls.clear()
    app.start(sync_request(app, path_ids=[ids[1]]))
    assert join(app)["path_count"] == 1
    assert calls[0][0] == ids[1]


def test_failure_stops_remaining_paths(app, monkeypatch):
    calls = []

    def run(command, progress):
        calls.append(command)
        if len(calls) == 2:
            raise RuntimeError("permission denied")

    monkeypatch.setattr(web, "run_rsync", run)
    app.start(sync_request(app))
    result = join(app)
    assert result["status"] == "failed"
    assert result["completed_paths"] == 1
    assert [item["status"] for item in result["items"]] == ["completed", "failed", "not_started", "not_started"]
    assert "permission denied" in result["error"]


@pytest.mark.parametrize(
    "fields", [{"path_ids": []}, {"path_ids": ["missing"]}, {"path_ids": "id"}, {"dry_run": "yes"}, {"mode": "unknown"}]
)
def test_bad_sync_request(app, fields):
    with pytest.raises(ValueError):
        app.start(sync_request(app, **fields))
    assert app.task is None


def test_task_snapshot_mutex_and_shutdown(app, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    observed = []

    def build(host, path, excludes, *, dry_run):
        observed.append((copy.deepcopy(host), copy.deepcopy(path), list(excludes)))
        return []

    def wait(command, progress):
        entered.set()
        assert release.wait(3)
        progress({})

    monkeypatch.setattr(web, "build_rsync_command", build)
    monkeypatch.setattr(web, "run_rsync", wait)
    request = sync_request(app)
    original = copy.deepcopy(app.config)
    app.start(request)
    assert entered.wait(2)
    with pytest.raises(RuntimeError):
        app.start(request)
    host = original["hosts"][0]
    with pytest.raises(RuntimeError):
        app.start({"host_id": host["id"], "path_id": host["paths"][0]["id"], "overwrite": False})
    app.save({"hosts": [], "exclude_patterns": []})
    app.cancel.set()
    release.set()
    app.close()
    assert app.task["status"] == "failed"
    assert observed[0][2] == original["exclude_patterns"]
    assert observed[0][1] == host["sync_paths"][0]


def test_rsync_log_cap(app, monkeypatch):
    def logs(command, progress):
        for index in range(2005):
            progress({"log": str(index)})

    monkeypatch.setattr(web, "run_rsync", logs)
    request = sync_request(app)
    request["path_ids"] = request["path_ids"][:1]
    app.start(request)
    result = join(app)
    assert len(result["logs"]) == 2000
    assert result["dropped_logs"] == 6  # Includes the path header.
    assert result["logs"][0] == "5"
