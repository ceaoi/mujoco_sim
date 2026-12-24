"""Exercise cached model snapshots, background tasks, and the loopback web API."""

import copy
import http.client
import json
import runpy
import sys
import threading
from contextlib import contextmanager
from urllib.parse import urlencode

import pytest
import torch

from mujoco_sim.tools.web import pt_model_app as web


@pytest.fixture
def paths(tmp_path):
    result = []
    for index in range(3):
        path = tmp_path / f"model_{index}.pt"
        state = {
            "mlp.0.weight": torch.full((3, 2), float(index)),
            "mlp.0.bias": torch.zeros(3),
            "mlp.2.weight": torch.full((1, 3), float(index)),
            "mlp.2.bias": torch.zeros(1),
        }
        torch.save(
            {
                "actor_state_dict": state,
                "critic_state_dict": copy.deepcopy(state),
                "iter": 11,
                "optimizer_state_dict": {"state": {0: {"step": 5}}, "param_groups": []},
            },
            path,
        )
        result.append(path)
    return result


@pytest.fixture
def app():
    instance = web.App()
    yield instance
    instance.close()


def wait(app):
    app.thread.join(5)
    assert not app.thread.is_alive()
    return app.snapshot()


def load(app, path, role):
    app.start({"action": "load", "role": role, "path": str(path)})
    result = wait(app)
    assert result["status"] == "completed", result
    return result["result"]["model_id"]


def mappings(source):
    return [{"target_prefix": "mlp", "source_id": source, "source_prefix": "mlp"}]


def test_cached_snapshots_default_output_and_reset(app, paths):
    main = load(app, paths[0], "main")
    source = load(app, paths[1], "source")
    paths[1].write_bytes(b"file changed after load")
    assert app.check(mappings(source))[0]["compatible"]
    app.start({"action": "export", "mappings": mappings(source), "output_path": "", "overwrite": False})
    result = wait(app)
    assert result["status"] == "completed", result
    expected = paths[0].with_name("model_0_reloaded.pt")
    assert result["result"]["output_path"] == str(expected)
    merged = torch.load(expected, weights_only=True)
    assert torch.equal(merged["actor_state_dict"]["mlp.0.weight"], torch.ones(3, 2))
    assert merged["optimizer_state_dict"]["state"] == {}
    assert set(app.models) == {main, source}
    app.clear(source)
    assert len(app.models) == 1
    app.clear()
    assert app.models == {} and app.main_id is None and app.task is None


def test_failed_load_preserves_main_and_replacement_releases_previous(app, paths, tmp_path):
    original = load(app, paths[0], "main")
    app.start({"action": "load", "role": "main", "path": str(tmp_path / "missing.pt")})
    assert wait(app)["status"] == "failed"
    assert app.main_id == original
    current = load(app, paths[2], "main")
    assert app.main_id == current and original not in app.models


def test_mutex_clear_and_cooperative_shutdown(app, paths, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    real = web.load_model

    def blocked(path):
        entered.set()
        assert release.wait(3)
        return real(path)

    monkeypatch.setattr(web, "load_model", blocked)
    request = {"action": "load", "role": "main", "path": str(paths[0])}
    app.start(request)
    assert entered.wait(2)
    try:
        with pytest.raises(RuntimeError):
            app.start(request)
        with pytest.raises(RuntimeError):
            app.clear()
        with pytest.raises(RuntimeError):
            app.check([])
        app.cancel.set()
    finally:
        release.set()
    assert wait(app)["status"] == "failed"
    assert not app.models


def test_directory_browser_filter_and_errors(tmp_path):
    (tmp_path / "folder").mkdir()
    (tmp_path / "model.PT").touch()
    (tmp_path / "not.xml").touch()
    assert [item["name"] for item in web.browse_directory(str(tmp_path), "pt")["entries"]] == ["folder", "model.PT"]
    assert [item["name"] for item in web.browse_directory(str(tmp_path), "directory")["entries"]] == ["folder"]
    with pytest.raises(ValueError):
        web.browse_directory(str(tmp_path), "unknown")
    with pytest.raises(FileNotFoundError):
        web.browse_directory(str(tmp_path / "missing"), "pt")


def test_entry_help_from_another_directory(tmp_path, monkeypatch, capsys):
    entry = web.PROJECT_ROOT / "mujoco_sim/tools/pt_model_web.py"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(entry), "--help"])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(entry), run_name="__main__")
    assert result.value.code == 0
    assert "--port" in capsys.readouterr().out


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


def http_request(server, method, path, data=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    conn.request(
        method,
        path,
        body=json.dumps(data) if data is not None else None,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    response = conn.getresponse()
    content = response.read()
    conn.close()
    return response.status, content


def http_task(server, app, data):
    status, content = http_request(server, "POST", "/api/task", data)
    assert status == 202, content
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    conn.request("GET", "/api/events")
    response = conn.getresponse()
    stream = response.read().decode()
    conn.close()
    app.thread.join(5)
    assert '"status": "completed"' in stream, stream
    return json.loads(http_request(server, "GET", "/api/task")[1])


def test_http_load_check_export_refresh_and_clear(app, paths, tmp_path):
    with serving(app) as server:
        assert http_request(server, "GET", "/")[0] == 200
        assert json.loads(http_request(server, "GET", "/api/state")[1])["models"] == []
        http_task(server, app, {"action": "load", "role": "main", "path": str(paths[0])})
        result = http_task(server, app, {"action": "load", "role": "source", "path": str(paths[1])})
        source = result["result"]["model_id"]
        mapping = mappings(source)
        assert json.loads(http_request(server, "POST", "/api/check", {"mappings": mapping})[1])[0]["compatible"]
        output = tmp_path / "output.pt"
        result = http_task(
            server, app, {"action": "export", "mappings": mapping, "output_path": str(output), "overwrite": False}
        )
        assert result["result"]["output_path"] == str(output)
        state = json.loads(http_request(server, "GET", "/api/state")[1])
        assert len(state["models"]) == 2 and state["task"]["status"] == "completed"
        assert http_request(server, "POST", "/api/remove", {"model_id": source})[0] == 200
        assert http_request(server, "POST", "/api/check", {"mappings": mapping})[0] == 400
        assert http_request(server, "POST", "/api/clear", {})[0] == 200
        assert not json.loads(http_request(server, "GET", "/api/state")[1])["models"]


def test_http_idle_browse_invalid_input_and_security(app, tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("idle must not read checkpoints")

    monkeypatch.setattr(web, "load_model", unexpected)
    with serving(app) as server:
        assert http_request(server, "GET", "/api/state")[0] == 200
        assert http_request(server, "GET", "/api/task") == (200, b"null")
        assert http_request(server, "GET", "/api/browse?" + urlencode({"path": str(tmp_path)}))[0] == 200
        assert http_request(server, "GET", "/api/browse?path=/does-not-exist")[0] == 400
        assert http_request(server, "GET", "/", headers={"Host": "evil.test"})[0] == 403
        assert http_request(server, "POST", "/api/task", {}, {"Origin": "http://evil.test"})[0] == 403
        assert http_request(server, "POST", "/api/task", {}, {"Content-Type": "text/plain"})[0] == 400
        assert http_request(server, "POST", "/api/task", {"action": "load", "role": "main", "path": ""})[0] == 400
        assert http_request(server, "POST", "/api/task", {"action": "unknown"})[0] == 400
        assert http_request(server, "GET", "/missing")[0] == 404
    assert app.thread is None
