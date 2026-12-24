"""URDF web tests use temporary files and headless MuJoCo compilation."""

import copy
import http.client
import json
import os
import runpy
import sys
import threading
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlencode

import mujoco
import pytest

from mujoco_sim.tools.core import urdf2xml
from mujoco_sim.tools.web import urdf2xml_app as web


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "robot.urdf"
    path.write_text(
        """<robot name="test">
<link name="base_link">
<inertial><mass value="1"/><inertia ixx=".1" ixy="0" ixz="0" iyy=".1" iyz="0" izz=".1"/></inertial>
<visual><geometry><sphere radius=".1"/></geometry></visual>
<collision><geometry><sphere radius=".1"/></geometry></collision>
</link>
<link name="leg">
<inertial><mass value=".2"/><inertia ixx=".01" ixy="0" ixz="0" iyy=".01" iyz="0" izz=".01"/></inertial>
<visual><geometry><sphere radius=".05"/></geometry></visual>
<collision><geometry><sphere radius=".05"/></geometry></collision>
</link>
<joint name="hip" type="revolute"><parent link="base_link"/><child link="leg"/>
<origin xyz="0 0 -.2"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="50" velocity="5"/></joint>
</robot>""",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def app():
    instance = web.App()
    yield instance
    instance.close()


def request(source, **fields):
    return {**copy.deepcopy(web.DEFAULTS), "urdf_path": str(source), "base_body_name": "base_link", **fields}


def finish(app, options):
    app.start(options)
    app.thread.join(15)
    assert not app.thread.is_alive(), "conversion did not finish"
    return app.snapshot()


def test_options_and_no_persistence(source):
    form = request(
        source,
        fix_mesh_paths=False,
        keep_visuals=False,
        add_motor_actuators=False,
        motor_force_limit=25,
        keep_temp=True,
        allow_missing_meshes=True,
        package_roots=[str(source.parent)],
        package_map_items=[f"robot={source.parent}"],
    )
    options = web.conversion_options(form)
    assert options == {**form, "urdf_path": source, "output_path": source.with_suffix(".xml")}
    assert web.App().snapshot() is None
    assert web.DEFAULTS["urdf_path"] == web.DEFAULTS["base_body_name"] == web.DEFAULTS["output_path"] == ""
    assert web.DEFAULTS["package_roots"] == web.DEFAULTS["package_map_items"] == []


@pytest.mark.parametrize(
    "fields",
    [
        {"base_body_name": " "},
        {"urdf_path": ""},
        {"overwrite": "yes"},
        {"motor_force_limit": float("nan")},
        {"motor_force_limit": 0},
        {"package_roots": "directory"},
    ],
)
def test_invalid_form(source, fields):
    with pytest.raises(ValueError):
        web.conversion_options(request(source, **fields))


def test_output_and_sidecar_cannot_overwrite_input(source):
    with pytest.raises(ValueError, match="同一文件"):
        web.conversion_options(request(source, output_path=str(source)))
    sidecar_source = source.with_name("robot_resolved_mesh_paths.urdf")
    with pytest.raises(ValueError, match="中间 URDF"):
        web.conversion_options(request(sidecar_source, output_path=str(source.with_suffix(".xml")), keep_temp=True))


def test_directory_browser(tmp_path):
    (tmp_path / "nested").mkdir()
    (tmp_path / "robot.urdf").touch()
    (tmp_path / "other.URDF").touch()
    (tmp_path / "mesh.stl").touch()
    (tmp_path / "old.xml").touch()
    result = web.browse_directory(str(tmp_path), "urdf")
    assert result["parent"] == str(tmp_path.parent)
    assert [entry["name"] for entry in result["entries"]] == ["nested", "other.URDF", "robot.urdf"]
    assert [entry["name"] for entry in web.browse_directory(str(tmp_path), "directory")["entries"]] == ["nested"]
    with pytest.raises(FileNotFoundError):
        web.browse_directory(str(tmp_path / "missing"), "urdf")
    with pytest.raises(ValueError):
        web.browse_directory(str(tmp_path), "invalid")


@pytest.mark.parametrize("actuators", [True, False])
def test_real_conversion_and_sidecar(app, source, actuators):
    original = source.read_bytes()
    result = finish(app, request(source, add_motor_actuators=actuators, keep_temp=True))
    assert result["status"] == "completed", result
    output = source.with_suffix(".xml")
    model = mujoco.MjModel.from_xml_path(str(output))
    assert model.nq == 8
    assert model.nu == int(actuators)
    assert sum(model.body_mass) == pytest.approx(1.2)
    tree = ET.parse(output)
    assert tree.find("./worldbody/body[@name='base_link']/freejoint") is not None
    assert source.with_name("robot_resolved_mesh_paths.urdf").is_file()
    assert not list(source.parent.glob(".*.xml"))
    assert source.read_bytes() == original
    assert result["logs"]
    assert any("转换完成" in line for line in result["logs"])
    if actuators:
        assert tree.find("./actuator/motor").get("ctrlrange") == "-99 99"


@pytest.mark.parametrize("overwrite", [True, False])
def test_existing_output_and_failed_conversion_preserved(app, source, overwrite):
    destination = source.with_suffix(".xml")
    destination.write_bytes(b"existing")
    if overwrite:
        source.write_text("invalid XML")
    result = finish(app, request(source, overwrite=overwrite))
    assert result["status"] == "failed"
    assert destination.read_bytes() == b"existing"
    assert not list(source.parent.glob(".*.xml"))
    assert not list(source.parent.glob(".*_resolved_mesh_paths.urdf"))


def test_overwrite_success(app, source):
    output = source.with_suffix(".xml")
    output.write_bytes(b"old")
    result = finish(app, request(source, overwrite=True))
    assert result["status"] == "completed", result
    mujoco.MjModel.from_xml_path(str(output))


@pytest.mark.parametrize("case", ["missing_input", "wrong_base", "missing_mesh", "invalid_map"])
def test_conversion_errors_visible(app, source, case):
    options = request(source)
    if case == "missing_input":
        source.unlink()
    elif case == "wrong_base":
        options["base_body_name"] = "absent_base"
    elif case == "missing_mesh":
        source.write_text(source.read_text().replace('<sphere radius=".1"/>', '<mesh filename="missing.stl"/>'))
    else:
        options["package_map_items"] = ["invalid"]
    result = finish(app, options)
    assert result["status"] == "failed", result
    assert result["error"]
    assert not source.with_suffix(".xml").exists()


def test_log_retention_limit(app):
    app.task = {"status": "running"}
    for index in range(web.LOG_LIMIT + 5):
        app.log(str(index))
    result = app.snapshot()
    assert len(result["logs"]) == web.LOG_LIMIT
    assert result["dropped_logs"] == 5
    assert result["logs"][0] == "5"


def worker_crash(connection, options, work_dir):
    import time

    time.sleep(0.2)
    os._exit(7)


def worker_wait(connection, options, work_dir):
    import time

    (work_dir / "temporary.urdf").write_text("temporary")
    connection.send({"log": str(work_dir)})
    connection.send({"stage": "compiling"})
    time.sleep(60)


def test_worker_failure_and_parallel_rejection(app, source, monkeypatch):
    monkeypatch.setattr(web, "conversion_worker", worker_crash)
    app.start(request(source))
    with pytest.raises(RuntimeError, match="正在运行"):
        app.start(request(source))
    app.thread.join(5)
    assert app.snapshot()["status"] == "failed"
    assert "7" in app.snapshot()["error"]
    assert not list(source.parent.glob(".*.xml"))


def test_shutdown_cleans_worker_and_temp_files(app, source, monkeypatch):
    monkeypatch.setattr(web, "conversion_worker", worker_wait)
    app.start(request(source))
    with app.condition:
        assert app.condition.wait_for(lambda: app.task["stage"] == "compiling", timeout=5)
    app.close()
    result = app.snapshot()
    assert result["status"] == "failed"
    assert "中止" in result["error"]
    assert not Path(result["logs"][0]).exists()
    assert not list(source.parent.glob(".*.xml"))


def test_publication_race_preserves_other_file(app, source, monkeypatch):
    original = web.os.link

    def race(stage, destination):
        destination.write_bytes(b"racing file")
        return original(stage, destination)

    monkeypatch.setattr(web.os, "link", race)
    result = finish(app, request(source))
    assert result["status"] == "failed"
    assert source.with_suffix(".xml").read_bytes() == b"racing file"


def test_converter_has_no_command_line_entry():
    namespace = runpy.run_path(urdf2xml.__file__, run_name="__main__")
    assert "main" not in namespace
    assert "argparse" not in namespace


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


def http_request(server, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    connection.request(
        method,
        path,
        body=json.dumps(body) if body is not None else None,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    response = connection.getresponse()
    content = response.read()
    connection.close()
    return response.status, content


def test_http_defaults_browse_idle_and_security(app, tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("idle must not launch conversion")

    monkeypatch.setattr(app.context, "Process", unexpected)
    with serving(app) as server:
        assert http_request(server, "GET", "/")[0] == 200
        defaults = json.loads(http_request(server, "GET", "/api/defaults")[1])
        assert defaults["form"] == web.DEFAULTS
        assert http_request(server, "GET", "/api/task") == (200, b"null")
        assert http_request(server, "GET", "/api/browse?" + urlencode({"path": str(tmp_path)}))[0] == 200
        assert http_request(server, "GET", "/api/browse?path=/does-not-exist")[0] == 400
        assert http_request(server, "GET", "/", headers={"Host": "evil.test"})[0] == 403
        assert http_request(server, "POST", "/api/task", {}, {"Origin": "http://evil.test"})[0] == 403
        assert http_request(server, "POST", "/api/task", {}, {"Content-Type": "text/plain"})[0] == 400
    assert app.thread is None


def test_http_task_progress_refresh_and_defaults(app, source):
    with serving(app) as server:
        status, body = http_request(server, "POST", "/api/task", request(source))
        assert status == 202, body
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=15)
        connection.request("GET", "/api/events")
        response = connection.getresponse()
        content = response.read().decode()
        connection.close()
        assert '"status": "completed"' in content, content
        assert '"logs": [' in content
        app.thread.join(5)
        result = json.loads(http_request(server, "GET", "/api/task")[1])
        assert result["status"] == "completed"
        assert json.loads(http_request(server, "GET", "/api/defaults")[1])["form"]["urdf_path"] == ""


def test_web_entry_help(monkeypatch, capsys):
    entry = web.PROJECT_ROOT / "mujoco_sim/tools/urdf2xml_web.py"
    monkeypatch.setattr(sys, "argv", [str(entry), "--help"])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(entry), run_name="__main__")
    assert result.value.code == 0
    assert "--port" in capsys.readouterr().out


def test_progress_callback_and_mesh_paths(app, source, tmp_path):
    package = tmp_path / "custom_package"
    meshes = package / "meshes"
    meshes.mkdir(parents=True)
    mesh = meshes / "base.obj"
    mesh.write_text("v 0 0 0\nv .1 0 0\nv 0 .1 0\nv 0 0 .1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
    source.write_text(
        source.read_text().replace('<sphere radius=".1"/>', '<mesh filename="package://robot_meshes/meshes/base.obj"/>')
    )
    destination = tmp_path / "exports" / "robot.xml"
    options = web.conversion_options(
        request(
            source,
            output_path=str(destination),
            package_roots=[str(tmp_path)],
            package_map_items=[f"robot_meshes={package}"],
        )
    )
    stages = []
    urdf2xml.convert_urdf_to_mjcf(**options, progress=stages.append)
    assert stages == ["resolving_meshes", "compiling", "postprocessing", "validating"]
    result = ET.parse(destination).find("./asset/mesh")
    assert result is not None
    stored = Path(result.get("file"))
    assert not stored.is_absolute()
    assert (destination.parent / stored).resolve() == mesh.resolve()
    mujoco.MjModel.from_xml_path(str(destination))

    published = destination.with_name("published.xml")
    result = finish(app, request(source, output_path=str(published), package_map_items=[f"robot_meshes={package}"]))
    assert result["status"] == "completed", result
    stored = Path(ET.parse(published).find("./asset/mesh").get("file"))
    assert not stored.is_absolute()
    assert (published.parent / stored).resolve() == mesh.resolve()
    mujoco.MjModel.from_xml_path(str(published))
