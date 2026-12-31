import ast

from mujoco_sim.configs import MUJOCO_SIM_ROOT


def test_deployment_scripts_do_not_import_each_other():
    scripts = MUJOCO_SIM_ROOT / "scripts"
    entries = {path.stem for path in scripts.glob("*.py") if path.stem != "__init__"}
    for path in scripts.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or "", *(alias.name for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                assert entries.isdisjoint(name.split(".")), f"{path.name}:{node.lineno} imports {name}"
