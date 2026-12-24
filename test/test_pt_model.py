"""Checkpoint transplantation tests use synthetic models and optional real examples."""

import copy
import pickle
from collections import OrderedDict
from pathlib import Path

import pytest
import torch
from torch import nn

from mujoco_sim.tools.core import pt_model as core


def checkpoint(seed=1):
    torch.manual_seed(seed)
    actor = nn.Module()
    actor.mlp = nn.Module()
    actor.mlp.mlp1 = nn.Sequential(nn.Linear(5, 8), nn.ELU(), nn.Linear(8, 4), nn.ELU(), nn.Linear(4, 2))
    actor.mlp.mlp2 = nn.Sequential(nn.Linear(3, 8), nn.ELU(), nn.Linear(8, 4), nn.ELU(), nn.Linear(4, 2))
    actor.register_buffer("distribution_std", torch.ones(2))
    actor.mlp.mlp1.register_buffer("running_count", torch.tensor(3))
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.001)
    sum(parameter.sum() for parameter in actor.parameters()).backward()
    optimizer.step()
    return {
        "actor_state_dict": actor.state_dict(),
        "critic_state_dict": nn.Sequential(nn.Linear(6, 1)).state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iter": 42,
        "infos": {"nested": ["keep", 8]},
        "rnd_optimizer_state_dict": {"state": {1: {"step": torch.tensor(9)}}, "param_groups": []},
    }, actor


@pytest.fixture
def models(tmp_path):
    loaded = []
    for index in range(3):
        value, actor = checkpoint(index)
        path = tmp_path / f"model_{index}.pt"
        torch.save(value, path)
        loaded.append(core.load_model(path))
    return loaded


def mapping(target="mlp.mlp1", source="source1", prefix="mlp.mlp1"):
    return {"target_prefix": target, "source_id": source, "source_prefix": prefix}


def test_inspection_and_numeric_layer_order(models):
    main = models[0]
    networks = main.summary["actor"]["networks"]
    assert [item["prefix"] for item in networks] == ["mlp.mlp1", "mlp.mlp2"]
    assert networks[0]["dimensions"] == [5, 8, 4, 2]
    assert networks[0]["label"] == "MLP 8×4"
    assert networks[1]["dimensions"] == [3, 8, 4, 2]
    assert main.summary["actor"]["other"][0]["name"] == "distribution_std"
    assert main.summary["critic"] is not None
    state = OrderedDict(
        [("mlp.10.weight", torch.ones(2, 4)), ("mlp.2.weight", torch.ones(4, 8)), ("mlp.0.weight", torch.ones(8, 3))]
    )
    assert core.describe_state(state)["networks"][0]["dimensions"] == [3, 8, 4, 2]
    assert core.describe_state({"conv.weight": torch.ones(4, 3, 3, 3)})["networks"] == []


def test_compatibility_shapes_dtype_and_keys(models):
    main, source, _ = models
    assert core.compatibility(main, "mlp.mlp1", source, "mlp.mlp1")["compatible"]
    result = core.compatibility(main, "mlp.mlp1", source, "mlp.mlp2")
    assert not result["compatible"]
    assert any("形状" in difference for difference in result["differences"])
    del source.checkpoint["actor_state_dict"]["mlp.mlp1.0.bias"]
    source.checkpoint["actor_state_dict"]["mlp.mlp1.extra"] = torch.ones(1)
    source.checkpoint["actor_state_dict"]["mlp.mlp1.2.bias"] = torch.ones(4, dtype=torch.float64)
    differences = core.compatibility(main, "mlp.mlp1", source, "mlp.mlp1")["differences"]
    assert any("缺少" in difference for difference in differences)
    assert any("多余" in difference for difference in differences)
    assert any("dtype" in difference for difference in differences)


def test_multi_source_export_preserves_state_and_resets_optimizer(models, tmp_path):
    main, source1, source2 = models
    originals = [copy.deepcopy(model.checkpoint) for model in models]
    inputs = [model.path.read_bytes() for model in models]
    output = tmp_path / "merged.pt"
    stages = []
    maps = [mapping(), mapping("mlp.mlp2", "source2", "mlp.mlp2")]
    result = core.export_model(main, {"source1": source1, "source2": source2}, maps, output, progress=stages.append)
    merged = torch.load(output, weights_only=True)
    for suffix, value in core.network_state(source1, "mlp.mlp1").items():
        assert torch.equal(merged["actor_state_dict"]["mlp.mlp1." + suffix], value)
    for suffix, value in core.network_state(source2, "mlp.mlp2").items():
        assert torch.equal(merged["actor_state_dict"]["mlp.mlp2." + suffix], value)
    for name in ("critic_state_dict", "iter", "infos", "rnd_optimizer_state_dict"):
        assert core.same_value(merged[name], main.checkpoint[name])
    assert torch.equal(
        merged["actor_state_dict"]["distribution_std"], main.checkpoint["actor_state_dict"]["distribution_std"]
    )
    assert merged["optimizer_state_dict"]["state"] == {}
    assert core.same_value(
        merged["optimizer_state_dict"]["param_groups"], main.checkpoint["optimizer_state_dict"]["param_groups"]
    )
    _, actor = checkpoint()
    optimizer = torch.optim.Adam(actor.parameters())
    optimizer.load_state_dict(merged["optimizer_state_dict"])
    actor.load_state_dict(merged["actor_state_dict"], strict=True)
    assert not optimizer.state
    sum(parameter.sum() for parameter in actor.parameters()).backward()
    optimizer.step()
    assert optimizer.state
    assert result["optimizer_reset"] and result["tensor_count"] == 13
    assert stages == ["checking", "replacing", "saving", "validating", "publishing"]
    for index, model in enumerate(models):
        assert core.same_value(model.checkpoint, originals[index])
        assert model.path.read_bytes() == inputs[index]
    # A subsequent export starts from the original snapshot, not the prior merged result.
    second = tmp_path / "second.pt"
    core.export_model(main, {"source1": source1}, [mapping()], second)
    saved = torch.load(second, weights_only=True)
    assert all(
        torch.equal(saved["actor_state_dict"]["mlp.mlp2." + key], value)
        for key, value in core.network_state(main, "mlp.mlp2").items()
    )


@pytest.mark.parametrize("maps", [[], [mapping(), mapping()], [mapping(prefix="mlp.mlp2")]])
def test_invalid_mappings_write_nothing(models, tmp_path, maps):
    output = tmp_path / "invalid.pt"
    with pytest.raises(ValueError):
        core.export_model(models[0], {"source1": models[1]}, maps, output)
    assert not output.exists()
    assert not list(tmp_path.glob("*.part"))


def test_output_protection_and_overwrite(models, tmp_path):
    main, source, _ = models
    for path in (main.path, source.path):
        with pytest.raises(ValueError, match="输入"):
            core.export_model(main, {"source1": source}, [mapping()], path, overwrite=True)
    with pytest.raises(ValueError):
        core.network_state(main, "critic_state_dict")
    output = tmp_path / "old.pt"
    output.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        core.export_model(main, {"source1": source}, [mapping()], output)
    assert output.read_bytes() == b"old"
    core.export_model(main, {"source1": source}, [mapping()], output, overwrite=True)
    assert torch.load(output, weights_only=True)["iter"] == 42


def test_failed_save_and_recheck_keep_old_output(models, tmp_path, monkeypatch):
    output = tmp_path / "old.pt"
    output.write_bytes(b"old")

    def fail(*args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(core.torch, "save", fail)
        with pytest.raises(OSError, match="disk full"):
            core.export_model(models[0], {"source1": models[1]}, [mapping()], output, overwrite=True)
    original = core.same_value
    monkeypatch.setattr(core, "same_value", lambda *args: False)
    with pytest.raises(RuntimeError, match="校验"):
        core.export_model(models[0], {"source1": models[1]}, [mapping()], output, overwrite=True)
    monkeypatch.setattr(core, "same_value", original)
    assert output.read_bytes() == b"old"
    assert not list(tmp_path.glob(".*.part"))


def test_output_race_and_cancellation(models, tmp_path, monkeypatch):
    output = tmp_path / "race.pt"
    link = core.os.link

    def race(source, target):
        target.write_bytes(b"racing")
        link(source, target)

    monkeypatch.setattr(core.os, "link", race)
    with pytest.raises(FileExistsError):
        core.export_model(models[0], {"source1": models[1]}, [mapping()], output)
    assert output.read_bytes() == b"racing"

    def stop(stage):
        if stage == "validating":
            raise InterruptedError("stop")

    with pytest.raises(InterruptedError):
        core.export_model(models[0], {"source1": models[1]}, [mapping()], output, overwrite=True, progress=stop)
    assert output.read_bytes() == b"racing"
    assert not list(tmp_path.glob(".*.part"))


def test_unsupported_and_invalid_optimizer(models, tmp_path):
    unsupported = tmp_path / "weights.pt"
    torch.save({"plain": torch.ones(1)}, unsupported)
    with pytest.raises(ValueError, match="actor_state_dict"):
        core.load_model(unsupported)
    models[0].checkpoint["optimizer_state_dict"] = {"invalid": 3}
    with pytest.raises(ValueError, match="优化器"):
        core.export_model(models[0], {"source1": models[1]}, [mapping()], tmp_path / "bad.pt")


def test_same_value_handles_nan_and_buffers():
    assert core.same_value({"x": torch.tensor([float("nan"), 1.0])}, {"x": torch.tensor([float("nan"), 1.0])})
    assert not core.same_value(torch.ones(1), torch.zeros(1))


def test_real_example_checkpoints(tmp_path):
    root = Path(__file__).resolve().parents[2]
    paths = [
        root / "logs/rsl_rl/gyrate_mix/2026-12-23_16-00-57/model_10000.pt",
        root / "logs/rsl_rl/gyrate_upright/2026-12-23_17-42-10/model_105000.pt",
    ]
    if not all(path.exists() for path in paths):
        pytest.skip("local example checkpoints are unavailable")
    main, source = map(core.load_model, paths)
    original_bytes = [path.read_bytes() for path in paths]
    assert [network["dimensions"] for network in main.summary["actor"]["networks"]] == [
        [52, 512, 256, 128, 16],
        [50, 512, 256, 128, 16],
    ]
    assert [network["label"] for network in main.summary["actor"]["networks"]] == ["MLP 512×256×128"] * 2
    assert not core.compatibility(main, "mlp.mlp1", source, "mlp.mlp2")["compatible"]
    core.export_model(main, {"source1": source}, [mapping("mlp.mlp2", prefix="mlp.mlp2")], tmp_path / "real_merged.pt")
    merged = torch.load(tmp_path / "real_merged.pt", weights_only=True)
    for name, value in main.checkpoint["actor_state_dict"].items():
        expected = source.checkpoint["actor_state_dict"][name] if name.startswith("mlp.mlp2.") else value
        assert torch.equal(merged["actor_state_dict"][name], expected)
    assert core.same_value(merged["critic_state_dict"], main.checkpoint["critic_state_dict"])
    assert merged["optimizer_state_dict"]["state"] == {}
    assert merged["iter"] == 10000
    assert [path.read_bytes() for path in paths] == original_bytes


def test_composite_parent_is_not_misidentified_as_one_mlp():
    state = {
        "mlp.0.weight": torch.ones(4, 3),
        "mlp.0.bias": torch.ones(4),
        "mlp.expert.0.weight": torch.ones(5, 3),
        "mlp.expert.0.bias": torch.ones(5),
    }
    description = core.describe_state(state)
    assert [network["prefix"] for network in description["networks"]] == ["mlp.expert"]
    assert {tensor["name"] for tensor in description["other"]} == {"mlp.0.weight", "mlp.0.bias"}


def test_full_module_pickle_does_not_trigger_unrestricted_loading(tmp_path, monkeypatch):
    path = tmp_path / "module.pt"
    torch.save(nn.Linear(2, 3), path)
    original = core.torch.load
    calls = []

    def load(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(core.torch, "load", load)
    with pytest.raises(pickle.UnpicklingError):
        core.load_model(path)
    assert len(calls) == 1
    assert calls[0]["weights_only"] is True and calls[0]["map_location"] == "cpu"
