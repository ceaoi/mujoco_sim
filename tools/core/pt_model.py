"""Inspect tensor checkpoints and transplant compatible Actor MLP state dictionaries."""

from __future__ import annotations

import copy
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass
class LoadedModel:
    path: Path
    checkpoint: dict
    summary: dict


def tensor_info(name: str, value: Any) -> dict:
    if isinstance(value, torch.Tensor):
        return {"name": name, "shape": list(value.shape), "dtype": str(value.dtype), "count": value.numel()}
    return {"name": name, "type": type(value).__name__}


def substate(state: Mapping, prefix: str) -> dict:
    marker = prefix + "."
    return {name[len(marker) :]: value for name, value in state.items() if name.startswith(marker)}


def describe_state(state: Mapping) -> dict:
    """Infer only sequential Linear dimensions; activation and routing are not serialized here."""
    groups: dict[str, list] = {}
    for name, value in state.items():
        parts = name.rsplit(".", 2)
        if (
            len(parts) == 3
            and parts[1].isdigit()
            and parts[2] == "weight"
            and isinstance(value, torch.Tensor)
            and value.ndim == 2
        ):
            groups.setdefault(parts[0], []).append((int(parts[1]), name, value))
    networks = []
    claimed = set()
    for prefix in sorted(groups):
        weights = sorted(groups[prefix])
        if any(left[2].shape[0] != right[2].shape[1] for left, right in zip(weights, weights[1:], strict=False)):
            continue
        selected = substate(state, prefix)
        # Do not present a composite parent as one MLP when it contains nested branches or convolutions.
        if any(
            name.endswith(".weight")
            and (len(name.split(".")) != 2 or not name.split(".")[0].isdigit() or value.ndim > 2)
            for name, value in selected.items()
            if isinstance(value, torch.Tensor)
        ):
            continue
        # A replaceable subtree must consist entirely of tensors, including its buffers.
        if not all(isinstance(value, torch.Tensor) for value in selected.values()):
            continue
        dimensions = [weights[0][2].shape[1], *[item[2].shape[0] for item in weights]]
        hidden = dimensions[1:-1]
        networks.append(
            {
                "prefix": prefix,
                "label": "MLP " + ("×".join(map(str, hidden)) or "Linear"),
                "dimensions": dimensions,
                "parameters": sum(value.numel() for value in selected.values()),
                "layers": [
                    {"name": name.removeprefix(prefix + "."), "input": value.shape[1], "output": value.shape[0]}
                    for _, name, value in weights
                ],
                "tensors": [tensor_info(name, value) for name, value in selected.items()],
            }
        )
        claimed.update(prefix + "." + name for name in selected)
    return {
        "networks": networks,
        "other": [tensor_info(name, value) for name, value in state.items() if name not in claimed],
    }


def load_model(path: Path) -> LoadedModel:
    path = path.expanduser().resolve()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("actor_state_dict"), Mapping):
        raise ValueError("仅支持包含 actor_state_dict 的 RSL-RL 权重型 checkpoint")
    actor = describe_state(checkpoint["actor_state_dict"])
    critic = checkpoint.get("critic_state_dict")
    summary = {
        "path": str(path),
        "name": path.name,
        "actor": actor,
        "critic": describe_state(critic) if isinstance(critic, Mapping) else None,
        "fields": [{"name": key, "type": type(value).__name__} for key, value in checkpoint.items()],
        "iteration": checkpoint.get("iter") if isinstance(checkpoint.get("iter"), int) else None,
    }
    return LoadedModel(path, checkpoint, summary)


def network_state(model: LoadedModel, prefix: str) -> dict:
    if prefix not in {network["prefix"] for network in model.summary["actor"]["networks"]}:
        raise ValueError(f"Actor 中没有可替换子网络：{prefix}")
    return substate(model.checkpoint["actor_state_dict"], prefix)


def compatibility(target: LoadedModel, target_prefix: str, source: LoadedModel, source_prefix: str) -> dict:
    destination, incoming = network_state(target, target_prefix), network_state(source, source_prefix)
    differences = []
    for key in sorted(destination.keys() - incoming.keys()):
        differences.append(f"来源缺少参数：{key}")
    for key in sorted(incoming.keys() - destination.keys()):
        differences.append(f"来源多余参数：{key}")
    for key in sorted(destination.keys() & incoming.keys()):
        left, right = destination[key], incoming[key]
        if left.shape != right.shape:
            differences.append(f"{key} 形状不一致：目标 {list(left.shape)}，来源 {list(right.shape)}")
        if left.dtype != right.dtype:
            differences.append(f"{key} dtype 不一致：目标 {left.dtype}，来源 {right.dtype}")
    return {"compatible": not differences, "differences": differences, "tensor_count": len(destination)}


def check_mappings(main: LoadedModel, models: dict[str, LoadedModel], mappings: list[dict]) -> list[dict]:
    if not isinstance(mappings, list) or not mappings:
        raise ValueError("请至少添加一条替换映射")
    seen = set()
    results = []
    for mapping in mappings:
        prefix = mapping["target_prefix"]
        if any(prefix == other or prefix.startswith(other + ".") or other.startswith(prefix + ".") for other in seen):
            raise ValueError(f"目标子网络重复或重叠：{prefix}")
        seen.add(prefix)
        source = models[mapping["source_id"]]
        result = compatibility(main, prefix, source, mapping["source_prefix"])
        results.append({**mapping, **result, "source_path": str(source.path)})
    return results


def same_value(left: Any, right: Any) -> bool:
    """Check the serialized result, including NaNs and nested training metadata."""
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor) or left.shape != right.shape or left.dtype != right.dtype:
            return False
        if left.is_floating_point() or left.is_complex():
            return bool(torch.all((left == right) | (torch.isnan(left) & torch.isnan(right))))
        return torch.equal(left, right)
    if isinstance(left, Mapping):
        return (
            isinstance(right, Mapping)
            and left.keys() == right.keys()
            and all(same_value(v, right[k]) for k, v in left.items())
        )
    if isinstance(left, (tuple, list)):
        return (
            type(left) is type(right)
            and len(left) == len(right)
            and all(same_value(a, b) for a, b in zip(left, right, strict=True))
        )
    if isinstance(left, float) and left != left:
        return isinstance(right, float) and right != right
    return type(left) is type(right) and left == right


def export_model(
    main: LoadedModel,
    models: dict[str, LoadedModel],
    mappings: list[dict],
    output: Path,
    *,
    overwrite: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    def report(stage: str) -> None:
        if progress is not None:
            progress(stage)

    report("checking")
    results = check_mappings(main, models, mappings)
    for result in results:
        if not result["compatible"]:
            raise ValueError(f"{result['target_prefix']} 不兼容：" + "；".join(result["differences"]))
    output = output.expanduser().resolve()
    if output in {main.path, *[model.path for model in models.values()]}:
        raise ValueError("输出不能覆盖已加载的输入模型")
    if output.suffix.lower() != ".pt":
        raise ValueError("输出文件扩展名必须为 .pt")
    if not overwrite and os.path.lexists(output):
        raise FileExistsError(f"输出已存在：{output}")
    report("replacing")
    merged = copy.deepcopy(main.checkpoint)
    for mapping in mappings:
        incoming = network_state(models[mapping["source_id"]], mapping["source_prefix"])
        for suffix, tensor in incoming.items():
            merged["actor_state_dict"][mapping["target_prefix"] + "." + suffix] = tensor.clone()
    if "optimizer_state_dict" in merged:
        optimizer = merged["optimizer_state_dict"]
        if not isinstance(optimizer, dict) or "state" not in optimizer or "param_groups" not in optimizer:
            raise ValueError("主优化器不是包含 state 和 param_groups 的标准优化器状态")
        optimizer["state"] = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{output.stem}.", suffix=".part", dir=output.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        report("saving")
        torch.save(merged, temporary)
        report("validating")
        reloaded = torch.load(temporary, map_location="cpu", weights_only=True)
        if not same_value(merged, reloaded):
            raise RuntimeError("导出结果重新读取校验失败")
        report("publishing")
        if overwrite:
            os.replace(temporary, output)
        else:
            os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "output_path": str(output),
        "mappings": results,
        "tensor_count": sum(result["tensor_count"] for result in results),
        "optimizer_reset": "optimizer_state_dict" in merged,
    }
