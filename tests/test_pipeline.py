"""The pipeline: champion registry, metrics files, and a dvc.yaml that cannot silently go stale."""

import ast
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from retailsense.metrics import write_metrics
from retailsense.models.registry import load_champion, register

ROOT = Path(__file__).resolve().parents[1]


def tiny_booster(factor):
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"family": pd.Categorical(rng.choice(["A", "B"], 200)), "x": rng.random(200)})
    target = factor * rows["x"] + (rows["family"] == "B")
    params = {"objective": "regression", "verbosity": -1, "min_data_in_leaf": 5}
    return lgb.train(params, lgb.Dataset(rows, label=target), num_boost_round=20), rows


def test_the_newest_registered_model_is_loaded_by_the_champion_alias(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = "sqlite:///registry.db"
    old, rows = tiny_booster(1.0)
    new, _ = tiny_booster(5.0)

    first = register(old, {"num_leaves": 31}, uri)
    second = register(new, {"num_leaves": 31}, uri)
    champion = load_champion(uri)

    assert (first, second) == (1, 2)
    np.testing.assert_allclose(champion.predict(rows), new.predict(rows))


def test_metrics_files_are_plain_sorted_json(tmp_path):
    path = tmp_path / "metrics" / "x.json"

    write_metrics(path, {"b": np.float32(0.25), "a": 1})

    assert json.loads(path.read_text()) == {"a": 1, "b": 0.25}
    assert path.read_text().index('"a"') < path.read_text().index('"b"')


def module_file(name):
    path = ROOT / "src" / Path(*name.split("."))
    return path.with_suffix(".py") if path.with_suffix(".py").exists() else path / "__init__.py"


def imported_files(module, seen):
    """Every retailsense source file the module imports, directly or indirectly."""
    path = module_file(module)
    if path in seen:
        return seen
    seen.add(path)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("retailsense"):
            imported_files(node.module, seen)
    return seen


def stages():
    return yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]


def test_every_stage_lists_all_the_code_it_runs():
    for name, stage in stages().items():
        module = stage["cmd"].split()[2]
        needed = {p.relative_to(ROOT).as_posix() for p in imported_files(module, set())}
        missing = needed - set(stage["deps"])
        assert not missing, f"stage {name} is missing {sorted(missing)}"


def test_every_stage_parameter_exists():
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    for name, stage in stages().items():
        for key in stage.get("params", []):
            value = params
            for part in key.split("."):
                assert part in value, f"stage {name}: no parameter {key}"
                value = value[part]


def test_the_planned_stages_are_there_and_each_output_has_one_producer():
    all_stages = stages()
    planned = {"prepare", "features", "train", "evaluate", "quantile", "explain", "simulate"}
    outputs = [
        next(iter(item)) if isinstance(item, dict) else item
        for stage in all_stages.values()
        for item in [*stage.get("outs", []), *stage.get("metrics", [])]
    ]

    assert planned <= set(all_stages)
    assert len(outputs) == len(set(outputs))
