"""Recompute the replication tables from the shipped official evaluation JSON files."""
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evaluations/research_20261110"
BASES = [0, 100, 200, 300, 400]
COORDINATES = {(round_index, env_index) for round_index in range(4) for env_index in range(16)}


def check_grid(row, cell):
    assert row["state"] == "complete"
    assert [source["seed"] for source in row["sources"]] == BASES
    means, drops = [], 0
    for source in row["sources"]:
        path = ROOT / source["path"]
        contents = path.read_bytes()
        assert hashlib.sha256(contents).hexdigest() == source["sha256"]
        evaluation = json.loads(contents)
        assert evaluation["cell"] == cell and evaluation["error"] is None
        summary = evaluation["metrics"]["summary"]
        episodes = evaluation["metrics"]["episodes"]
        assert len(episodes) == summary["num_episodes"] == 64
        assert {(item["round_index"], item["env_index"]) for item in episodes} == COORDINATES
        assert summary["max_steps"] == 400 and summary["success_tolerance_rad"] == .4
        mean = statistics.mean(item["goals_reached"] for item in episodes)
        dropped = sum(item["dropped"] for item in episodes)
        assert mean == source["mean"] == summary["goals_per_episode"]
        assert dropped == source["drops"]
        means.append(mean)
        drops += dropped
    assert row["episodes"] == 320
    assert (row["mean"], row["minimum"], row["dropped"]) == (statistics.mean(means), min(means), drops)


def audit():
    data = json.loads((EVIDENCE / "training_replications_258.json").read_text(encoding="utf-8"))
    parents, cube = data["cylinder"], data["cube"]
    assert [parent["gpu_training_seed"] for parent in parents] == [1, 2]
    assert parents[0]["checkpoint_sha256"] != parents[1]["checkpoint_sha256"]
    for parent in parents:
        check_grid(parent, "so3_absolute/cylinder")
        assert [row["cpu_seed"] for row in parent["continuations"]] == [1, 2, 3]
        for row in parent["continuations"]:
            check_grid(row, "so3_absolute/cylinder")
            assert row["load_parent_sha256"] == parent["checkpoint_sha256"]
            assert row["ancestor_interactions"] - parent["ancestor_interactions"] == row["new_cpu_interactions"] == 7372800
            for field in ("mean", "minimum", "dropped"):
                assert row[f"{field}_minus_parent"] == row[field] - parent[field]
    assert [row["gpu_training_seed"] for row in cube] == [1, 2, 3]
    for row in cube:
        check_grid(row, "so3_absolute/cube")
        assert row["ancestor_interactions"] == 147456000
        if row["gpu_training_seed"] != 1:
            assert row["main_gate_vs_selected_v2"] == (row["mean"] > cube[0]["mean"] and row["minimum"] >= cube[0]["minimum"])
    means = [row["mean"] for row in cube]
    assert data["cube_seed_mean_spread"] == {"mean": statistics.mean(means), "sample_sd": statistics.stdev(means),
                                             "minimum": min(means), "maximum": max(means), "n": 3}
    return {"cylinder_gpu_parent_grids": 2, "cylinder_cpu_continuation_grids": 6, "cube_training_seed_grids": 3,
            "verified_official_files": 55, "per_policy_object_episodes": 320}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
