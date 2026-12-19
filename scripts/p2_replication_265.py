"""Compare three same-budget yaw policies and a separate SO(3) extension."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.multi_seed_audit import OBJECTS, summarize
from scripts.p2_samebudget_comparison import compare_matrices

BASE_SEEDS = (0, 100, 200, 300, 400)
PREFIX = "evaluations/research_20261110"
POLICIES = {
    "baseline1024_seed1": ("p2g_baseline_samebudget", "multi/yaw_absolute", 1, 147505152, "models/p2_baseline1024_seed1.pt"),
    "baseline1024_seed2": ("p2g_baseline_samebudget_s2", "multi/yaw_absolute", 2, 147505152, "models/p2_baseline1024_seed2.pt"),
    "submitted2048_seed1": ("p2g_r1", "multi/yaw_absolute", 1, 147505152, "models/p2_v3.pt"),
    "so3_2048_seed1": ("p2g_so3_v3recipe", "multi/so3_absolute", 1, 147456000, "models/p2_so3_seed1.pt"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(repo=REPO):
    repo = Path(repo)
    policies, matrices = {}, {}
    for role, (prefix, cell, training_seed, budget, model) in POLICIES.items():
        evaluations, sources = [], []
        for seed in BASE_SEEDS:
            path = repo / PREFIX / f"{prefix}_seed{seed}.json"
            evaluations.append((seed, json.loads(path.read_bytes())))
            sources.append({"base_seed": seed, "path": str(path.relative_to(repo)), "sha256": sha(path)})
        audit = summarize(evaluations, cell=cell)
        assert audit["round_seed_clusters"] == 20
        assert all(obj["unique_episodes"] == 320 and not obj["exact_duplicates"] for obj in audit["objects"].values())
        matrix = np.array([[row["objects"][obj] for obj in OBJECTS] for row in audit["seeds"]])
        worst = matrix.min(axis=1)
        policies[role] = {
            "cell": cell, "training_seed": training_seed, "checkpoint_ancestry_interactions": budget,
            "artifact": model, "artifact_sha256": sha(repo / model), "sources": sources,
            "objects": audit["objects"], "base_seed_rows": audit["seeds"],
            "pooled_worst_mean": audit["worst_pooled_mean"],
            "pooled_worst_objects": [o for o in OBJECTS if audit["objects"][o]["mean_goals"] == audit["worst_pooled_mean"]],
            "mean_per_base_worst": float(worst.mean()), "minimum_per_base_worst": float(worst.min()),
        }
        matrices[role] = matrix
    yaw = matrices["submitted2048_seed1"]
    return {
        "policies": policies,
        "yaw_pair_differences_2048_minus_1024": {
            role: compare_matrices(matrices[role], yaw) for role in ("baseline1024_seed1", "baseline1024_seed2")
        },
        "object_order": list(OBJECTS),
        "protocol": "Official CPU 5 base seeds, each 4 rounds of 16; 320 episodes per object per policy.",
        "limits": "Only the 1024 yaw recipe has two training seeds. Paired resampling is conditional on checkpoint and base seeds. SO(3) changes the goal space and is a separate report extension.",
    }


def audit(repo=REPO):
    base = Path(repo) / PREFIX
    rebuilt = build(repo)
    assert rebuilt == json.loads((base / "p2_replication_265.json").read_bytes())
    contract = json.loads((base / "p2_replication_contract_265.json").read_bytes())
    for item in (contract["baseline_seed2"], contract["so3_seed1"]):
        assert sha(repo / item["artifact"]) == item["sha256"]
        assert sha(repo / item["config"]) == item["config_sha256"]

    report = (repo / "report.md").read_text(encoding="utf-8")
    followup = json.loads((base / "replication_289.json").read_bytes())
    objects_by_role = {role: entry["objects"] for role, entry in rebuilt["policies"].items()}
    objects_by_role.update({role: followup[role]["metrics"]["objects"] for role in ("yaw2048_s2", "so3_2048_s2")})
    yaw = report.split("### 官方 CPU 結果", 1)[1].split("## 延伸：", 1)[0]
    so3 = report.split("## 延伸：", 1)[1].split("## 進階題", 1)[0]
    for section, roles in (
        (yaw, ("baseline1024_seed1", "baseline1024_seed2", "submitted2048_seed1", "yaw2048_s2")),
        (so3, ("submitted2048_seed1", "so3_2048_seed1", "so3_2048_s2")),
    ):
        for obj, label in zip(OBJECTS, ("球", "方塊", "圓柱"), strict=True):
            row = next(line for line in section.splitlines() if line.startswith(f"| {label} |"))
            cells = [value.strip() for value in row.split("|")[2:-1]]
            assert len(cells) == len(roles)
            for cell, role in zip(cells, roles, strict=True):
                metric = objects_by_role[role][obj]
                expected = f"{metric['mean_goals']:.3f}／{metric['drop_rate']:.2%}（{round(metric['drop_rate']*320)}/320）"
                assert cell == expected

    source = json.loads((base / "p2g_so3_v3recipe_seed0.json").read_bytes())
    reference_path = base / "p2_so3_seed0_reference_265.json"
    reference = json.loads(reference_path.read_bytes())
    assert reference == next(part for part in source["parts"] if part["cell"] == reference["cell"])
    folder = base / "p2_so3_failure265"
    replay = json.loads((folder / "result.json").read_bytes())
    trace = json.loads((folder / "trace_summary.json").read_bytes())
    assert replay["reference_check"]["sha256"] == sha(reference_path)
    assert replay["reference_check"]["episode_records_equal"]
    assert replay["metrics"]["episodes"] == reference["metrics"]["episodes"]
    assert replay["checkpoint_sha256"] == contract["so3_seed1"]["sha256"]
    assert sha(folder / "failure.mp4") == trace["video_sha256"]
    assert trace["episode"] in replay["metrics"]["episodes"]
    assert all((folder / name).is_file() for name in ("trace.npz", "review_frames.png", "failure.gif"))
    return {"official_parent_files": 20, "official_object_files_in_parents": 60,
            "report_object_rows": 6, "replay_episodes_exact": 64, "report_artifacts_verified": 2}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit() if args.audit else build(), indent=2))
