"""Recompute the P3 yaw and SO(3) report from official episode records."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.p3_candidate_table import validate

BASES = (0, 100, 200, 300, 400)
PUBLIC = ("in_range", "light", "heavy", "slippery", "sticky", "off_center", "weak_motor", "strong_motor")


def build(repo=REPO):
    repo = Path(repo)
    base = repo / "evaluations/research_20261110"
    sources = {}

    def read(path):
        raw = path.read_bytes()
        sources[str(path.relative_to(repo))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def points(row, cell):
        assert row["cell"] == cell and row["error"] is None
        episodes = validate(row)
        assert row["metrics"]["summary"]["num_episodes"] == len(episodes)
        return {"goals": sum(e["goals_reached"] for e in episodes), "dropped": sum(e["dropped"] for e in episodes),
                "episodes": len(episodes)}

    def aggregate(values):
        scores = [v["goals"] / v["episodes"] for v in values]
        n = sum(v["episodes"] for v in values)
        return {"mean": sum(v["goals"] for v in values) / n, "minimum_seed_mean": min(scores),
                "drops": sum(v["dropped"] for v in values), "episodes": n, "base_seed_means": scores}

    def public_rows(parent, cell):
        assert len(parent["challenges"]) == 8
        rows = {row["cell"].split(" @", 1)[1]: row for row in parent["challenges"]}
        assert set(rows) == set(PUBLIC)
        return {name: points(rows[name], f"{cell} @{name}") for name in PUBLIC}

    yaw_cell, so3_cell = "adapt/yaw_absolute/ball", "adapt/so3_absolute/ball"
    yaw_grid = [read(base / f"p3g_rma_candidate_seed{seed}.json") for seed in BASES]
    yaw0 = read(base / "p3_yaw_public_seed0_273.json")
    assert yaw0["metrics"] == yaw_grid[0]["metrics"]
    assert all(x["metrics"] == y["metrics"] for x,y in zip(yaw0["challenges"], yaw_grid[0]["challenges"], strict=True))
    yaw = aggregate([points(data, yaw_cell) for data in yaw_grid])
    yaw_public = {key: aggregate([value]) for key,value in public_rows(yaw0, yaw_cell).items()}
    so3_grid = [read(base / f"p3_so3_public_seed{seed}_273.json") for seed in BASES]
    so3 = aggregate([points(data, so3_cell) for data in so3_grid])
    grid = [public_rows(data, so3_cell) for data in so3_grid]
    so3_public = {key: aggregate([row[key] for row in grid]) for key in PUBLIC}

    stress_base = repo / "evaluations/p3_stress_v1"
    suite = read(stress_base / "suite_summary.json")
    assert len(suite["scenarios"]) == 16
    selected_hash = hashlib.sha256((repo / "models/p3_rma_v2.pt").read_bytes()).hexdigest()
    stress = []
    for item in suite["scenarios"]:
        key = item["scenario"]
        row = read(stress_base / key / "rma_v2.json")
        assert not row["identity"]["allow_privileged"]
        assert row["identity"]["checkpoint_sha256"] == selected_hash
        metrics = points(row["result"], f"{yaw_cell} @{key}")
        entry = aggregate([metrics])
        assert entry["mean"] == item["policies"]["rma_v2"]["absolute_goals"]
        assert entry["drops"] / entry["episodes"] == item["policies"]["rma_v2"]["drop_rate"]
        stress.append({"scenario": key, **entry})
    heldout_supplement = aggregate([points(read(base / "holdout" / f"p3_rma_v2_seed{seed}.json"), yaw_cell)
                                    for seed in (1000, 1100, 1200, 1300, 1400)])
    return {"sources_sha256": sources, "base_seeds": list(BASES), "yaw_heldout": yaw, "yaw_public_seed0": yaw_public,
            "so3_heldout": so3, "so3_public": so3_public,
            "so3_public_seed0": {key: aggregate([value]) for key,value in grid[0].items()},
            "yaw_custom_stress": stress, "yaw_heldout_supplement": heldout_supplement,
            "limits": "Yaw public comparisons use seed 0; each SO(3) public row uses five base seeds. The two tasks differ in goal space. Custom stress cases are evaluation only."}


def audit(repo=REPO):
    base = repo / "evaluations/research_20261110"
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    read = lambda path: json.loads(path.read_bytes())
    data = build(repo)
    assert data == read(base / "p3_report_273.json")
    metadata = read(base / "p3_so3_pipeline_273.json")
    assert metadata["state"] == "finished" and not metadata["errors"]
    assert sha(repo / "models/p3_so3_rma_seed1.pt") == metadata["student_sha256"]
    assert sha(repo / "configs/selected/p3_rma_v2.yaml") == metadata["student_config_sha256"]
    probe = read(base / "p3_latent_validation_273.json")
    for row in probe["roles"].values():
        assert sha(repo / row["student_artifact"]) == row["student_sha256"]
    video = base / "p3_so3_failure273"
    reference = base / "p3_so3_public_seed0_273.json"
    replay = read(video / "result.json")
    trace = read(video / "trace_summary.json")
    assert replay["reference_check"]["sha256"] == sha(reference)
    assert replay["reference_check"]["episode_records_equal"]
    assert replay["checkpoint_sha256"] == metadata["student_sha256"]
    assert replay["metrics"]["episodes"] == read(reference)["metrics"]["episodes"]
    assert sha(video / "failure.mp4") == trace["video_sha256"]
    assert trace["episode"] in replay["metrics"]["episodes"]

    def drop(row):
        return f"{row['drops']}/{row['episodes']}（{row['drops']/row['episodes']:.2%}）"

    report = (repo / "report.md").read_text(encoding="utf-8")
    yaw = report.split("### yaw 學生", 1)[1].split("### 自訂", 1)[0]
    so3 = report.split("## 延伸：P3", 1)[1].split("## 進階題", 1)[0]
    stress = report.split("### 自訂極端情境", 1)[1].split("## 延伸：P3", 1)[0]
    for key in PUBLIC:
        y, s, s0 = data["yaw_public_seed0"][key], data["so3_public"][key], data["so3_public_seed0"][key]
        assert f"| {y['mean']:.3f} | {drop(y)} |" in next(line for line in yaw.splitlines() if line.startswith(f"| {key} |"))
        assert f"| {key} | {y['mean']:.3f} | {s0['mean']:.3f} | {s['mean']:.3f} | {s['minimum_seed_mean']:.3f} | {drop(s)} |" in so3
    for row in data["yaw_custom_stress"]:
        assert f"| {row['scenario']} | {row['mean']:.3f} | {drop(row)} |" in stress
    return {"source_files_recomputed": len(data["sources_sha256"]), "public_report_rows": 16,
            "custom_stress_report_rows": 16, "replay_episodes_exact": 64,
            "report_only_model_sha_verified": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    print(json.dumps(audit() if parser.parse_args().audit else build(), indent=2))
