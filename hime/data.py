"""Validation for labeled HiMe-style decision manifests."""

import json
from pathlib import Path


def load_manifest(path: Path, *, allow_weak: bool) -> dict[str, list[dict]]:
    groups = {name: [] for name in ("train", "val", "test")}
    episode_splits = {}
    ids = set()
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") not in groups or row.get("label") not in (0, 1):
            raise ValueError(f"line {line_no}: invalid split or binary label")
        if not row.get("id") or row["id"] in ids or not row.get("episode_id"):
            raise ValueError(f"line {line_no}: missing or duplicate identity")
        if not row.get("plan") or not row.get("frames") or not row.get("label_source"):
            raise ValueError(f"line {line_no}: plan, frames and label_source are required")
        if (
            row["label_source"]
            in {
                "unverified_temporal_heuristic",
                "llm_generated_requires_review",
                "unverified_simulator_monitor",
            }
            and not allow_weak
        ):
            raise ValueError("weak or unreviewed model labels require explicit opt-in")
        old_split = episode_splits.setdefault(row["episode_id"], row["split"])
        if old_split != row["split"]:
            raise ValueError(f"episode {row['episode_id']} occurs in multiple splits")
        ids.add(row["id"])
        groups[row["split"]].append(row)
    if any(not rows for rows in groups.values()):
        raise ValueError("train, val and test splits must all be nonempty")
    return groups
