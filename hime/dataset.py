"""Single-example frame loading and classification metrics for HiMe experiments."""

from collections import Counter

import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

from jev_kv.hime.encoding import read_frame


class FrameDataset(Dataset):
    def __init__(self, rows, root, max_frames):
        self.rows, self.root, self.max_frames = rows, root, max_frames

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        frames = [read_frame(self.root, x) for x in row["frames"][-self.max_frames :]]
        return row, frames


def collate_single(items):
    return items[0]


def loader(dataset, *, sampler=None, workers=2):
    kwargs = {"multiprocessing_context": "spawn"} if workers else {}
    return DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        num_workers=workers,
        collate_fn=collate_single,
        **kwargs,
    )


def source_label_weights(rows):
    """Equalize the total training weight of each observed source and binary label."""
    if not rows:
        raise ValueError("cannot balance an empty training set")
    counts = Counter((row["label_source"], row["label"]) for row in rows)
    sources = {source for source, _ in counts}
    if any(not source or label not in (0, 1) for source, label in counts):
        raise ValueError("source-label groups require a source and binary label")
    if any((source, label) not in counts for source in sources for label in (0, 1)):
        raise ValueError("each source requires both labels for source-label balancing")
    return {group: len(rows) / (len(counts) * count) for group, count in counts.items()}


def selection_score(result, metric):
    """Score validation by F1 or equally weighted per-source balanced accuracy."""
    if metric == "f1":
        return result["f1"]
    if metric != "source_balanced_accuracy":
        raise ValueError("unknown validation selection metric")
    sources = result.get("by_source") or {}
    if not sources:
        raise ValueError("source-balanced selection requires per-source validation metrics")
    scores = []
    for source, values in sources.items():
        positives = values["tp"] + values["fn"]
        negatives = values["tn"] + values["fp"]
        if not positives or not negatives:
            raise ValueError(f"validation source {source} must contain both labels")
        scores.append((values["tp"] / positives + values["tn"] / negatives) / 2)
    return sum(scores) / len(scores)


def metrics(records):
    tp = sum(r["label"] == 1 and r["prediction"] == 1 for r in records)
    fp = sum(r["label"] == 0 and r["prediction"] == 1 for r in records)
    tn = sum(r["label"] == 0 and r["prediction"] == 0 for r in records)
    fn = sum(r["label"] == 1 and r["prediction"] == 0 for r in records)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "count": len(records),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / len(records) if records else None,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def distributed_records(records, world_size):
    if world_size == 1:
        return records
    gathered = [None] * world_size
    dist.all_gather_object(gathered, records)
    return [item for part in gathered for item in part]
