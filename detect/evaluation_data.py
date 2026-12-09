import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np


FEATURE_SHAPES = {
    "set_feature": (15,),
    "time_feature": (3, 6),
    "bandwidth_feature": (720, 18),
}
SPLITS = ("train", "validation", "test")


def read_manifest(path):
    assignments = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"ip_port", "split"}.issubset(reader.fieldnames or ()):
            raise ValueError("Split manifest needs ip_port and split columns")
        for row in reader:
            relay = row["ip_port"].strip()
            split = row["split"].strip().lower()
            if split == "val":
                split = "validation"
            if not relay or relay in assignments or split not in SPLITS:
                raise ValueError(f"Invalid or duplicate split assignment: {row}")
            assignments[relay] = split
    return assignments


def split_by_month(groups):
    months = sorted(groups)
    counts = np.array([
        np.bincount([sample["label"] for sample in groups[month]], minlength=2)
        for month in months
    ]).reshape(-1, 2)
    cumulative = np.vstack((np.zeros((1, 2), dtype=int), counts.cumsum(axis=0)))
    totals = cumulative[-1]
    targets = np.array([0.6, 0.2, 0.2])[:, None]
    best = None
    for first in range(1, len(months) - 1):
        for second in range(first + 1, len(months)):
            sizes = np.diff(cumulative[[0, first, second, len(months)]], axis=0)
            if np.any(sizes == 0):
                continue
            error = np.square(sizes / totals - targets).sum()
            candidate = (error, first, second)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        raise ValueError("No three chronological month groups contain both classes. Provide a split manifest.")
    _, first, second = best
    return {
        split: [sample for month in interval for sample in groups[month]]
        for split, interval in zip(SPLITS, (months[:first], months[first:second], months[second:]))
    }


def load_labeled_splits(data_dir, split_manifest=None):
    if not data_dir:
        raise ValueError("Provide the directory containing labeled feature JSON files")
    assignments = read_manifest(split_manifest) if split_manifest else None
    partitions = {split: [] for split in SPLITS}
    groups = defaultdict(list)
    seen = set()
    for file in sorted(Path(data_dir).glob("*.json")):
        with file.open(encoding="utf-8-sig") as stream:
            payload = json.load(stream)
        for item in payload if isinstance(payload, list) else [payload]:
            relay = item.get("ip_port", "")
            label = item.get("label")
            if not isinstance(relay, str) or not relay.strip() or label not in (0, 1):
                raise ValueError(f"{file} contains a sample without an ip_port or binary label")
            relay = relay.strip()
            if relay in seen:
                raise ValueError(f"Duplicate relay endpoint: {relay}")
            seen.add(relay)
            sample = {"label": int(label)}
            for name, shape in FEATURE_SHAPES.items():
                values = np.asarray(item[name], dtype=np.float32)
                if values.shape != shape or not np.isfinite(values).all():
                    raise ValueError(f"{file}: {relay} has invalid {name}, expected shape {shape}")
                sample[name] = values
            if assignments is not None:
                if relay not in assignments:
                    raise ValueError(f"No split manifest entry for {relay}")
                partitions[assignments[relay]].append(sample)
                continue
            month = item.get("observation_month")
            if not isinstance(month, str):
                raise ValueError(f"{file}: {relay} needs observation_month (YYYY-MM) or a split manifest")
            try:
                if datetime.strptime(month, "%Y-%m").strftime("%Y-%m") != month:
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"{file}: invalid observation_month for {relay}: {month!r}") from exc
            groups[month].append(sample)
    if not seen:
        raise ValueError(f"No labeled feature samples found in {data_dir}")
    if assignments is None:
        partitions = split_by_month(groups)
    elif assignments.keys() - seen:
        raise ValueError("The split manifest contains endpoints absent from the feature data")
    for split, samples in partitions.items():
        if {sample["label"] for sample in samples} != {0, 1}:
            raise ValueError(f"Both classes must be represented in {split}")
    return partitions
