"""Split file parsing. Line format:
    <subject>/<outfit>/<take> <src_frame> <camera> <bin>:<frame> [<bin>:<frame> ...]
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Sample:
    take_rel: str
    src_frame: int
    camera: str
    targets: List[Tuple[str, int]]

    @property
    def id(self) -> str:
        return f"{self.take_rel.replace('/', '_')}_f{self.src_frame:05d}_c{self.camera}"


def read_split(path: str) -> List[Sample]:
    out = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        tg = [(p.split(":")[0], int(p.split(":")[1])) for p in parts[3:]]
        out.append(Sample(parts[0], int(parts[1]), parts[2], tg))
    return out


def take_ref(root: str, s: Sample, dataset: str = "fourddress"):
    parts = s.take_rel.replace("\\", "/").split("/")
    if dataset == "cape":
        from .cape import CapeTakeRef

        subj, seq = parts[-2:]
        return CapeTakeRef(root, subj, seq)
    from .fourddress import TakeRef

    subj, outfit, take = parts[-3:]
    return TakeRef(root, subj, outfit, take)


def shard(samples: List[Sample], index: int, count: int) -> List[Sample]:
    """Split work across several GPUs / jobs: --shard 0/4 etc."""
    return [s for i, s in enumerate(samples) if i % count == index]
