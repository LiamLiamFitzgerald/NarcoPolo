"""Layer 3, regions (engine/regions): cells grouped into connected shapes that behave alike.

Counts are aggregated per region so a few hundred detections a week are enough to learn from; maps stay per cell.
"""

import heapq

import numpy as np
import pandas as pd

from core.grid import FINE


def cluster(cells: pd.DataFrame, features: pd.DataFrame, n_regions: int, seed: int) -> pd.Series:
    """region_id per cell_id: n_regions connected clusters of cells with similar features.

    cells: cell_id, x_m, y_m (the 2 km level of reference/cells). features: cell_id plus numeric columns
    (e.g. AIS hours; never the detections the regions are tested on). Neighbours = cells sharing an edge. Deterministic for a seed.
    n_regions comes from config engine.n_regions (raise if null). Known-answer test: test_regions.py.
    """
    del seed  # Ward merging has no random step; the argument stays for a method that does
    x = features.set_index("cell_id").reindex(cells["cell_id"]).to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError(f"{int((~np.isfinite(x)).any(axis=1).sum())} cells have no features")
    at = {xy: i for i, xy in enumerate(zip(cells["x_m"], cells["y_m"], strict=True))}
    near: dict[int, set[int]] = {i: set() for i in at.values()}
    for (cx, cy), i in at.items():
        for xy in ((cx + FINE, cy), (cx, cy + FINE)):
            if xy in at:
                near[i].add(at[xy])
                near[at[xy]].add(i)

    # scale each feature by how much neighbouring cells differ, its noise: a few detections per cell are far noisier
    # than AIS hours, and dividing by the total spread instead would give both the same say
    i, j = np.array([(a, b) for a in near for b in near[a]], dtype=int).reshape(-1, 2).T
    noise = np.sqrt(((x[i] - x[j]) ** 2).mean(axis=0)) if len(i) else np.ones(x.shape[1])
    x = x / np.where(noise > 0, noise, 1)

    # Ward: always merge the two neighbouring regions whose union adds the least within-region variance
    members = {i: [i] for i in near}
    mean = dict(enumerate(x))

    def cost(a: int, b: int) -> float:
        na, nb = len(members[a]), len(members[b])
        return na * nb / (na + nb) * float(((mean[a] - mean[b]) ** 2).sum())

    heap = [(cost(a, b), a, b) for a in near for b in near[a] if a < b]
    heapq.heapify(heap)
    new = len(x)
    while len(members) > n_regions:
        if not heap:
            raise ValueError(
                f"cells form {len(members)} separate pieces, more than {n_regions} regions"
            )
        _, a, b = heapq.heappop(heap)
        if a not in members or b not in members:
            continue  # one side was merged since this pair was queued
        na, nb = len(members[a]), len(members[b])
        mean[new] = (na * mean[a] + nb * mean[b]) / (na + nb)
        members[new] = members.pop(a) + members.pop(b)
        near[new] = (near.pop(a) | near.pop(b)) - {a, b}
        for c in near[new]:
            near[c] = near[c] - {a, b} | {new}
            heapq.heappush(heap, (cost(c, new), c, new))
        new += 1

    region = np.empty(len(x), dtype=object)
    for k, cell in enumerate(sorted(members.values(), key=min)):
        region[cell] = f"r{k}"
    return pd.Series(region, index=cells["cell_id"], name="region_id")
