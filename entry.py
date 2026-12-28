import json
import math
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree, distance_matrix
from scipy.sparse.csgraph import minimum_spanning_tree


TARGET = 0.77
CELL = 1.20
RADIUS = 0.975
PENALTY = 1.25


def backbone(peaks, goal=1.35):
    n = len(peaks)
    D = distance_matrix(peaks, peaks)
    if n < 3:
        return [(peaks[0], peaks[1])] if n == 2 else []
    M = minimum_spanning_tree(D).tocoo()
    edges = {tuple(sorted((int(a), int(b)))) for a, b in zip(M.row, M.col)}
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges)
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    while True:
        bridges = list(nx.bridges(G))
        if not bridges:
            break
        sides = np.zeros((len(bridges), n), dtype=bool)
        weights = np.empty(len(bridges))
        for i, (a, b) in enumerate(bridges):
            weights[i] = D[a, b]
            G.remove_edge(a, b)
            sides[i, list(nx.node_connected_component(G, a))] = True
            G.add_edge(a, b)
        best_score, best_pair = 0, None
        for a, b in pairs:
            if (a, b) in edges or D[a, b] < 1e-10:
                continue
            score = weights[sides[:, a] != sides[:, b]].sum() / D[a, b]
            if score > best_score:
                best_score, best_pair = score, (a, b)
        if best_pair is None:
            break
        edges.add(best_pair)
        G.add_edge(*best_pair)

    P = np.full((n, n), np.inf)
    np.fill_diagonal(P, 0)
    for a, b in edges:
        P[a, b] = P[b, a] = D[a, b]
    for k in range(n):
        P = np.minimum(P, P[:, k, None] + P[None, k, :])
    u, v = np.triu_indices(n, 1)
    denom = np.maximum(D[u, v], 1e-9)
    for _ in range(n * 2):
        if np.mean(P[u, v] / denom) <= goal:
            break
        best_score, best_pair = 0, None
        for a, b in pairs:
            if (a, b) in edges or D[a, b] < 1e-10:
                continue
            new = np.minimum(P, np.minimum(P[:, a, None] + D[a, b] + P[None, b, :],
                                           P[:, b, None] + D[a, b] + P[None, a, :]))
            gain = np.sum((P[u, v] - new[u, v]) / denom)
            score = gain / D[a, b]
            if score > best_score:
                best_score, best_pair = score, (a, b, new)
        if best_pair is None:
            break
        a, b, P = best_pair
        edges.add((a, b))
    G.add_edges_from(edges)
    for a, b in sorted(edges, key=lambda e: (-D[e[0], e[1]], e)):
        G.remove_edge(a, b)
        if list(nx.bridges(G)) or not nx.is_connected(G):
            G.add_edge(a, b)
            continue
        Q = np.full((n, n), np.inf)
        np.fill_diagonal(Q, 0)
        for i, j in G.edges:
            Q[i, j] = Q[j, i] = D[i, j]
        for k in range(n):
            Q = np.minimum(Q, Q[:, k, None] + Q[None, k, :])
        if np.mean(Q[u, v] / denom) <= goal:
            edges.remove((a, b))
        else:
            G.add_edge(a, b)
    return [(peaks[a].copy(), peaks[b].copy()) for a, b in sorted(edges)]


def targets(xy, weight):
    cells = np.floor((xy + 31) / CELL).astype(int)
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    total = np.bincount(inverse, weights=weight)
    p = np.column_stack([np.bincount(inverse, weights=weight * xy[:, d]) / total for d in range(2)])
    return p


def nearest(points, a, b):
    direction = b - a
    norm = float(direction @ direction)
    if norm < 1e-16:
        return np.broadcast_to(a, points.shape), np.zeros(len(points))
    t = np.clip((points - a) @ direction / norm, 0, 1)
    return a + t[:, None] * direction, t


def grow(people, peaks):
    xy, weight = people[:, :2], people[:, 2]
    candidates = targets(xy, weight)
    segments = backbone(peaks)
    attachments = []
    closest = np.zeros_like(candidates)
    closest_t = np.zeros(len(candidates))
    closest_s = np.zeros(len(candidates), dtype=int)
    dist2 = np.full(len(candidates), np.inf)
    covered = np.zeros(len(xy), dtype=bool)
    tree = cKDTree(xy)

    def update(s, a, b):
        proj, t = nearest(candidates, a, b)
        d = ((candidates - proj) ** 2).sum(axis=1)
        better = d < dist2
        dist2[better] = d[better]
        closest[better] = proj[better]
        closest_t[better] = t[better]
        closest_s[better] = s
        mid = (a + b) / 2
        radius = math.sqrt(float(((a - b) ** 2).sum())) / 2 + RADIUS
        ids = np.asarray(tree.query_ball_point(mid, radius), dtype=int)
        if len(ids):
            q, _ = nearest(xy[ids], a, b)
            covered[ids[((xy[ids] - q) ** 2).sum(axis=1) <= RADIUS ** 2]] = True

    for s, (a, b) in enumerate(segments):
        update(s, a, b)
    total = weight.sum()
    for _ in range(1800):
        if weight[covered].sum() >= TARGET * total:
            break
        active = np.flatnonzero(dist2 > 0.04)
        if not len(active):
            break
        starts = closest[active]
        ends = candidates[active]
        lengths = np.sqrt(dist2[active])
        mids = (starts + ends) / 2
        neighborhoods = tree.query_ball_point(mids, lengths / 2 + RADIUS)
        best_score, best_i = 0.0, -1
        for j, ids in enumerate(neighborhoods):
            if not ids:
                continue
            ids = np.asarray(ids, dtype=int)
            ids = ids[~covered[ids]]
            if not len(ids):
                continue
            points = xy[ids]
            direction = ends[j] - starts[j]
            t = np.clip(((points - starts[j]) @ direction) / dist2[active[j]], 0, 1)
            d = ((points - starts[j] - t[:, None] * direction) ** 2).sum(axis=1)
            gain = weight[ids[d <= RADIUS ** 2]].sum()
            score = gain / (lengths[j] + PENALTY)
            if score > best_score:
                best_score, best_i = score, j
        if best_i < 0:
            break
        i = active[best_i]
        a, b = closest[i].copy(), candidates[i].copy()
        attachments.append((int(closest_s[i]), float(closest_t[i])))
        segments.append((a, b))
        update(len(segments) - 1, a, b)
    return segments, attachments


def export(segments, attachments, peaks):
    cuts = [[] for _ in segments]
    for s, t in attachments:
        cuts[s].append(t)
    nodes, lookup, links = [], {}, set()

    def node(p):
        key = tuple(round(float(x), 8) for x in p)
        if key not in lookup:
            lookup[key] = len(nodes)
            nodes.append(list(key))
        return lookup[key]

    peak_ids = [node(p) for p in peaks]
    for (a, b), ts in zip(segments, cuts):
        ids = [node(a + t * (b - a)) for t in sorted(set([0.0, 1.0] + ts))]
        for u, v in zip(ids, ids[1:]):
            if u != v:
                links.add(tuple(sorted((u, v))))
    return {"nodes": nodes, "links": [list(e) for e in sorted(links)], "peaks": peak_ids}


def main():
    with open(sys.argv[1], encoding="utf-8") as f:
        city = json.load(f)
    people = np.asarray(city["people"], dtype=float)
    people = people[people[:, 2] > 0]
    peaks = np.asarray(city["peaks"], dtype=float)
    segments, attachments = grow(people, peaks)
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(export(segments, attachments, peaks), f, separators=(",", ":"))


if __name__ == "__main__":
    main()
