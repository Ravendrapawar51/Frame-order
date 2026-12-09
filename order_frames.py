#!/usr/bin/env python3
"""Guess the temporal order of a directory of shuffled PNG frames."""

import sys
from pathlib import Path

import cv2
import numpy as np


_FEATURE_SIZE = (96, 54)
_CANDIDATES_PER_FRAME = 10


def _read_frames(directory):
    paths = sorted(
        (path for path in Path(directory).iterdir()
         if path.is_file() and path.suffix.lower() == ".png"),
        key=lambda path: path.name,
    )
    if not paths:
        raise ValueError(f"No PNG frames found in {directory}")

    frames = []
    expected_shape = None
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read PNG frame: {path.name}")
        if expected_shape is None:
            expected_shape = image.shape
        elif image.shape != expected_shape:
            raise ValueError(f"Frame dimensions differ: {path.name}")
        frames.append(image)
    return paths, frames


def _normalized(vector):
    vector = vector.astype(np.float32, copy=False)
    vector = vector - vector.mean()
    norm = np.linalg.norm(vector)
    if norm > 1e-8:
        vector = vector / norm
    return vector


def _visual_similarities(frames):
    gray_features = []
    pixel_features = []
    for frame in frames:
        small = cv2.resize(frame, _FEATURE_SIZE, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        pixel_features.append(gray.reshape(-1).astype(np.float32) / 255.0)
        gray_features.append(_normalized(gray.reshape(-1)))

    gray_matrix = np.stack(gray_features)
    pixel_matrix = np.stack(pixel_features)
    similarities = 0.25 * (gray_matrix @ gray_matrix.T)
    for index, pixels in enumerate(pixel_matrix):
        similarities[index] += 0.75 * (
            1.0 - np.abs(pixel_matrix - pixels).mean(axis=1)
        )
    np.fill_diagonal(similarities, -1.0)
    return similarities


def _candidate_edges(similarities, frames):
    count = len(frames)
    if count < 2:
        return []

    k = min(_CANDIDATES_PER_FRAME, count - 1)
    candidates = set()
    for index, row in enumerate(similarities):
        nearest = np.argpartition(row, -k)[-k:]
        for other in nearest:
            if other != index:
                candidates.add((min(index, int(other)), max(index, int(other))))

    orb = cv2.ORB_create(nfeatures=200)
    descriptors = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, desc = orb.detectAndCompute(gray, None)
        descriptors.append(desc)

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    edges = []
    for left, right in candidates:
        visual = float(similarities[left, right])
        first, second = descriptors[left], descriptors[right]
        if first is None or second is None or min(len(first), len(second)) < 2:
            score = visual
        else:
            matches = matcher.knnMatch(first, second, k=2)
            good = sum(
                1 for pair in matches
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
            )
            feature_score = min(1.0, good / min(len(first), len(second)) / 0.35)
            score = 0.98 * visual + 0.02 * feature_score
        edges.append((score, left, right))
    edges.sort(reverse=True)
    return edges


class _DisjointSet:
    def __init__(self, size):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, first, second):
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root == second_root:
            return False
        if self.rank[first_root] < self.rank[second_root]:
            first_root, second_root = second_root, first_root
        self.parent[second_root] = first_root
        if self.rank[first_root] == self.rank[second_root]:
            self.rank[first_root] += 1
        return True


def _sequence(similarities, candidate_edges):
    count = similarities.shape[0]
    if count == 1:
        return [0]

    links = [[] for _ in range(count)]
    degree = [0] * count
    components = _DisjointSet(count)
    component_count = count

    def add_edge(left, right):
        nonlocal component_count
        if degree[left] >= 2 or degree[right] >= 2:
            return False
        if not components.union(left, right):
            return False
        component_count -= 1
        links[left].append(right)
        links[right].append(left)
        degree[left] += 1
        degree[right] += 1
        return True

    for _, left, right in candidate_edges:
        add_edge(left, right)

    if component_count > 1:
        endpoints = [index for index in range(count) if degree[index] < 2]
        fallback_edges = []
        for offset, left in enumerate(endpoints):
            for right in endpoints[offset + 1:]:
                if components.find(left) != components.find(right):
                    fallback_edges.append((float(similarities[left, right]), left, right))
        fallback_edges.sort(reverse=True)
        for _, left, right in fallback_edges:
            add_edge(left, right)
            if component_count == 1:
                break

    endpoints = [index for index in range(count) if degree[index] < 2]
    if not endpoints:
        raise RuntimeError("Could not construct an open frame sequence")

    ordered = []
    previous = -1
    current = min(endpoints)
    while current != -1:
        ordered.append(current)
        next_nodes = [node for node in links[current] if node != previous]
        previous, current = current, next_nodes[0] if next_nodes else -1

    if len(ordered) != count:
        raise RuntimeError("Could not connect all frames into one sequence")
    return ordered


def order_frames(directory):
    paths, frames = _read_frames(directory)
    similarities = _visual_similarities(frames)
    candidates = _candidate_edges(similarities, frames)
    return [paths[index].name for index in _sequence(similarities, candidates)]


def main(argv):
    directory = argv[1] if len(argv) == 2 else "/frames"
    if len(argv) > 2:
        raise ValueError("Usage: order_frames.py [frames-directory]")
    for name in order_frames(directory):
        print(name)


if __name__ == "__main__":
    try:
        main(sys.argv)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"frame-order: {error}", file=sys.stderr)
        sys.exit(1)
