import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sketch import SHAPES, Recogniser, distance, make_doodle, prepare, resample  # noqa: E402


def test_resample_gives_32_points_evenly_spaced_along_the_stroke():
    pts = resample([(0, 0), (10, 0), (10, 30)])
    gaps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    # spacing is equal *along the path*; only the one gap that cuts across the corner is shorter
    assert len(pts) == 32 and np.sum(~np.isclose(gaps, 40 / 31)) <= 1


def test_position_and_size_do_not_matter():
    sq = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
    big = [(x * 50 + 300, y * 50 + 70) for x, y in sq]
    assert distance(prepare(sq), prepare(big)) < 1e-6


def test_start_point_and_direction_do_not_matter():
    sq = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
    other = [(1, 1), (1, 0), (0, 0), (0, 1), (1, 1)]          # starts elsewhere, goes the other way
    with_inv = distance(prepare(sq), prepare(other))
    without = distance(prepare(sq), prepare(other), invariant=False)
    assert with_inv < 0.1 and without > 5 * with_inv


def test_learns_from_one_example_per_shape():
    rng = random.Random(1)
    r = Recogniser()
    for s in SHAPES:
        r.add(s, make_doodle(s, rng))
    test = [(s, make_doodle(s, rng)) for s in SHAPES for _ in range(5)]
    assert np.mean([r.predict(p) == s for s, p in test]) > 0.7


def test_scores_are_probabilities():
    rng = random.Random(2)
    r = Recogniser()
    for s in SHAPES:
        r.add(s, make_doodle(s, rng))
    sc = r.scores(make_doodle("star", rng))
    assert abs(sum(sc.values()) - 1) < 1e-9
