from itertools import combinations

import numpy as np
import pytest

from firewatch import EARTH, Choice, Land, mountains, peaks, picture, visible


def flat(shape=(40, 40), cell=100.0):
    return Land(np.zeros(shape), np.full(shape, 1 / np.prod(shape)), cell)


def test_flat_land_is_all_in_sight_up_to_the_reach():
    seen = visible(flat(), (20, 20), reach=1500)
    rows, columns = np.indices((40, 40))
    assert (seen == (np.hypot(rows - 20, columns - 20) * 100 <= 1500)).all()


def test_the_earth_is_round():
    """On open water, a tower and a column of smoke lose sight of each other at a known distance."""
    sea = flat((3, 400), cell=200.0)
    seen = visible(sea, (1, 0), tower=15, smoke=20, reach=1e9)[1]
    horizon = np.sqrt(2 * EARTH * 15) + np.sqrt(2 * EARTH * 20)
    assert seen.sum() * 200 == pytest.approx(horizon, rel=0.02)
    assert not seen[seen.sum() :].any()


def test_a_wall_hides_what_the_triangle_says():
    land = flat((3, 60), cell=10.0)
    land.height[:, 10] = 25  # 100 m away, 10 m above the eye of a 15 m tower
    seen = visible(land, (1, 0), tower=15, smoke=20)[1]
    # The line over the wall rises 10 m per 100 m. Smoke of 20 m is 5 m above the eye.
    assert seen[:11].all() and not seen[11:].any()
    seen = visible(land, (1, 0), tower=15, smoke=45)[1]
    assert seen[:30].all() and not seen[31:].any()  # 30 m above the eye is reached at 300 m


def test_seeing_works_in_both_directions():
    """With equal heights, a sees b if b sees a. The steps along the line differ, so a few cells at
    the edge of a shadow may not agree."""
    land = mountains(40, 3)
    rng, same = np.random.default_rng(0), []
    spots = [tuple(int(v) for v in rng.integers(40, size=2)) for _ in range(40)]
    seen = {s: visible(land, s, tower=10, smoke=10, reach=1e9) for s in spots}
    for a, b in combinations(spots, 2):
        same.append(seen[a][b] == seen[b][a])
    assert np.mean(same) > 0.97


@pytest.mark.parametrize("credit", [(1.0,), (0.7, 0.3), (0.5, 0.3, 0.2)])
@pytest.mark.parametrize("seed", range(8))
def test_against_all_sets(seed, credit):
    rng = np.random.default_rng(seed)
    choice = Choice(rng.random((14, 60)) < 0.25, rng.dirichlet(np.ones(60)), credit)
    best = max(choice.worth(s) for s in combinations(range(14), 4))
    greedy = choice.greedy(4)
    swapped = choice.swap(greedy)
    assert (1 - 1 / np.e) * best <= choice.worth(greedy) <= choice.worth(swapped) <= best + 1e-9
    limit = choice.limit(4, choice.worth(swapped))
    assert best - 1e-6 <= limit <= 1.15 * best


def test_worth_by_hand():
    choice = Choice(np.array([[1, 1, 0], [0, 1, 1]], bool), np.array([0.5, 0.3, 0.2]))
    assert choice.worth([0]) == pytest.approx(0.7 * 0.8)
    assert choice.worth([0, 1]) == pytest.approx(0.7 * 1.0 + 0.3 * 0.3)
    assert choice.gains([0])[1] == pytest.approx(0.7 * 0.2 + 0.3 * 0.3)
    with pytest.raises(ValueError):
        Choice(np.ones((2, 2), bool), np.ones(2), (0.3, 0.7))


def test_no_lookout_is_chosen_twice():
    """Even if no other place adds anything. A second tower at the same place gives no second side."""
    choice = Choice(np.array([[1, 1], [0, 0], [0, 0]], bool), np.array([0.5, 0.5]))
    for chosen in (choice.greedy(2), choice.swap([0, 1])):
        assert len(set(chosen)) == 2
        assert choice.worth(chosen) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        choice.greedy(4)


def test_peaks_keep_their_distance():
    land = mountains(40, 1)
    found = peaks(land, 4, apart=1500)
    assert land.height[found[0]] == land.height.max()
    assert all(np.hypot(a[0] - b[0], a[1] - b[1]) * 150 >= 1500 for a, b in combinations(found, 2))


def test_the_picture_is_a_png(tmp_path):
    land = mountains(30, 0)
    picture(land, peaks(land, 2), tmp_path / "map.png", scale=2)
    data = (tmp_path / "map.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[16:24] == b"\0\0\0<\0\0\0<"
