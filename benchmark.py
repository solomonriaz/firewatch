"""Lookouts on eight made-up maps, chosen in four ways. Writes results.json and example.png."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from firewatch import Choice, mountains, peaks, picture, visible

SIZE, MAPS, COUNTS = 100, 8, (3, 6, 10)


def sites(land, seed):
    """Candidates: 250 random places and the 50 best peaks."""
    rng = np.random.default_rng(seed)
    places = {tuple(int(v) for v in rng.integers(SIZE, size=2)) for _ in range(250)}
    return sorted(places | set(peaks(land, 50, apart=600)))


def run(seed):
    land = mountains(SIZE, seed)
    candidates = sites(land, seed)
    choice = Choice(np.stack([visible(land, s) for s in candidates]), land.risk)
    where = {s: i for i, s in enumerate(candidates)}
    rng, rows = np.random.default_rng(seed + 100), []
    for count in COUNTS:
        ways = {
            "random": rng.choice(len(candidates), count, replace=False).tolist(),
            "highest peaks": [where[p] for p in peaks(land, count, apart=600)],
            "greedy": choice.greedy(count),
        }
        ways["greedy and swaps"] = choice.swap(ways["greedy"])
        limit = choice.limit(count, choice.worth(ways["greedy and swaps"]))
        for name, chosen in ways.items():
            seen = choice.sees[chosen].sum(axis=0)
            rows.append((count, name, choice.worth(chosen), float(choice.risk @ (seen > 0)), float(choice.risk @ (seen > 1)), choice.worth(chosen) / limit))  # fmt: skip
        if seed == 0 and count == 6:
            picture(land, [candidates[i] for i in chosen], "example.png")
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        found = list(pool.map(run, range(MAPS)))
    table = []
    for rows in zip(*found):
        count, name = rows[0][:2]
        worth, once, twice, share = (
            round(float(np.mean([r[i] for r in rows])), 3) for i in range(2, 6)
        )
        table.append({"lookouts": count, "way": name, "worth": worth, "seen_once": once, "seen_twice": twice, "share_of_limit": share})  # fmt: skip
        print(table[-1])
    with open("results.json", "w") as file:
        json.dump(table, file, indent=2)
