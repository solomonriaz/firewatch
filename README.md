# firewatch

[![tests](https://github.com/solomonriaz/firewatch/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/firewatch/actions/workflows/tests.yml)

Finds good places for wildfire lookouts on a mountain map. A lookout sees smoke only if no ridge is in the way, and two of them are needed to tell where the smoke is. On eight made-up maps, six well-placed lookouts covered 97% of the places where fires are likely to start, and 83% of them from two sides. Six lookouts on the highest peaks covered 74% and 58%.

![A shaded map with six lookouts. Green is seen by two of them, yellow by one, red by none.](example.png)

Green is seen by two or more lookouts, yellow by one, red by none.

```python
import numpy as np

from firewatch import Choice, mountains, visible

land = mountains(size=60, seed=1)
places = [(r, c) for r in range(2, 60, 6) for c in range(2, 60, 6)]
choice = Choice(np.stack([visible(land, p) for p in places]), land.risk)
lookouts = choice.swap(choice.greedy(4))
worth = choice.worth(lookouts)
print(round(worth, 3), "of at most", round(choice.limit(4, worth), 3))  # 0.938 of at most 0.942
```

## Inspired by Anduril

Anduril [works on wildfires](https://www.anduril.com/news/korean-air-and-anduril-explore-solutions-to-global-wildfire-response): it wants to bring the data of many sensors together and alert someone as soon as a fire breaks out. I like that goal a lot. Before any sensor can do that, somebody has to decide where to put it, and this project is about that step.

This is an independent project. It is not affiliated with Anduril and uses nothing of theirs.

## How it works

- **What a lookout sees.** `visible` follows the line from the tower to every cell of the map and remembers the steepest ground on the way. Smoke is visible if it rises above that. The curve of the earth and the bending of light in the air are included, and a test checks the distance to the horizon.
- **What it is worth.** Being seen once earns 70% of a cell's fire risk, and a second lookout earns the other 30%. You can change that.
- **Choosing.** Start with nothing and always add the best next place. Then move single lookouts as long as that helps.
- **How good is that?** `limit` computes a number that no set of lookouts can beat, whichever way it was found. It is Lagrange's dual of the problem.

## Results

From `results.json`, written by `python benchmark.py`. Eight maps of 15 by 15 km, about 300 candidate places each. The last column compares the result with the limit.

| Lookouts | How they were chosen | Seen | Seen by two | At least this good |
|---|---|---|---|---|
| 3 | at random | 53% | 19% | 55% |
| 3 | highest peaks | 59% | 37% | 65% |
| 3 | greedy and swaps | **89%** | **56%** | 99.9% |
| 6 | at random | 64% | 28% | 57% |
| 6 | highest peaks | 74% | 58% | 74% |
| 6 | greedy and swaps | **97%** | **83%** | 99.5% |
| 10 | at random | 86% | 59% | 79% |
| 10 | highest peaks | 80% | 69% | 78% |
| 10 | greedy and swaps | **99%** | **95%** | 99.4% |

The highest peaks are a bad choice. They stand next to each other and look at the same valleys. With ten lookouts, random places were better.

The simple greedy choice was already within 1% of the limit, and the swaps added very little. For this problem the hard part is knowing what each place can see.

## Run it

```
git clone https://github.com/solomonriaz/firewatch
cd firewatch
pip install -e ".[dev]"
pytest
python benchmark.py
```

## Limitations

- The maps are made up. Real height data can be used as an array, but I have not tried that.
- Trees, haze and night are missing. `reach` cuts off everything beyond 15 km.
- Where fires start is made up as well.

## License

MIT, for the code in this repository.
