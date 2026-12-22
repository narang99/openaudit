"""The change in accuracy between two arms scored on the same items, with a paired standard error.

- Per item, the difference is ablated minus intact correctness: -1, 0 or +1.
- The change is its mean; the paired SEM is its sample standard deviation over sqrt(n). Goodfire reports ±1.96 SEM.
- All values are percentage points.
"""

import math

from pydantic import BaseModel


class Change(BaseModel):
    n: int
    intact: float
    ablated: float
    change: float
    sem: float

    @property
    def significant(self) -> bool:
        return abs(self.change) > 1.96 * self.sem


def paired_change(intact: list[bool], ablated: list[bool]) -> Change:
    assert len(intact) == len(ablated) > 1, "both arms must score the same items"
    n = len(intact)
    diffs = [int(a) - int(i) for i, a in zip(intact, ablated)]
    mean = sum(diffs) / n
    variance = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    return Change(
        n=n,
        intact=100 * sum(intact) / n,
        ablated=100 * sum(ablated) / n,
        change=100 * mean,
        sem=100 * math.sqrt(variance / n),
    )
