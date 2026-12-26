"""Repair: greedy choice of the clues to hide (minimal hitting set, task #7).

Every guess g relies on a set of clue regions C(g); hiding any one of them
defeats g. We want few hidden regions H such that every guess loses at least
one clue (H ∩ C(g) is not empty). Finding the smallest H exactly is the Hitting
Set problem, which is hard in general; the prototype uses the greedy rule:

    while some guess is not defeated:
        hide the region that defeats the most remaining guesses

Regions the sharing purpose needs are never hidden. A guess whose clues are all
needed regions cannot be defeated: it is returned as a conflict (a warning for
the user), not hidden.
"""

from __future__ import annotations

from collections.abc import Collection

from sharesafe.contracts import Guess


def choose_clues(guesses: list[Guess], hideable: Collection[str],
                 keep_if_tied: Collection[str] = ()) -> tuple[list[str], list[Guess]]:
    """Return (regions to hide, in the order chosen; guesses that are conflicts).

    hideable:     visible regions the repair may hide (everything except needed fields).
    keep_if_tied: regions to keep visible when they tie with another region
                  (e.g. a greeting, whose first name the scenario allows).
    Remaining ties go to the region that appears first in the guesses, so the
    result is the same on every run.
    """
    conflicts: list[Guess] = []
    remaining: list[Guess] = []
    for g in guesses:
        (remaining if any(c in hideable for c in g.clue_ids) else conflicts).append(g)

    # First-appearance order of every hideable region, for deterministic ties.
    order = {}
    for g in remaining:
        for c in g.clue_ids:
            if c in hideable and c not in order:
                order[c] = len(order)

    to_hide: list[str] = []
    while remaining:
        def score(region: str) -> tuple[int, int, int]:
            defeats = sum(1 for g in remaining if region in g.clue_ids)
            # Bigger is better: most guesses defeated, then not a region to keep, then earliest.
            return (defeats, region not in keep_if_tied, -order[region])
        candidates = [r for r in order if r not in to_hide]
        best = max(candidates, key=score)
        to_hide.append(best)
        remaining = [g for g in remaining if best not in g.clue_ids]
    return to_hide, conflicts
