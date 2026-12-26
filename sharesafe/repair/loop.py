"""Repair loop: attack, hide the chosen clues, attack again, until no guess is left (task #7).

Each round:
1. run every route on the current view;
2. ignore guesses aimed at masks this repair added itself: the system knows
   what it hid there (e.g. a username), so they are not hidden protected fields;
3. choose the clues to hide with the greedy hitting set, never a needed field;
4. hide them (opaque, uniform width) and start the next round.
The loop stops when a round finds nothing more to hide. Guesses that only a
needed field could defeat become conflicts: a warning, never a hidden field.

Never reads ground truth (rule 1): it works only on the attacker's view and
the sharing scenario.
"""

from __future__ import annotations

from dataclasses import dataclass

from sharesafe.attack.engine import run_attack
from sharesafe.attack.routes.full_name import first_name_from_greeting
from sharesafe.contracts import AttackerView, Guess, Scenario
from sharesafe.repair.explain import conflict_explanation, explanation_for
from sharesafe.repair.greedy import choose_clues
from sharesafe.repair.hide import hide

MAX_ROUNDS = 10  # every round hides at least one visible region, so this is never reached in practice


@dataclass(frozen=True)
class HiddenRegion:
    region_id: str
    route: str        # route of the first guess this region defeated
    explanation: str  # one Hebrew sentence for the user


@dataclass(frozen=True)
class Conflict:
    guess: Guess
    explanation: str


@dataclass(frozen=True)
class RepairResult:
    view: AttackerView                 # what the attacker sees after the repair
    hidden: tuple[HiddenRegion, ...]   # extra masks, in the order they were added
    conflicts: tuple[Conflict, ...]    # guesses left visible on purpose, with a warning
    rounds: int                        # rounds that hid something


def repair(view: AttackerView, scenario: Scenario) -> RepairResult:
    current = view
    hidden: list[HiddenRegion] = []
    conflicts: list[Conflict] = []
    added: set[str] = set()

    for rounds in range(MAX_ROUNDS):
        guesses = [g for g in run_attack(current) if g.target_mask_id not in added]
        hideable = {t.id for t in current.texts if t.field_type not in scenario.needed}
        # On a tie, keep greetings visible, but only while the scenario allows the
        # first name (customer service, option A); a scenario that protects it keeps nothing.
        greetings = set()
        if "first_name" not in scenario.protected:
            greetings = {t.id for t in current.texts if first_name_from_greeting(t.text) is not None}

        to_hide, new_conflicts = choose_clues(guesses, hideable, keep_if_tied=greetings)
        for g in new_conflicts:
            if all(c.guess != g for c in conflicts):
                conflicts.append(Conflict(guess=g, explanation=conflict_explanation()))
        if not to_hide:
            return RepairResult(current, tuple(hidden), tuple(conflicts), rounds)

        for region_id in to_hide:
            route = next(g.route for g in guesses if region_id in g.clue_ids)
            hidden.append(HiddenRegion(region_id, route, explanation_for(route)))
        current = hide(current, to_hide)
        added.update(to_hide)

    raise RuntimeError(f"repair did not finish within {MAX_ROUNDS} rounds")
