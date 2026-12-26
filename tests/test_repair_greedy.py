"""Repair: greedy choice of clues to hide (minimal hitting set, task #7)."""

from sharesafe.contracts import Guess
from sharesafe.repair.greedy import choose_clues


def guess(mask_id, *clue_ids, route="id_check_digit", value="123456782"):
    return Guess(target_mask_id=mask_id, target_type="national_id", value=value,
                 clue_ids=clue_ids, route=route)


def test_one_clue_per_guess_when_nothing_is_shared():
    g1, g2 = guess("m1", "a"), guess("m2", "b")
    assert choose_clues([g1, g2], hideable={"a", "b"}) == (["a", "b"], [])


def test_the_clue_that_defeats_the_most_guesses_is_hidden_first():
    # b is in all three clue sets: hiding b alone defeats every guess
    guesses = [guess("m1", "a", "b"), guess("m2", "b", "c"), guess("m3", "b")]
    assert choose_clues(guesses, hideable={"a", "b", "c"}) == (["b"], [])


def test_a_needed_region_is_never_hidden():
    # n is needed by the sharing purpose: the guess is defeated through x instead
    assert choose_clues([guess("m1", "n", "x")], hideable={"x"}) == (["x"], [])


def test_a_guess_that_only_needed_regions_could_defeat_is_a_conflict():
    g = guess("m1", "n")
    assert choose_clues([g], hideable={"x"}) == ([], [g])


def test_on_a_tie_a_region_to_keep_stays_visible():
    # greeting + username: hiding either defeats the name guess; the greeting is kept
    g = guess("m1", "greeting", "username", route="full_name", value="דנה כהן")
    hide, conflicts = choose_clues([g], hideable={"greeting", "username"}, keep_if_tied={"greeting"})
    assert (hide, conflicts) == (["username"], [])


def test_a_region_to_keep_is_still_hidden_when_it_is_the_only_way():
    g = guess("m1", "greeting", route="full_name", value="דנה כהן")
    assert choose_clues([g], hideable={"greeting"}, keep_if_tied={"greeting"}) == (["greeting"], [])


def test_ties_otherwise_follow_the_order_clues_first_appear():
    # the canonical screenshot: ID guess (customer number), then name guess (greeting, username)
    guesses = [guess("m1", "customer"),
               guess("m2", "greeting", "username", route="full_name", value="דנה כהן")]
    hide, _ = choose_clues(guesses, hideable={"customer", "greeting", "username"}, keep_if_tied={"greeting"})
    assert hide == ["customer", "username"]


def test_no_guesses_nothing_to_hide():
    assert choose_clues([], hideable={"a"}) == ([], [])
