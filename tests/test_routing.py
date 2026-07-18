"""
Tests for route_after_critic — the function that decides whether the
graph loops back to retrieve, gives up gracefully, or responds.

These are pure unit tests: no LLM calls, no vector store, no network.
They exist because this routing function IS the self-healing behavior —
if it's wrong, the whole project's premise is wrong, so it needs direct
test coverage independent of everything else.
"""

import pytest
from nodes_loop_control import route_after_critic


def make_state(verdict, retry_count, max_retries=2):
    return {
        "critic_verdict": verdict,
        "retry_count": retry_count,
        "max_retries": max_retries,
    }


def test_grounded_always_responds_regardless_of_retry_count():
    state = make_state("grounded", retry_count=0)
    assert route_after_critic(state) == "respond"

    # Even at the retry ceiling, a grounded verdict should still respond,
    # not fall back — grounded is grounded.
    state = make_state("grounded", retry_count=2, max_retries=2)
    assert route_after_critic(state) == "respond"


def test_ungrounded_with_retries_remaining_reformulates():
    state = make_state("ungrounded", retry_count=0, max_retries=2)
    assert route_after_critic(state) == "reformulate_query"

    state = make_state("ungrounded", retry_count=1, max_retries=2)
    assert route_after_critic(state) == "reformulate_query"


def test_insufficient_context_with_retries_remaining_reformulates():
    state = make_state("insufficient_context", retry_count=0, max_retries=2)
    assert route_after_critic(state) == "reformulate_query"


def test_ungrounded_at_retry_ceiling_falls_back():
    state = make_state("ungrounded", retry_count=2, max_retries=2)
    assert route_after_critic(state) == "fallback"


def test_insufficient_context_at_retry_ceiling_falls_back():
    state = make_state("insufficient_context", retry_count=2, max_retries=2)
    assert route_after_critic(state) == "fallback"


def test_retry_count_exceeding_max_still_falls_back():
    """
    Defensive test: retry_count should never exceed max_retries in normal
    operation, but if it somehow does (e.g. a bug elsewhere increments it
    twice), routing must still terminate rather than loop forever.
    """
    state = make_state("ungrounded", retry_count=5, max_retries=2)
    assert route_after_critic(state) == "fallback"


def test_zero_max_retries_falls_back_immediately_on_first_failure():
    """max_retries=0 should mean 'no retries at all' — straight to fallback."""
    state = make_state("ungrounded", retry_count=0, max_retries=0)
    assert route_after_critic(state) == "fallback"


@pytest.mark.parametrize("verdict", ["ungrounded", "insufficient_context"])
def test_boundary_retry_count_equals_max_retries_minus_one_still_retries(verdict):
    """The last allowed retry should still go to reformulate, not fallback."""
    state = make_state(verdict, retry_count=1, max_retries=2)
    assert route_after_critic(state) == "reformulate_query"
