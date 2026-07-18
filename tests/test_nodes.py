"""
Tests for individual node logic, with LLM calls mocked out. These verify
the DATA TRANSFORMATIONS each node does (state in -> state out), not the
quality of any actual model output — that requires a live API key and
can't be unit tested.
"""

import pytest
from langchain_core.documents import Document

from nodes_loop_control import fallback_node, respond_node, budget_exceeded_node
from llm_utils import check_call_budget, LLMCallBudgetExceeded


# ---------------------------------------------------------------------
# fallback_node
# ---------------------------------------------------------------------

def test_fallback_node_surfaces_last_attempt_answer():
    state = {
        "history": [
            {
                "query_used": "refund policy",
                "answer": "You get a full refund within 30 days.",
                "verdict": "ungrounded",
                "reasoning": "No mention of a 30-day window in context.",
            }
        ],
        "unsupported_claims": [],
    }
    result = fallback_node(state)
    assert result["grounded"] is False
    assert "You get a full refund within 30 days." in result["final_response"]


def test_fallback_node_surfaces_unsupported_claims_when_present():
    state = {
        "history": [
            {
                "query_used": "warranty coverage",
                "answer": "Water damage is covered under warranty.",
                "verdict": "ungrounded",
                "reasoning": "Context explicitly excludes water damage.",
            }
        ],
        "unsupported_claims": ["Water damage is covered under warranty."],
    }
    result = fallback_node(state)
    assert "could not be verified" in result["final_response"]
    assert "Water damage is covered under warranty." in result["final_response"]


def test_fallback_node_handles_empty_history_gracefully():
    """First-attempt retrieval returning nothing shouldn't crash the fallback."""
    state = {"history": [], "unsupported_claims": []}
    result = fallback_node(state)
    assert result["grounded"] is False
    assert "No relevant information" in result["final_response"]


# ---------------------------------------------------------------------
# respond_node
# ---------------------------------------------------------------------

def test_respond_node_appends_deduplicated_sorted_sources():
    state = {
        "answer": "Standard shipping is free over $50.",
        "retrieved_docs": [
            Document(page_content="...", metadata={"source": "shipping_policy.txt"}),
            Document(page_content="...", metadata={"source": "shipping_policy.txt"}),  # duplicate
            Document(page_content="...", metadata={"source": "refund_policy.txt"}),
        ],
    }
    result = respond_node(state)
    assert result["grounded"] is True
    # Sources should be deduplicated and sorted
    assert "refund_policy.txt, shipping_policy.txt" in result["final_response"]
    assert result["final_response"].count("shipping_policy.txt") == 1


def test_respond_node_handles_no_sources():
    state = {"answer": "some answer", "retrieved_docs": []}
    result = respond_node(state)
    assert result["final_response"] == "some answer"
    assert result["grounded"] is True


# ---------------------------------------------------------------------
# budget_exceeded_node
# ---------------------------------------------------------------------

def test_budget_exceeded_node_sets_error_field():
    result = budget_exceeded_node({})
    assert result["error"] == "llm_call_budget_exceeded"
    assert result["grounded"] is False
    assert "too many attempts" in result["final_response"]


# ---------------------------------------------------------------------
# check_call_budget
# ---------------------------------------------------------------------

def test_check_call_budget_allows_calls_within_budget():
    state = {"total_llm_calls": 5, "max_llm_calls": 20}
    check_call_budget(state)  # should not raise


def test_check_call_budget_raises_when_exceeded():
    state = {"total_llm_calls": 20, "max_llm_calls": 20}
    with pytest.raises(LLMCallBudgetExceeded):
        check_call_budget(state, calls_about_to_make=1)


def test_check_call_budget_raises_exactly_at_boundary():
    """19 used + 2 about to make > 20 max should raise (would total 21)."""
    state = {"total_llm_calls": 19, "max_llm_calls": 20}
    with pytest.raises(LLMCallBudgetExceeded):
        check_call_budget(state, calls_about_to_make=2)


def test_check_call_budget_allows_exact_boundary():
    """19 used + 1 about to make == 20 max should NOT raise."""
    state = {"total_llm_calls": 19, "max_llm_calls": 20}
    check_call_budget(state, calls_about_to_make=1)  # should not raise


def test_check_call_budget_uses_default_cap_when_missing():
    """If max_llm_calls isn't in state at all, should default to 20, not crash."""
    state = {"total_llm_calls": 25}
    with pytest.raises(LLMCallBudgetExceeded):
        check_call_budget(state)
