"""
Tests for generate_node and critic_node with the underlying LLM call
mocked out. These verify state plumbing (call counting, budget checks,
history logging) — not model output quality.
"""

import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document

from llm_utils import LLMCallBudgetExceeded


def make_base_state(**overrides):
    state = {
        "question": "What is the refund window?",
        "current_query": "refund window",
        "retrieved_docs": [
            Document(page_content="Refunds within 30 days.", metadata={"source": "refund_policy.txt"})
        ],
        "answer": "",
        "total_llm_calls": 0,
        "max_llm_calls": 20,
        "history": [],
    }
    state.update(overrides)
    return state


def test_generate_node_increments_call_count():
    import nodes_retrieve_generate as ng

    fake_response = MagicMock()
    fake_response.content = "You can get a refund within 30 days."

    with patch.object(ng, "invoke_with_retry", return_value=fake_response) as mock_invoke:
        state = make_base_state()
        result = ng.generate_node(state)

    assert result["answer"] == "You can get a refund within 30 days."
    assert result["total_llm_calls"] == 1
    mock_invoke.assert_called_once()


def test_generate_node_respects_call_budget():
    import nodes_retrieve_generate as ng

    state = make_base_state(total_llm_calls=20, max_llm_calls=20)
    with pytest.raises(LLMCallBudgetExceeded):
        ng.generate_node(state)


def test_critic_node_parses_structured_verdict_and_logs_history():
    import nodes_critic as nc

    fake_verdict = MagicMock()
    fake_verdict.verdict = "grounded"
    fake_verdict.reasoning = "The answer matches the 30-day window in context."
    fake_verdict.unsupported_claims = []

    state = make_base_state(answer="You can get a refund within 30 days.")

    with patch.object(nc, "invoke_with_retry", return_value=fake_verdict) as mock_invoke:
        result = nc.critic_node(state)

    assert result["critic_verdict"] == "grounded"
    assert result["total_llm_calls"] == 1
    assert len(result["history"]) == 1
    assert result["history"][0]["verdict"] == "grounded"
    mock_invoke.assert_called_once()


def test_critic_node_respects_call_budget():
    import nodes_critic as nc

    state = make_base_state(total_llm_calls=20, max_llm_calls=20)
    with pytest.raises(LLMCallBudgetExceeded):
        nc.critic_node(state)


def test_critic_node_appends_to_existing_history_without_overwriting():
    import nodes_critic as nc

    fake_verdict = MagicMock()
    fake_verdict.verdict = "ungrounded"
    fake_verdict.reasoning = "Claim not found in context."
    fake_verdict.unsupported_claims = ["something invented"]

    prior_attempt = {
        "query_used": "old query",
        "answer": "old answer",
        "verdict": "ungrounded",
        "reasoning": "old reasoning",
    }
    state = make_base_state(answer="new answer", history=[prior_attempt])

    with patch.object(nc, "invoke_with_retry", return_value=fake_verdict):
        result = nc.critic_node(state)

    assert len(result["history"]) == 2
    assert result["history"][0] == prior_attempt
    assert result["history"][1]["answer"] == "new answer"
