"""
Integration test: runs the ACTUAL compiled LangGraph end-to-end, with
only the external calls (LLM invokes, vector store search) mocked out.

This is the test that proves the self-healing LOOP itself works — that
retrieve -> generate -> critic -> reformulate -> retrieve really does
cycle correctly and terminates, not just that each node is individually
correct in isolation (that's what test_nodes.py / test_routing.py cover).
"""

import uuid
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document

import nodes_retrieve_generate as ng
import nodes_critic as nc
import nodes_loop_control as nl
from graph import build_graph


FAKE_DOC = Document(page_content="Refunds within 30 days.", metadata={"source": "refund_policy.txt"})


def _initial_state(question="What is the refund window?", max_retries=2, max_llm_calls=20):
    return {
        "question": question,
        "current_query": question,
        "retrieved_docs": [],
        "answer": "",
        "critic_verdict": None,
        "critic_reasoning": "",
        "unsupported_claims": [],
        "retry_count": 0,
        "max_retries": max_retries,
        "total_llm_calls": 0,
        "max_llm_calls": max_llm_calls,
        "final_response": "",
        "grounded": False,
        "error": None,
        "history": [],
    }


def test_graph_succeeds_on_first_attempt_when_critic_approves():
    """Happy path: retrieve -> generate -> critic(grounded) -> respond, no loop."""
    graph = build_graph()

    fake_answer = MagicMock(content="You get a refund within 30 days.")
    fake_verdict = MagicMock(verdict="grounded", reasoning="Matches context.", unsupported_claims=[])

    with patch.object(ng, "_vs") as mock_vs, \
         patch.object(ng, "invoke_with_retry", return_value=fake_answer), \
         patch.object(nc, "invoke_with_retry", return_value=fake_verdict):

        mock_vs.return_value.similarity_search.return_value = [FAKE_DOC]

        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        result = graph.invoke(_initial_state(), config=config)

    assert result["grounded"] is True
    assert "You get a refund within 30 days." in result["final_response"]
    assert len(result["history"]) == 1  # only one attempt needed
    assert result["retry_count"] == 0   # never had to retry


def test_graph_loops_once_then_succeeds():
    """
    First critic call rejects (ungrounded) -> reformulate -> retrieve again
    -> second critic call approves -> respond. Proves the loop-back edge
    (reformulate_query -> retrieve) actually executes.
    """
    graph = build_graph()

    fake_answer = MagicMock(content="Some answer.")
    fake_reformulated_query = MagicMock(content="refund eligibility window")

    # First critic call: ungrounded. Second: grounded.
    verdict_sequence = [
        MagicMock(verdict="ungrounded", reasoning="Not supported.", unsupported_claims=["made up detail"]),
        MagicMock(verdict="grounded", reasoning="Now supported.", unsupported_claims=[]),
    ]

    with patch.object(ng, "_vs") as mock_vs, \
         patch.object(ng, "invoke_with_retry", return_value=fake_answer), \
         patch.object(nc, "invoke_with_retry", side_effect=verdict_sequence), \
         patch.object(nl, "invoke_with_retry", return_value=fake_reformulated_query):

        mock_vs.return_value.similarity_search.return_value = [FAKE_DOC]

        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        result = graph.invoke(_initial_state(), config=config)

    assert result["grounded"] is True
    assert result["retry_count"] == 1
    assert len(result["history"]) == 2  # two attempts logged
    assert result["current_query"] == "refund eligibility window"  # reformulation took effect


def test_graph_exhausts_retries_and_falls_back():
    """Critic rejects every time -> loop runs until max_retries -> fallback, not infinite loop."""
    graph = build_graph()

    fake_answer = MagicMock(content="A hallucinated answer.")
    fake_reformulated_query = MagicMock(content="rephrased query")
    always_ungrounded = MagicMock(verdict="ungrounded", reasoning="Never supported.", unsupported_claims=["x"])

    with patch.object(ng, "_vs") as mock_vs, \
         patch.object(ng, "invoke_with_retry", return_value=fake_answer), \
         patch.object(nc, "invoke_with_retry", return_value=always_ungrounded), \
         patch.object(nl, "invoke_with_retry", return_value=fake_reformulated_query):

        mock_vs.return_value.similarity_search.return_value = [FAKE_DOC]

        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        result = graph.invoke(_initial_state(max_retries=2), config=config)

    assert result["grounded"] is False
    assert result["retry_count"] == 2  # stopped exactly at the cap, not beyond
    assert len(result["history"]) == 3  # initial attempt + 2 retries
    assert "don't have enough verified information" in result["final_response"]
