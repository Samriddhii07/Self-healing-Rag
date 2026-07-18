"""
Step 5: reformulate_query, fallback, respond nodes + the routing function
that decides where the graph goes after the critic runs.

This module is the "self-healing" logic: it's what turns a linear
retrieve->generate->done chain into a cycle that can retry itself.
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from state import RAGState
from llm_utils import invoke_with_retry, check_call_budget, _as_text

_reformulate_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0.3)


REFORMULATE_SYSTEM_PROMPT = """You rewrite search queries for a document retrieval \
system. The previous query failed to retrieve chunks that fully support an answer, \
or retrieved chunks that led to a hallucinated answer.

Given the original question, the query that was tried, and the critic's reasoning \
about what went wrong, write ONE improved search query. Try a different angle: \
broaden or narrow scope, use different terminology, or target the specific gap \
the critic identified. Return ONLY the new query text, nothing else."""


def reformulate_query_node(state: RAGState) -> dict:
    check_call_budget(state, calls_about_to_make=1)

    prompt = (
        f"Original question: {state['question']}\n"
        f"Query that was tried: {state['current_query']}\n"
        f"Critic's reasoning for rejection: {state['critic_reasoning']}\n"
        f"Unsupported claims flagged: {', '.join(state['unsupported_claims']) or 'none'}\n\n"
        f"Write the improved search query:"
    )
    response = invoke_with_retry(
        _reformulate_llm,
        [SystemMessage(content=REFORMULATE_SYSTEM_PROMPT), HumanMessage(content=prompt)],
    )
    new_query = _as_text(response.content).strip().strip('"')

    return {
        "current_query": new_query,
        "retry_count": state["retry_count"] + 1,
        "total_llm_calls": state.get("total_llm_calls", 0) + 1,
    }


def fallback_node(state: RAGState) -> dict:
    """Graceful degradation: retries exhausted or context genuinely insufficient."""
    message = (
        "I don't have enough verified information to answer that confidently. "
        "Here's what I found that came closest, though it may not fully answer "
        "your question:\n\n"
    )
    # Surface the closest attempt's answer, clearly labeled as unverified,
    # rather than silently discarding the work that was done.
    if state.get("history"):
        last_attempt = state["history"][-1]
        message += f"(Unverified) {last_attempt['answer']}"
        if state.get("unsupported_claims"):
            claims = "\n".join(f"  - {c}" for c in state["unsupported_claims"])
            message += f"\n\nSpecifically, these claims could not be verified against the source material:\n{claims}"
    else:
        message += "No relevant information was found in the knowledge base."

    return {"final_response": message, "grounded": False}


def respond_node(state: RAGState) -> dict:
    """Critic approved the answer — this is the happy path."""
    sources = sorted({d.metadata.get("source", "unknown") for d in state["retrieved_docs"]})
    citation = f"\n\n(Sources: {', '.join(sources)})" if sources else ""
    return {"final_response": state["answer"] + citation, "grounded": True}


def budget_exceeded_node(state: RAGState) -> dict:
    """
    Reached only if check_call_budget raised and the graph's error-handling
    wrapper (see graph.py's invoke_safely) routed here instead of crashing.
    Kept as a distinct terminal state from `fallback` so you can alert /
    monitor on this specifically — it means the loop is thrashing, not
    that the knowledge base genuinely lacks the answer.
    """
    return {
        "final_response": (
            "This request took too many attempts to verify and was stopped to "
            "control cost. Please try rephrasing your question, or narrowing it."
        ),
        "grounded": False,
        "error": "llm_call_budget_exceeded",
    }


def route_after_critic(state: RAGState) -> str:
    """
    The conditional edge that makes this a self-healing LOOP instead of a
    straight chain. Called after every critic run.
    """
    verdict = state["critic_verdict"]

    if verdict == "grounded":
        return "respond"

    # ungrounded OR insufficient_context: worth one more try if we have retries left
    if state["retry_count"] >= state["max_retries"]:
        return "fallback"

    return "reformulate_query"
