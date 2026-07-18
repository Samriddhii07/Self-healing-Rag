"""
Step 2: State schema.

This TypedDict is the single source of truth passed between every node
in the LangGraph. Each node reads what it needs and returns a partial
dict of updates — LangGraph merges those into the running state.
"""

from typing import TypedDict, Literal, Optional
from langchain_core.documents import Document


CriticVerdict = Literal["grounded", "ungrounded", "insufficient_context"]


class AttemptLog(TypedDict):
    """One retry cycle's worth of history, kept for debugging/eval."""
    query_used: str
    answer: str
    verdict: CriticVerdict
    reasoning: str


class RAGState(TypedDict):
    # input
    question: str

    # working fields, mutated across loop iterations
    current_query: str
    retrieved_docs: list[Document]
    answer: str

    # critic output
    critic_verdict: Optional[CriticVerdict]
    critic_reasoning: str
    unsupported_claims: list[str]

    # loop control
    retry_count: int
    max_retries: int

    # cost control — separate from retry_count. Each loop iteration costs
    # 3 LLM calls (generate, critic, reformulate), so this is the real
    # backstop against runaway spend if something thrashes.
    total_llm_calls: int
    max_llm_calls: int

    # output
    final_response: str
    grounded: bool  # True if final_response is backed by retrieved chunks
    error: Optional[str]  # set if the run was aborted (e.g. budget exceeded)

    # debugging / eval trail
    history: list[AttemptLog]
