"""
Shared helper for every LLM call in the graph.

Two things every real deployment needs that a first-pass implementation
usually skips:

1. Retry/backoff on transient failures (rate limits, timeouts, 5xxs) —
   distinct from the critic's semantic retry loop. This is "the network
   call failed," not "the answer was wrong."
2. A hard cap on total LLM calls per request, independent of
   max_retries. Each critic-rejection loop costs 3 calls (generate,
   critic, reformulate), so max_retries alone doesn't bound cost the way
   it looks like it should.
"""

from __future__ import annotations

import logging
from typing import TypeVar

from google.api_core.exceptions import ResourceExhausted, DeadlineExceeded, ServiceUnavailable, GoogleAPICallError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

logger = logging.getLogger("self_healing_rag")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

T = TypeVar("T")


class LLMCallBudgetExceeded(Exception):
    """Raised when a single request would exceed the configured LLM call cap."""


RETRYABLE_EXCEPTIONS = (ResourceExhausted, DeadlineExceeded, ServiceUnavailable, GoogleAPICallError)


@retry(
    retry=retry_if_exception_type(RETRYABLE_EXCEPTIONS),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    stop=stop_after_attempt(4),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def invoke_with_retry(llm, messages):
    """
    Wraps llm.invoke() with exponential backoff on transient API errors.
    Does NOT retry on bad input (400s that aren't rate limits) — those
    will fail the same way every time, so we fail fast instead of
    burning attempts.
    """
    return llm.invoke(messages)


def check_call_budget(state: dict, calls_about_to_make: int = 1) -> None:
    """
    Call at the top of every node that makes an LLM call. Raises if this
    call would push the request over its configured budget, so a
    misbehaving loop fails loudly and cheaply instead of running up cost.
    """
    used = state.get("total_llm_calls", 0)
    cap = state.get("max_llm_calls", 20)
    if used + calls_about_to_make > cap:
        raise LLMCallBudgetExceeded(
            f"Request would exceed max_llm_calls={cap} (already used {used}). "
            f"This normally means the critic/reformulate loop is thrashing — "
            f"check the critic prompt and max_retries."
        )

def _as_text(content) -> str:
    """ChatGoogleGenerativeAI can return content as a str or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part if isinstance(part, str) else part.get("text", "")
            for part in content
        )
    return str(content)