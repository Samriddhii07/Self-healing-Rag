"""
Step 6: entrypoint.

Run:
    python ingest.py        # once, to build the vector store
    python main.py "What is the refund window for digital products?"

Or run interactively:
    python main.py
"""

import sys
import uuid
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

from graph import build_graph
from llm_utils import LLMCallBudgetExceeded
from nodes_loop_control import budget_exceeded_node

load_dotenv()
console = Console()


def ask(
    graph,
    question: str,
    max_retries: int = 2,
    max_llm_calls: int = 20,
    verbose: bool = True,
) -> dict:
    initial_state = {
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

    # thread_id lets the checkpointer track this run distinctly
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    try:
        final_state = graph.invoke(initial_state, config=config)
    except LLMCallBudgetExceeded as e:
        console.print(f"[bold red]Call budget exceeded:[/bold red] {e}")
        # Recover the last known state from the checkpointer so we still
        # have `history` to show, then produce a graceful terminal message
        # instead of letting the exception surface to the user as a crash.
        snapshot = graph.get_state(config)
        last_state = snapshot.values if snapshot else initial_state
        final_state = {**last_state, **budget_exceeded_node(last_state)}
    except Exception as e:
        # Catch-all for non-retryable API failures (bad API key, network
        # down, etc.) after invoke_with_retry's own retries are exhausted.
        # A real failure here should be visible, not silently swallowed —
        # but the user-facing app should still degrade gracefully.
        console.print(f"[bold red]Unhandled error during graph execution:[/bold red] {e}")
        final_state = {
            **initial_state,
            "final_response": (
                "Something went wrong answering this question. "
                "Please check your API configuration and try again."
            ),
            "grounded": False,
            "error": str(e),
        }

    if verbose:
        _print_trace(final_state)

    return final_state


def _print_trace(state: dict):
    console.print(f"\n[bold]Question:[/bold] {state['question']}")
    for i, attempt in enumerate(state["history"]):
        color = "green" if attempt["verdict"] == "grounded" else "yellow"
        console.print(
            Panel(
                f"[bold]Query:[/bold] {attempt['query_used']}\n"
                f"[bold]Answer:[/bold] {attempt['answer']}\n"
                f"[bold]Verdict:[/bold] [{color}]{attempt['verdict']}[/{color}]\n"
                f"[bold]Reasoning:[/bold] {attempt['reasoning']}",
                title=f"Attempt {i + 1}",
                border_style=color,
            )
        )

    final_color = "green" if state["grounded"] else "red"
    console.print(
        Panel(
            state["final_response"],
            title=f"[bold]Final Response  (grounded={state['grounded']})[/bold]",
            border_style=final_color,
        )
    )


def main():
    graph = build_graph()

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        ask(graph, question)
        return

    console.print("[bold cyan]Self-Healing RAG[/bold cyan] — type a question, or 'quit' to exit.\n")
    while True:
        question = console.input("[bold]>[/bold] ")
        if question.strip().lower() in {"quit", "exit"}:
            break
        ask(graph, question)


if __name__ == "__main__":
    main()
