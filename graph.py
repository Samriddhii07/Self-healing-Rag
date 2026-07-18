"""
Step 5b: graph assembly.

This is where the individual nodes become an actual cyclical LangGraph
state machine. The key line is the conditional edge out of "critic" and
the edge from "reformulate_query" back into "retrieve" — that's the loop.

    retrieve -> generate -> critic --grounded--> respond -> END
                               |
                               |--ungrounded/insufficient (retries left)--> reformulate_query -> retrieve (loop)
                               |
                               '--ungrounded/insufficient (retries exhausted)--> fallback -> END
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from state import RAGState
from nodes_retrieve_generate import retrieve_node, generate_node
from nodes_critic import critic_node
from nodes_loop_control import (
    reformulate_query_node,
    fallback_node,
    respond_node,
    route_after_critic,
)


def build_graph():
    workflow = StateGraph(RAGState)

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("reformulate_query", reformulate_query_node)
    workflow.add_node("fallback", fallback_node)
    workflow.add_node("respond", respond_node)

    workflow.set_entry_point("retrieve")

    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "critic")

    # The conditional edge: this is what makes it a graph, not a chain.
    workflow.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "respond": "respond",
            "fallback": "fallback",
            "reformulate_query": "reformulate_query",
        },
    )

    # This edge closes the loop: reformulated query goes back to retrieval.
    workflow.add_edge("reformulate_query", "retrieve")

    workflow.add_edge("respond", END)
    workflow.add_edge("fallback", END)

    # In-memory checkpointer: lets you inspect/replay state after a run.
    # Swap for a SqliteSaver if you want persistence across process restarts.
    checkpointer = MemorySaver()

    return workflow.compile(checkpointer=checkpointer)
