from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from state import RAGState
from ingest import get_vectorstore
from llm_utils import invoke_with_retry, check_call_budget, _as_text

_vectorstore = None
_generator_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0)


def _vs():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = get_vectorstore()
    return _vectorstore


def retrieve_node(state: RAGState) -> dict:
    query = state["current_query"]
    docs = _vs().similarity_search(query, k=5)
    return {"retrieved_docs": docs}


GENERATE_SYSTEM_PROMPT = """..."""  # unchanged


def generate_node(state: RAGState) -> dict:
    check_call_budget(state, calls_about_to_make=1)

    context = "\n\n---\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
        for d in state["retrieved_docs"]
    )

    user_prompt = (
        f"Context chunks:\n\n{context}\n\n"
        f"Question: {state['question']}\n\n"
        f"Answer using only the context above."
    )

    response = invoke_with_retry(
        _generator_llm,
        [
            SystemMessage(content=GENERATE_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ],
    )
    return {
        "answer": _as_text(response.content),   # <-- CHANGED from response.content
        "total_llm_calls": state.get("total_llm_calls", 0) + 1,
    }