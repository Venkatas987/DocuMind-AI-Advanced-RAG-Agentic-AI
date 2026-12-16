from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents.nodes import AgentNodes
from app.agents.state import DocuMindState
from app.config import Settings
from app.llm import LLMService
from app.retrieval.vector_store import QdrantHybridStore
from app.storage.manifest import DocumentStore


def _route_after_grade(state: DocuMindState) -> str:
    if state.get("should_retry"):
        return "retrieve"
    return state.get("route", "qa")


def build_documind_graph(
    settings: Settings,
    store: DocumentStore,
    vector_store: QdrantHybridStore,
    llm_service: LLMService,
    checkpointer: MemorySaver | None = None,
):
    """Compile the stateful LangGraph workflow supporting QA, Summarize, Extract, and Compare."""
    nodes = AgentNodes(
        settings=settings,
        store=store,
        vector_store=vector_store,
        llm_service=llm_service,
    )

    builder = StateGraph(DocuMindState)
    builder.add_node("router", nodes.router_node)
    builder.add_node("retrieve", nodes.retrieve_node)
    builder.add_node("grade_context", nodes.grade_context_node)
    builder.add_node("qa", nodes.qa_synthesis_node)
    builder.add_node("summarize", nodes.summarize_node)
    builder.add_node("extract", nodes.extract_node)
    builder.add_node("compare", nodes.compare_node)

    builder.add_edge(START, "router")
    builder.add_edge("router", "retrieve")
    builder.add_edge("retrieve", "grade_context")
    builder.add_conditional_edges(
        "grade_context",
        _route_after_grade,
        {
            "retrieve": "retrieve",
            "qa": "qa",
            "summarize": "summarize",
            "extract": "extract",
            "compare": "compare",
        },
    )
    builder.add_edge("qa", END)
    builder.add_edge("summarize", END)
    builder.add_edge("extract", END)
    builder.add_edge("compare", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())
