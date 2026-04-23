from __future__ import annotations

from langgraph.graph import END, StateGraph

from agent.nodes import AgentNodes
from agent.state import AgentState


def build_graph(nodes: AgentNodes):
    graph = StateGraph(AgentState)

    graph.add_node("intent_classifier", nodes.intent_classifier_node)
    graph.add_node("rag_retrieval", nodes.rag_retrieval_node)
    graph.add_node("lead_collection", nodes.lead_collection_node)
    graph.add_node("tool_execution", nodes.tool_execution_node)
    graph.add_node("response_generator", nodes.response_generator_node)

    graph.set_entry_point("intent_classifier")

    def route_from_intent(state: AgentState):
        intent = state.get("intent", "greeting")
        if intent == "product_query":
            return "rag_retrieval"
        if intent == "high_intent" and not state.get("lead_captured", False):
            return "lead_collection"
        return "response_generator"

    graph.add_conditional_edges(
        "intent_classifier",
        route_from_intent,
        {
            "rag_retrieval": "rag_retrieval",
            "lead_collection": "lead_collection",
            "response_generator": "response_generator",
        },
    )
    graph.add_edge("rag_retrieval", "response_generator")
    graph.add_edge("lead_collection", "tool_execution")
    graph.add_edge("tool_execution", "response_generator")
    graph.add_edge("response_generator", END)

    return graph.compile()
