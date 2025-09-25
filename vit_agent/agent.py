from vit_agent.utils.state import AgentState
from vit_agent.utils.nodes import retrieve, generate
from langgraph.graph import START, END, StateGraph

# Construct the graph

def make_graph(config=None):
    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("retrieve", retrieve)
    graph_builder.add_node("generate", generate)
    graph_builder.add_edge(START, "retrieve")
    graph_builder.add_edge("retrieve", "generate")
    graph_builder.add_edge("generate", END)
    return graph_builder.compile()

graph = make_graph()
