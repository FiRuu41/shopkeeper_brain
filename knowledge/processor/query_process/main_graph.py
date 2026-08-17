import json
import logging

from langgraph.constants import START, END
from langgraph.graph import StateGraph

from knowledge.processor.query_process.base import setup_logging
from knowledge.processor.query_process.nodes.answer_output_node import AnswerOutputNode
from knowledge.processor.query_process.nodes.hybrid_vector_search_node import HybridVectorSearchNode
from knowledge.processor.query_process.nodes.hyde_vector_search_node import HyDeVectorSearchNode
from knowledge.processor.query_process.nodes.item_name_confirmed_node import ItemNameConfirmedNode
from knowledge.processor.query_process.nodes.rrf_merge_node import RRFMergeNode
from knowledge.processor.query_process.nodes.reranker_node import ReRankerNode
from knowledge.processor.query_process.nodes.web_mcp_search_node import WebMcpSearchNode
from knowledge.processor.query_process.state import QueryGraphState, get_default_state


def my_router(state:QueryGraphState):
    if state.get("answer"):
        return True
    else:
        return False

def create_query_graph() -> StateGraph:
    graph = StateGraph(QueryGraphState)

    # 添加节点
    graph.add_node("item_name_confirmed_node",ItemNameConfirmedNode())
    # 多路召回虚拟节点
    graph.add_node("multi_search",lambda x: x)

    graph.add_node("hybrid_vector_search_node",HybridVectorSearchNode())
    graph.add_node("hyde_vector_search_node",HyDeVectorSearchNode())
    graph.add_node("web_mcp_search_node",WebMcpSearchNode())
    # 召回结果汇聚虚拟节点
    graph.add_node("join_node",lambda x: {})

    graph.add_node("rrf_merge_node",RRFMergeNode())
    graph.add_node("reranker_node",ReRankerNode())
    graph.add_node("answer_output_node",AnswerOutputNode())

    # 添加边
    graph.add_edge(START,"item_name_confirmed_node")
    graph.add_conditional_edges("item_name_confirmed_node",my_router,
                                {
                                    True:"answer_output_node",
                                    False:"multi_search"
                                })

    graph.add_edge("multi_search","hybrid_vector_search_node")
    graph.add_edge("multi_search","hyde_vector_search_node")
    graph.add_edge("multi_search","web_mcp_search_node")

    graph.add_edge("hybrid_vector_search_node","join_node")
    graph.add_edge("hyde_vector_search_node","join_node")
    graph.add_edge("web_mcp_search_node","join_node")

    graph.add_edge("join_node","rrf_merge_node")
    graph.add_edge("rrf_merge_node","reranker_node")
    graph.add_edge("reranker_node","answer_output_node")
    graph.add_edge("answer_output_node",END)

    return graph.compile()
