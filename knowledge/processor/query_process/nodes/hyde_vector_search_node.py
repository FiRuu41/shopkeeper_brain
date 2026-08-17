import json
from typing import Dict, Any

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.prompts.query_prompt import HYDE_USER_PROMPT_TEMPLATE
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors
from knowledge.utils.milvus_util import create_hybrid_search_requests, execute_hybrid_search_query


class HyDeVectorSearchNode(BaseNode):
    name = "hyde_vector_search_node"

    def process(self, state: QueryGraphState) -> Dict[str,Any]:
        # 1.校验参数
        rewritten_query = state.get("rewritten_query","")
        item_names = state.get("item_names",[])

        # 2.调用LLM生成假设性文档
        llm_client = AIClients.get_llm_client(response_format=False)
        # 提示词
        system_prompt = f"您是一位{item_names}的技术文档领域的专家，主要擅长编写技术文档、操作手册、文档规格说明"
        user_prompt = HYDE_USER_PROMPT_TEMPLATE.format(
            item_names=item_names,
            rewritten_query=rewritten_query
        )
        llm_res = llm_client.invoke(
            [
                ("system",system_prompt),
                ("user",user_prompt)
            ]
        )
        hyde_doc = llm_res.content.strip() if llm_res else None

        # 3.重写查询+假设性文档 向量化
        document = f"{rewritten_query}\n{hyde_doc}"
        bge_m3 = AIClients.get_bge_m3_client()
        vectors = generate_bge_m3_hybrid_vectors(bge_m3,[document])
        dense_vector = vectors["dense"][0]
        sparse_vector = vectors["sparse"][0]

        # 4.获取Milvus客户端
        milvus_client = StorageClients.get_milvus_client()
        # 5.获取混合检索请求
        hybrid_requests = create_hybrid_search_requests(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
            expr="item_name in {list}",
            expr_params={"list": item_names}
        )
        # 6. 执行混合检索
        hybrid_result = execute_hybrid_search_query(
            milvus_client=milvus_client,
            collection_name=self.config.chunks_collection,
            search_requests=hybrid_requests,
            output_fields=["file_title", "title", "content", "item_name"]
        )
        # 7.处理返回
        if not hybrid_result or not hybrid_result[0]:
            return {"hyde_embedding_chunks":[]}
        return {"hyde_embedding_chunks":hybrid_result[0]}
