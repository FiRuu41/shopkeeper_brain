import json
from typing import Dict, Any

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors
from knowledge.utils.milvus_util import create_hybrid_search_requests, execute_hybrid_search_query


class HybridVectorSearchNode(BaseNode):
    name = "hybrid_vector_search_node"

    def process(self, state: QueryGraphState) -> Dict[str,Any]:
        # 1.校验参数
        rewritten_query = state.get("rewritten_query","")
        item_names = state.get("item_names",[])

        # 2.获取bge-m3客户端
        bge_m3 = AIClients.get_bge_m3_client()

        # 3.查询问题向量化
        vectors = generate_bge_m3_hybrid_vectors(bge_m3,[rewritten_query])
        dense_vector = vectors["dense"][0]
        sparse_vector = vectors["sparse"][0]

        # 4.获取milvus客户端
        milvus_client = StorageClients.get_milvus_client()

        # 5.创建混合搜索请求
        hybrid_requests = create_hybrid_search_requests(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
            expr="item_name in {list}",
            expr_params={"list":item_names}
        )

        # 6.执行混合检索
        hybrid_result = execute_hybrid_search_query(
            milvus_client=milvus_client,
            collection_name=self.config.chunks_collection,
            search_requests=hybrid_requests,
            output_fields=["file_title","title","content","item_name"]
        )

        # 7.处理搜索结果 并返回state
        if not hybrid_result or not hybrid_result[0]:
            return {"embedding_chunks":[]}

        return {"embedding_chunks":hybrid_result[0]}
