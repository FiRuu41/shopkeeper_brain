import json
from typing import List, Dict, Any

from knowledge.processor.query_process.base import BaseNode, T
from knowledge.processor.query_process.state import QueryGraphState


class RRFMergeNode(BaseNode):
    name = "rrf_merge_node"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # 1.从state中获取两路的结果
        embedding_chunks = state.get("embedding_chunks",[])
        hyde_embedding_chunks = state.get("hyde_embedding_chunks",[])

        # 2.标准化两路结果的数据结构--->chunk
        validated_embedding_chunks = self._validate_search_chunks(embedding_chunks)
        validated_hyde_embedding_chunks = self._validate_search_chunks(hyde_embedding_chunks)

        # 3.设置两路权重
        rrf_inputs = [
            (validated_embedding_chunks,1.0),
            (validated_hyde_embedding_chunks,1.0)
        ]

        # 4.进行RRF融合
        rrf_chunks = self._rrf_merge(rrf_inputs)

        # 5.取出Top_K
        rrf_chunks = rrf_chunks[:self.config.rrf_max_results]

        # 6.设置到state中 “rrf_chunks”
        state["rrf_chunks"] = rrf_chunks

        # 7.返回state
        return state

    def _validate_search_chunks(self, embedding_chunks):
        """
        对从Milvus召回的文档块列表进行格式化
        """
        if not embedding_chunks or not isinstance(embedding_chunks,list):
            return []
        formatted_chunk_list = []
        for chunk in embedding_chunks:
            if chunk and isinstance(chunk,dict):
                id = chunk.get("id")
                entity = chunk.get("entity")
                formatted_chunk = {
                    "chunk_id": id,
                    "file_title": entity.get("file_title",""),
                    "title":entity.get("title",""),
                    "item_name":entity.get("item_name",""),
                    "content": entity.get("content","")
                }
                formatted_chunk_list.append(formatted_chunk)
            else:
                return []

        return formatted_chunk_list

    def _rrf_merge(self, rrf_inputs) -> List[Dict[str,Any]]:
        """
        RRF 融合算法： weight/(60+rank)
        """
        chunk_scores = {}
        chunk_data = {}

        for chunk_list,weight in rrf_inputs:
            # 循环第一次，chunk_list表示第一路的召回的chunk的列表，weight表示第一路的权重
            for index,chunk in enumerate(chunk_list):
                chunk_id = chunk.get("chunk_id")
                rank = index+1
                # 计算chunk的分数
                rrf_score = weight/(self.config.rrf_k+rank)
                chunk_scores[chunk_id] = chunk_scores.get(chunk_id,0.0) + rrf_score
                chunk_data.setdefault(chunk_id,chunk)

        # 结果处理
        # 1.遍历所有chunk及分数 将chunk以及对应的分数组合成一个元组 存放到列表
        rrf_results = []
        for chunk_id,score in chunk_scores.items():
            chunk = chunk_data.get(chunk_id)
            rrf_results.append((chunk,score))
        # 2.按照分数排序
        rrf_results = sorted(rrf_results,key=lambda x:x[1],reverse=True)
        # 3.取Top_K
        rrf_chunks = [chunk for chunk,score in rrf_results]
        return rrf_chunks
