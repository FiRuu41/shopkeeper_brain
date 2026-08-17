import json
import logging
from typing import List, Dict, Any

from knowledge.processor.import_process.base import BaseNode, setup_logging
from knowledge.processor.import_process.exceptions import StateFieldError
from knowledge.processor.import_process.state import ImportGraphState
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors


class EmbeddingChunksNode(BaseNode):
    name = "embedding_chunks_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        # 1.校验参数
        chunks = self._validate_state(state)

        # 2.获取BGE-M3文本嵌入模型的客户端
        bge_m3_client = AIClients.get_bge_m3_client()

        # 3.调用BGE-M3模型进行文本嵌入
        dense_list = []
        sparse_list = []
        batch_count = self.config.embedding_batch_size
        for index in range(0,len(chunks),batch_count):
            batch_start_index = index
            batch_end_index = batch_start_index + batch_count
            if batch_end_index > len(chunks):
                batch_end_index = len(chunks)
            chunks_batch = chunks[batch_start_index:batch_end_index]
            # 对chunks_batch进行文本嵌入处理 生成向量
            chunks_batch_content = [c["content"] for c in chunks_batch]
            result = generate_bge_m3_hybrid_vectors(bge_m3_client,chunks_batch_content)

            dense_list.extend(result["dense"])
            sparse_list.extend(result["sparse"])
            self.logger.info(f"处理完成:{batch_start_index+1} ~ {batch_end_index}")

        # 4.将稠密和稀疏向量回填到chunks中
        for index,chunk in enumerate(chunks):
            chunk["dense_vector"] = dense_list[index]
            chunk["sparse_vector"] = sparse_list[index]

        # 5.将chunks回填到state中
        state["chunks"] = chunks
        return state

    def _validate_state(self, state) -> List[Dict[str, Any]]:
        self.log_step("Step1","校验参数")
        # 1.获取state中的chunks,判断chunks是否为列表
        chunks = state.get("chunks")
        if not chunks or not isinstance(chunks, list):
            raise StateFieldError(
                node_name=self.name,
                field_name="chunks",
                expected_type=list
            )
        # 2.遍历 chunks，判断是否没有给chunk都是字典类型
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise StateFieldError(
                    node_name=self.name,
                    field_name="chunks",
                    message=f"[chunk_{index}]不是字典类型",
                    expected_type=dict
                )
        # 3.返回验证后chunks
        return chunks
