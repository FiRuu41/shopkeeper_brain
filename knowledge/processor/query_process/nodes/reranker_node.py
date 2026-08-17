import json
from typing import List, Dict, Any

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.utils.client.ai_clients import AIClients


class ReRankerNode(BaseNode):

    name = "reranker_node"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # 1.对rrf_chunks 和 web_search_docs 格式统一处理
        reranker_inputs = self._collect_rerank_inputs(state)

        # 2.调用BGE-Reranker-large模型进行打分
        rewritten_query = state.get("rewritten_query")
        reranked_docs = self._rerank(rewritten_query,reranker_inputs)

        # 3.断崖检测,获取TopK
        cutoff_results = self._cliff_cutoff(reranked_docs)

        state["reranked_docs"] = cutoff_results
        return state

    def _collect_rerank_inputs(self, state: QueryGraphState) -> List[Dict[str,Any]]:
        results = []

        # 1.获取两路搜索结果
        rrf_chunks = state.get("rrf_chunks",[])
        web_search_docs = state.get("web_search_docs",[])

        # 2.遍历rrf_chunks，构建统一结构添加到results中
        for chunk in rrf_chunks:
            if not chunk or not isinstance(chunk, dict):
                continue
            # 本地结果没有 url
            results.append({
                "chunk_id": chunk.get("chunk_id"),
                "content": chunk.get("content", ""),
                "title": chunk.get("title", ""),
                "url": None,
                "source": "local"
            })

        # 3.遍历web_search_docs，构建统一结构添加到results中
        for doc in web_search_docs:
            if not doc or not isinstance(doc, dict):
                continue
            # 网络结果没有 chunk_id
            results.append({
                "chunk_id": None,
                "content": doc.get("snippet", ""),
                "title": doc.get("title", ""),
                "url": doc.get("url", ""),
                "source": "web"
            })

        return results

    def _rerank(self, rewritten_query, reranker_inputs):
        reranked_docs = []
        # 打分
        reranker_client = AIClients.get_bge_rerank_client()
        sentence_pairs = [(rewritten_query,input_dict.get("content")) for input_dict in reranker_inputs]
        scores = reranker_client.compute_score(sentence_pairs)
        for i, score in enumerate(scores):
            doc = reranker_inputs[i]
            reranked_docs.append({**doc, "score":score})

        # 排序
        reranked_docs = sorted(reranked_docs,key=lambda x:x.get("score"),reverse=True)
        return reranked_docs

    def _cliff_cutoff(self, reranked_docs):
        scores = [doc.get("score") for doc in reranked_docs]
        normalize_scores = self._normalize_scores(scores)

        # 断崖检测
        min_top_k = self.config.rerank_min_top_k
        max_top_k = self.config.rerank_max_top_k
        max_bound = max_top_k if min_top_k < len(normalize_scores) else len(normalize_scores)
        start_index = min_top_k
        end_index = max_bound
        for i in range(start_index-1,max_bound-1):
            current_score = normalize_scores[i]
            next_score = normalize_scores[i+1]
            if current_score - next_score > self.config.rerank_gap_abs:
                end_index = i + 1
                break
        return reranked_docs[:end_index]


    # 归一化处理
    def _normalize_scores(self, scores):
        max_score = max(scores)
        min_score = min(scores)
        normalize_scores = []
        for i, score in enumerate(scores):
            new_score = (score-min_score)/(max_score-min_score) if max_score != min_score else 0
            normalize_scores.append(new_score)
        return normalize_scores
