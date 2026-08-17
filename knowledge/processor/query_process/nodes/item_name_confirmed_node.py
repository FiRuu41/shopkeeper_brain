import json
import logging
from typing import Tuple, List, Dict, Any

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.config import get_config
from knowledge.processor.query_process.state import QueryGraphState, get_default_state
from knowledge.prompts.query_prompt import ITEM_NAME_USER_EXTRACT_TEMPLATE
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors
from knowledge.utils.milvus_util import create_hybrid_search_requests, execute_hybrid_search_query
from knowledge.utils.mongo_history_util import get_recent_messages


class ItemNameConfirmedNode(BaseNode):
    name = "item_name_confirmed_node"

    def __init__(self):
        super().__init__()
        self.extractor = _ItemNameExtractor()
        self.aligner = _ItemNameAligner()

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # 1.从state中获取原始查询问题"original_query"
        original_query = state.get("original_query")

        # 2.根据session_id查询历史记录(从MongoDB查询)
        session_id = state.get("session_id")

        history_list = get_recent_messages(
            session_id=session_id,
            limit=10,
        )
        state["history"] = history_list
        nick_name = {
            "user":"用户",
            "assistant":"助手"
        }
        formatted_lines = []
        for message in history_list:
            role = message.get("role")
            text = message.get("text")
            formatted_line = nick_name.get(role)+":"+text
            formatted_lines.append(formatted_line)
        history_context = "\n".join(formatted_lines)

        # 3.将原始查询问题与历史记录作为上下文,封装提示词,调用LLM生成问题的商品名，并对问题进行改写
        item_names,rewritten_query = self.extractor.extract_item_name(original_query, history_context)
        # 4.将LLM生成的item_names与向量数据库中的item_names进行对齐并分类 confirmed[] options[]
        if item_names:
            confirmed, options = self.aligner.search_and_align(item_names)
        else:
            confirmed = []
            options = []

        # 5.决策处理
        #   如果confirmed有高置信的商品名，则直接流入下一个节点
        #   如果confirmed没有，但options中有中置信的商品名，则设置state的answer 让用户确认
        #   如果confirmed和options都没有 则设置state的answer "抱歉.."
        if confirmed:
            state["item_names"] = confirmed
            state["rewritten_query"] = rewritten_query
        elif options:
            state["answer"] = f"我不确定您指的是哪一个商品，请问您是在询问以下商品吗？\n[{'、'.join(options)}]"
        else:
            state["answer"] = "抱歉，我无法识别您询问的具体产品名称，请提供更准确的产品名称或型号。"
        return state




class _ItemNameExtractor:
    """ 商品名称提取器 """
    def extract_item_name(self, original_query:str, history_context:str) -> Tuple[List[str],str]:
        item_names = []
        rewritten_query = ""
        # 调用LLM
        # 1.封装提示词
        system_prompt = "你是一位商品名提取专家，请从用户的问题以及历史对话中提取相关的商品名以及改写原始查询"
        history_text = history_context if history_context else "暂无历史上下文"
        user_prompt = ITEM_NAME_USER_EXTRACT_TEMPLATE.format(
            history_text=history_text,
            query=original_query,
        )
        # 2.调用客户端
        llm_client = AIClients.get_llm_client()
        llm_response = llm_client.invoke(
            [
                ("system", system_prompt),
                ("user", user_prompt)
            ]
        )
        llm_result = llm_response.content
        # 3.解析结果
        item_names,rewritten_query = self._clean_and_parse_llm_result(llm_result)
        rewritten_query = rewritten_query if rewritten_query.strip() else original_query
        return item_names, rewritten_query

    def _clean_and_parse_llm_result(self,llm_result:str) -> Tuple[List[str],str]:
        # json字符串的反序列化
        # 序列化:对象-->str json_str = json.dumps(obj)
        # 反序列化 str-->对象 obj = json.loads(json_str)

        json_obj = json.loads(llm_result)
        # 获取商品名列表
        raw_item_names = json_obj.get("item_names",[])
        if isinstance(raw_item_names,list):
            item_names =[name.strip() for name in raw_item_names]
        else:
            item_names = []
        # 获取改写后的查询
        raw_rewritten_query = json_obj.get("rewritten_query","")
        if isinstance(raw_rewritten_query, str):
            rewritten_query = raw_rewritten_query.strip()
        else:
            rewritten_query = ""

        # 返回商品名和改写后的查询
        return item_names,rewritten_query

class _ItemNameAligner:
    """ 商品名称对齐器 """
    def search_and_align(self, item_names:List[str]) -> Tuple[List[str],List[str]]:
        # 1.根据LLM生成的item_names 进行向量化 然后混合向量检索
        search_results = self._search_vector(item_names)

        # 2.对齐商品名称
        confirmed, options = self._item_name_score_align(search_results)

        # 3.分数差异过滤
        if len(confirmed) > 1:
            confirmed = self._item_name_score_filter(confirmed,search_results)

        return confirmed, options

    def _search_vector(self,item_names) -> List[Dict[str,Any]]:
        search_results = []
        # 1.获取Milvus客户端
        try:
            milvus_client = StorageClients.get_milvus_client()
        except Exception as e:
            logging.error(f"Milvus连接失败：{e}")
            return []

        # 2.获取BGE-M3模型客户端
        try:
            bge_m3 = AIClients.get_bge_m3_client()
        except Exception as e:
            logging.error(f"BGE-M3模型连接失败：{e}")
            return []

        # 3.对所有item_name进行向量化
        item_names_vectors = generate_bge_m3_hybrid_vectors(bge_m3,item_names)

        for index,item_name in enumerate(item_names):
            dense_vector = item_names_vectors["dense"][index]
            sparse_vector = item_names_vectors["sparse"][index]
            # 4.混合检索
            # 步骤1. 从创建多个AnnSearchRequest实例
            requests = create_hybrid_search_requests(dense_vector,sparse_vector)
            # 步骤2. 执行混合搜索
            res = execute_hybrid_search_query(
                milvus_client=milvus_client,
                collection_name=get_config().item_name_collection,
                search_requests=requests,
            )
            # 步骤3. 解析混合检索的结果
            current_item_name_results = []
            if res:
                hybrid_hits = res[0]
                for hit in hybrid_hits:
                    current_item_name_results.append(
                        {
                            "item_name":hit.entity.get("item_name"),
                            "score":hit.distance
                        }
                    )
            # 5.将结果保存在search_results中
            search_results.append(
                {
                    "extracted_name":item_name,
                    "matches":current_item_name_results
                }
            )

        return search_results

    def _item_name_score_align(self, search_results):
        config = get_config()
        confirmed = []
        options = []

        for search_result in search_results:
            extracted_name = search_result.get("extracted_name")
            matches = search_result.get("matches")
            # 将matches中的结果从高到低排序
            matches_sorted = sorted(matches, key=lambda x: x.get("score"), reverse=True)
            # 从matches_sorted获取评分高于高置信阈值的结果
            high = [match for match in matches_sorted if match.get("score") >= config.item_name_high_confidence]
            if high:
                exact_hit = next((h for h in high if str(h['item_name']) == extracted_name), None)
                if exact_hit:
                    if exact_hit['item_name'] not in confirmed:
                        confirmed.append(exact_hit['item_name'])
                elif len(high) == 1:
                    if high[0]['item_name'] not in confirmed:
                        confirmed.append(high[0]['item_name'])
                else:
                    if high[0]['score'] - high[1]['score'] > config.item_name_score_gap:
                        # 有多个高命中，且第一个score如果远大于第二个，则直接将最高分的作为精确匹配项
                        if high[0]['item_name'] not in confirmed:
                            confirmed.append(high[0]['item_name'])
                    else:
                        # 有多个高命中，且score接近
                        for h in high[:config.item_name_max_options]:
                            picked = h.get('item_name')
                            if picked not in options and picked not in confirmed:
                                options.append(picked)
            else:
                mid = [m for m in matches_sorted if m.get("score") >= config.item_name_mid_confidence
                       and m.get('item_name') not in options
                       and m.get('item_name') not in confirmed]
                if mid:
                    for m in mid[:config.item_name_max_options]:
                        options.append(m.get('item_name'))
        return confirmed, options

    def _item_name_score_filter(self, confirmed:List[str], search_results:List[Dict[str,Any]]) -> List[str]:
        # 1. 构建 商品名 → 最高分数 的映射
        # 例如：{"RS-12万用表": 0.95, "数字电压表": 0.88}
        item_name_score = {}
        for search_result in search_results:
            matches = search_result.get('matches', [])
            for m in matches:
                score = m.get('score', 0)
                item_name = m.get('item_name')
                if item_name in confirmed:
                    item_name_score[item_name] = max(item_name_score.get(item_name, 0), score)

        # 2. 防御性检查：如果没有收集到任何分数，直接返回原始 confirmed
        if not item_name_score:
            return confirmed

        # 3. 取出分数值最大的作为基准
        max_score = max(item_name_score.values())
        final_confirmed = []
        for name in confirmed:
            name_score = item_name_score.get(name,0)
            if max_score - name_score > get_config().item_name_score_gap:
                continue
            else:
                final_confirmed.append(name)
        return final_confirmed
