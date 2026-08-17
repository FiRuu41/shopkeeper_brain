import json
from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.prompts.query_prompt import ANSWER_PROMPT
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.mongo_history_util import save_chat_message
from knowledge.utils.sse_util import get_sse_queue, create_sse_queue, push_sse_event, SSEEvent
from knowledge.utils.task_util import set_task_result


class AnswerOutputNode(BaseNode):
    name = "answer_output_node"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # 1.从state中获取数据
        answer = state.get("answer")
        is_stream = state.get("is_stream",True)
        task_id = state.get("task_id")

        # 2.根据state中有无answer决定是直接返回答案还是调用llm
        if answer:
            # 直接回答
            self._push_exist_answer(task_id,is_stream,answer)
        else:
            # 构造prompt
            prompt:str = self._build_prompt(state)
            state["prompt"] = prompt
            # 调用LLM
            self._generate_answer(task_id,is_stream,prompt,state)

        # 将对话保存到历史记录
        self._save_history(state)
        return state


    def _push_exist_answer(self, task_id, is_stream, answer):
        """推送答案到task_util.py或者sse_util.py"""
        if is_stream:
            queue = get_sse_queue(task_id)
            if not queue:
                create_sse_queue(task_id)
            push_sse_event(
                task_id=task_id,
                event=SSEEvent.FINAL,
                data={"answer":answer}
            )
        else:
            set_task_result(
                task_id=task_id,
                key="answer",
                value=answer
            )

    def _build_prompt(self, state) -> str:
        rewritten_query = state.get("rewritten_query") or state.get("original_query") or ""
        item_names = state.get("item_names") or []
        reranked_docs = state.get("reranked_docs") or []
        history_list = state.get("history") or []
        # 格式化上下文
        formatted_context = self._format_context(reranked_docs,self.config.max_context_chars)
        usage_chars = len(formatted_context)
        # 格式化历史
        formatted_history = self._format_history(history_list,usage_chars)

        prompt = ANSWER_PROMPT.format(
            context = formatted_context,
            history = formatted_history,
            item_names=", ".join(item_names),
            question = rewritten_query
        )

        return prompt.strip()

    def _format_context(self, reranked_docs, max_context_chars):
        """
        目标结构
        [文档：1]
        chunk_id=10001 title=标题 source=local/web url=url score=0.2131
        content=内容
        """
        formatted_lines = []
        used_chars = 0
        for index,doc in enumerate(reranked_docs):
            # 获取当前文档的内容
            content = doc.get("content")
            chunk_id = doc.get("chunk_id")
            title = doc.get("title")
            url = doc.get("url")
            source = doc.get("source")
            score = doc.get("score")
            # 拼接文档
            line_1 = f"[文档：{index+1}]"
            line_2 = f"chunk_id={chunk_id} title={title} source={source} url={url} score={score}"
            line_3 = f"{content}"
            doc_line = f"{line_1}\n{line_2}\n{line_3}"
            # 统计已使用的字符数
            if used_chars + len(doc_line)+2 < max_context_chars:
                formatted_lines.append(doc_line)
                used_chars += len(doc_line)+2
            else:
                break

        return "\n\n".join(formatted_lines)

    def _format_history(self, history_list, usage_chars):
        """
        目标结构：
        用户：111
        助手：222
        """
        # 1.计算历史记录可以使用的字符数
        history_max_chars = self.config.max_context_chars - usage_chars
        if history_max_chars <= 0:
            return ""
        # 2.格式化历史记录
        nick_name = {
            "user": "用户",
            "assistant": "助手"
        }
        formatted_lines = []
        used_chars = 0
        for history in reversed(history_list):
            role = history.get("role")
            text = history.get("text")
            line = f"{nick_name.get(role)}:{text}"
            if used_chars + len(line)+1 <= history_max_chars:
                formatted_lines.append(line)
                used_chars += len(line)+1
            else:
                break
        return "\n".join(formatted_lines)

    def _generate_answer(self, task_id, is_stream, prompt,state):
        # 1.创建LLM模型客户端 如创建失败 直接响应
        try:
            llm_client = AIClients.get_llm_client(response_format=False)
        except Exception as e:
            self.logger.error(f"LLM 模型客户端创建失败：{e}")
            state["answer"]="很抱歉，获取答案失败！"
            self._push_exist_answer(task_id, is_stream,state["answer"])
            return
        # 2.根据is_stream参数判断是否流式输出
        try:
            if is_stream:
                llm_result = self._llm_stream(llm_client,prompt,task_id)
                state["answer"] = llm_result
            else:
                llm_result = self._llm_invoke(llm_client,prompt,task_id)
                state["answer"] = llm_result
        except Exception as e:
            self.logger.error(f"LLM 答案生成失败：{e}")
            state["answer"] = "很抱歉，获取答案失败！"
            self._push_exist_answer(task_id, is_stream, state["answer"])

    def _llm_stream(self, llm_client, prompt, task_id) -> str:
        """
        采用流式请求调用大模型
        """
        llm_result = ""
        try:
            for section in llm_client.stream(prompt):
                delta_data = getattr(section,"content","")
                if delta_data:
                    # 当大模型响应一个数据片段 就向当前任务的队列推送一个数据
                    push_sse_event(
                        task_id=task_id,
                        event=SSEEvent.DELTA,
                        data={"delta":delta_data}
                    )
                    # 拼接响应结果
                    llm_result += delta_data
            # 大模型相应完成，就向当前任务的队列推送一个数据
            push_sse_event(
                task_id=task_id,
                event=SSEEvent.FINAL,
                data={"answer":llm_result}
            )
        except Exception as e:
            answer = "很抱歉，获取答案失败！"
            push_sse_event(
                task_id=task_id,
                event=SSEEvent.FINAL,
                data={"answer":answer, "error":str(e)}
            )
            return answer
        return llm_result

    def _llm_invoke(self, llm_client, prompt, task_id):
        llm_resp = llm_client.invoke(prompt)
        llm_result = getattr(llm_resp, "content", "")
        if not llm_result:
            llm_result = "很抱歉，获取答案失败！"
        # 非流式输出答案
        set_task_result(
            task_id=task_id,
            key="answer",
            value=llm_result
        )
        # 返回
        return llm_result

    def _save_history(self, state):
        try:
            # 保存用户问题
            query = state.get("original_query")
            save_chat_message(
                session_id=state.get("session_id"),
                role="user",
                text=query,
                rewritten_query=state.get("rewritten_query"),
                item_names=state.get("item_names") or []
            )
            # 保存智库最终答案
            answer = state.get("answer")
            save_chat_message(
                session_id=state.get("session_id"),
                role="assistant",
                text=answer,
                rewritten_query=state.get("rewritten_query"),
                item_names=state.get("item_names") or []
            )
        except Exception as e:
            self.logger.error(f"保存历史记录失败:{e}")
