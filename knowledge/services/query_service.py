import logging
import uuid

from knowledge.processor.query_process.main_graph import create_query_graph
from knowledge.processor.query_process.state import QueryGraphState, get_default_state
from knowledge.utils.sse_util import push_sse_event, SSEEvent
from knowledge.utils.task_util import (
    TASK_STATUS_COMPLETED,
    TASK_STATUS_FAILED,
    TASK_STATUS_PROCESSING,
    get_done_task_list,
    get_node_durations,
    get_running_task_list,
    get_task_result,
    get_task_status,
    set_task_result,
    update_task_status,
)

logger = logging.getLogger(__name__)

class QueryService:
    @staticmethod
    def generate_session_id() -> str:
        return str(uuid.uuid4())

    @staticmethod
    def generate_task_id() -> str:
        return str(uuid.uuid4().hex[:12])

    def run_query_graph(self, session_id: str, task_id: str, query: str, is_stream: bool):
        # 初始化查询流程状态
        state: QueryGraphState = get_default_state()
        state["session_id"] = session_id
        state["task_id"] = task_id
        state["original_query"] = query
        state["is_stream"] = is_stream

        update_task_status(task_id, TASK_STATUS_PROCESSING)

        # 创建查询流程状态图
        graph = create_query_graph()

        # 执行查询流程
        try:
            result_state = graph.invoke(state)
            answer = result_state.get("answer", "")
            if answer:
                set_task_result(task_id=task_id, key="answer", value=answer)
            update_task_status(task_id, TASK_STATUS_COMPLETED)
            if is_stream:
                self._push_progress_snapshot(task_id)
            return result_state
        except Exception as e:
            error = str(e)
            logger.exception(f"查询流程节点运行出现异常：{error}")
            update_task_status(task_id, TASK_STATUS_FAILED)
            set_task_result(task_id=task_id, key="error", value=error)
            if is_stream:
                self._push_progress_snapshot(task_id)
                push_sse_event(
                    task_id=task_id,
                    event=SSEEvent.FINAL,
                    data={"answer": "", "error": error}
                )
            return state

    def get_task_result(self, task_id: str) -> str:
        return get_task_result(task_id=task_id, key="answer")

    def get_task_error(self, task_id: str) -> str:
        return get_task_result(task_id=task_id, key="error")

    def _push_progress_snapshot(self, task_id: str) -> None:
        push_sse_event(
            task_id=task_id,
            event=SSEEvent.PROGRESS,
            data={
                "status": get_task_status(task_id),
                "done_list": get_done_task_list(task_id),
                "running_list": get_running_task_list(task_id),
                "durations": get_node_durations(task_id),
            }
        )
