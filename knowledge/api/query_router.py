import asyncio
from functools import partial
from typing import Union

import uvicorn
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from knowledge.core.deps import get_query_service
from knowledge.core.paths import get_front_page_dir
from knowledge.schema.query_schema import (
    HistoryClearResponse,
    HistoryResponse,
    QueryRequest,
    QueryResponse,
    StreamSubmitResponse,
    TaskStatusResponse,
)
from knowledge.services.query_service import QueryService
from knowledge.utils.mongo_history_util import clear_history, get_recent_messages
from knowledge.utils.sse_util import create_sse_queue, sse_generator
from knowledge.utils.task_util import get_task_info, get_task_result

# 1. 创建 FastAPI
app = FastAPI(description="掌柜智库查询服务", version="v1.0")

# 2. 跨域配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. 挂载静态文件
static_resource_page_dir = get_front_page_dir()
if static_resource_page_dir:
    app.mount("/chat", StaticFiles(directory=static_resource_page_dir), name="chat")
    app.mount("/front", StaticFiles(directory=static_resource_page_dir), name="front")


@app.post("/query", response_model=Union[StreamSubmitResponse, QueryResponse])
async def query(
        request: QueryRequest,
        background_tasks: BackgroundTasks,
        query_service: QueryService = Depends(get_query_service),
) -> Union[StreamSubmitResponse, QueryResponse]:
    query_text = request.query.strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="query 不能为空")

    session_id = request.session_id or query_service.generate_session_id()
    task_id = query_service.generate_task_id()

    if request.is_stream:
        create_sse_queue(task_id)
        background_tasks.add_task(
            query_service.run_query_graph,
            session_id=session_id,
            task_id=task_id,
            query=query_text,
            is_stream=True,
        )
        return StreamSubmitResponse(
            message="查询请求已经提交",
            session_id=session_id,
            task_id=task_id,
        )

    event_loop = asyncio.get_event_loop()
    func_with_args = partial(
        query_service.run_query_graph,
        session_id,
        task_id,
        query_text,
        False,
    )
    await event_loop.run_in_executor(None, func_with_args)
    task_info = get_task_info(task_id)

    return QueryResponse(
        message="查询请求已完成",
        session_id=session_id,
        task_id=task_id,
        answer=query_service.get_task_result(task_id),
        error=query_service.get_task_error(task_id),
        running_list=task_info.get("running_list", []),
        done_list=task_info.get("done_list", []),
        durations=task_info.get("durations", {}),
    )


@app.get("/stream/{task_id}")
async def stream(task_id: str, request: Request):
    return StreamingResponse(
        content=sse_generator(task_id, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.get("/status/{task_id}", response_model=TaskStatusResponse)
def status(task_id: str):
    task_info = get_task_info(task_id)
    return {
        **task_info,
        "answer": get_task_result(task_id, "answer", ""),
        "error": get_task_result(task_id, "error", ""),
    }


@app.get("/history/{session_id}", response_model=HistoryResponse)
async def get_history(session_id: str, limit: int = 50):
    try:
        items = get_recent_messages(session_id=session_id, limit=limit)
        items.reverse()
        return HistoryResponse(session_id=session_id, items=items)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"history error: {e}") from e


@app.delete("/history/{session_id}", response_model=HistoryClearResponse)
async def clear_chat_history(session_id: str):
    deleted_count = clear_history(session_id)
    return HistoryClearResponse(
        message="History cleared",
        deleted_count=deleted_count,
    )


if __name__ == "__main__":
    uvicorn.run(
        app=app,
        host="0.0.0.0",
        port=8001,
        log_level="info",
    )
