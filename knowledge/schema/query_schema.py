"""查询相关 Schema 定义"""

from typing import Optional, List, Dict
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., description="查询内容")
    session_id: Optional[str] = Field(None, description="会话ID，不传则自动生成")
    is_stream: bool = Field(False, description="是否流式返回")


class QueryResponse(BaseModel):
    message: str = Field(..., description="响应消息")
    session_id: str = Field(..., description="会话ID")
    task_id: str = Field("", description="任务ID")
    answer: str = Field("", description="生成的答案")
    error: str = Field("", description="错误信息")
    running_list: List[str] = Field(default_factory=list)
    done_list: List[str] = Field(default_factory=list)
    durations: Dict[str, float] = Field(default_factory=dict)


class StreamSubmitResponse(BaseModel):
    message: str = Field(..., description="响应消息")
    session_id: str = Field(..., description="会话ID")
    task_id: str = Field(..., description="任务ID，前端用此 ID 建立 SSE 连接")


class HistoryItem(BaseModel):
    id: str = Field("", alias="_id")
    session_id: str = ""
    role: str = ""
    text: str = ""
    rewritten_query: str = ""
    item_names: List[str] = Field(default_factory=list)
    ts: Optional[float] = None


class HistoryResponse(BaseModel):
    session_id: str
    items: List[HistoryItem]


class HistoryClearResponse(BaseModel):
    message: str = Field(..., description="响应消息")
    deleted_count: int = Field(0, description="删除的历史记录数量")


class TaskStatusResponse(BaseModel):
    status: str = ""
    running_list: List[str] = Field(default_factory=list)
    done_list: List[str] = Field(default_factory=list)
    durations: Dict[str, float] = Field(default_factory=dict)
    answer: str = ""
    error: str = ""
