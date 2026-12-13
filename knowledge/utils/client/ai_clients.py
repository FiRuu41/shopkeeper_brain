import threading
from typing import Optional
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from pymilvus.model.hybrid import BGEM3EmbeddingFunction
from FlagEmbedding import FlagReranker
from knowledge.utils.client.client_base import BaseClientManager

load_dotenv()


class AIClients(BaseClientManager):
    """AI 模型类客户端"""

    _text_client: Optional[ChatOpenAI] = None
    _text_lock = threading.Lock()
    _json_client: Optional[ChatOpenAI] = None
    _json_lock = threading.Lock()

    # Embedding
    _bge_m3_client: Optional[BGEM3EmbeddingFunction] = None
    _bge_m3_lock = threading.Lock()
    # BGE-Rerank
    _bge_rerank_client: Optional[FlagReranker] = None
    _bge_rerank_lock = threading.Lock()

    @classmethod
    def get_llm_client(cls, response_format: bool = True) -> ChatOpenAI:
        """文本和图片共用 DeepSeek Flash，按是否需要 JSON 分开缓存。"""
        if response_format:
            return cls._get_or_create("_json_client", cls._json_lock, lambda: cls._create_llm_client(True))
        return cls._get_or_create("_text_client", cls._text_lock, lambda: cls._create_llm_client(False))

    @classmethod
    def _create_llm_client(cls, response_format: bool) -> ChatOpenAI:
        thinking = cls._require_env("DEEPSEEK_THINKING_ENABLED").strip().lower()
        if thinking not in ("true", "false"):
            raise ValueError("DEEPSEEK_THINKING_ENABLED 必须为 true 或 false")
        enabled = thinking == "true"
        return ChatOpenAI(
            model=cls._require_env("DEEPSEEK_MODEL"),
            base_url=cls._require_env("DEEPSEEK_BASE_URL"),
            api_key=cls._require_env("DEEPSEEK_API_KEY"),
            use_responses_api=False,
            reasoning_effort=cls._require_env("DEEPSEEK_REASONING_EFFORT") if enabled else None,
            extra_body={"thinking": {"type": "enabled" if enabled else "disabled"}},
            model_kwargs={"response_format": {"type": "json_object"}} if response_format else {},
        )

    # ── BGE-M3嵌入模型客户端 ──
    @classmethod
    def get_bge_m3_client(cls):
        return cls._get_or_create("_bge_m3_client", cls._bge_m3_lock, cls._create_bge_m3_client)

    @classmethod
    def _create_bge_m3_client(cls):
        """
        创建bge_m3 客户端
        Returns:
        """

        try:
            # 1. 获取环境变量
            model_name = cls._require_env('BGE_M3_PATH')
            device = cls._require_env('BGE_DEVICE')
            fp16_str = cls._require_env('BGE_FP16')

            fp16 = fp16_str.lower() in ("true", "1")
            # 2. 创建
            bge_m3_ef = BGEM3EmbeddingFunction(
                model_name=model_name,
                device=device,
                use_fp16=fp16
            )
            return bge_m3_ef
        except EnvironmentError as e:
            raise

        except Exception as e:
            raise ConnectionError(f"BGE_M3嵌入模型客户端创建失败: {e}") from e

    # ── BGE-重排序模型客户端 ──
    @classmethod
    def get_bge_rerank_client(cls):
        return cls._get_or_create("_bge_rerank_client",
                                  cls._bge_rerank_lock,
                                  cls._create_bge_rerank_client)

    @classmethod
    def _create_bge_rerank_client(cls):
        """
        创建bge_m3 重排序模型客户端
        Returns:
        """

        try:
            # 1. 获取环境变量
            model_name_or_path = cls._require_env('BGE_RERANKER_LARGE')
            device = cls._require_env('BGE_DEVICE')
            fp16_str = cls._require_env('BGE_FP16')
            fp16 = fp16_str.lower() in ("true", "1")

            # 2. 创建
            reranker = FlagReranker(
                model_name_or_path=model_name_or_path,
                device=device,
                use_fp16=fp16
            )

            return reranker
        except EnvironmentError as e:
            raise

        except Exception as e:
            raise ConnectionError(f"BGE-M3重排序模型客户端创建失败: {e}") from e


if __name__ == '__main__':
    # llm_client: ChatOpenAI = AIClients.get_llm_client()
    #
    # llm_response = llm_client.invoke("请您给我讲一个笑话，要求输出格式是一个json")
    #
    # llm_result = llm_response.content
    #
    # import json
    #
    # result = json.loads(llm_result)
    #
    # print(result)
    #
    print(AIClients.get_bge_rerank_client())
