from functools import lru_cache

from knowledge.services.query_service import QueryService
from knowledge.services.upload_service import UploadService


@lru_cache
def get_upload_service():
    return UploadService()

@lru_cache
def get_query_service():
    return QueryService()
