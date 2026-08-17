import json

from fastapi import FastAPI, UploadFile, Depends,BackgroundTasks
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from knowledge.core.deps import get_upload_service
from knowledge.core.paths import get_front_page_dir
from knowledge.schema.upload_schema import UploadResponse, TaskStatusResponse
from knowledge.services.upload_service import UploadService

# 创建FastAPI实例

app = FastAPI(description="掌柜智库文档导入服务",version="1.0.0")

# 跨域处理
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态资源
page_path = get_front_page_dir()
if page_path:
    app.mount("/front",StaticFiles(directory=page_path))

# 定义路由：定义文件上传接口
@app.post("/upload",response_model=UploadResponse)
def upload_file(
        file:UploadFile,
        background_tasks:BackgroundTasks, # 后台任务管理器
        upload_service:UploadService = Depends(get_upload_service), # 注入UploadService实例
    ):
    # 处理文件上传(保存到服务器本地，保存到MinIO)
    # 调用UploadService类中的方法处理上传文件
    message, task_id, import_file_path, file_dir = upload_service.process_upload_file(file)

    # 将耗时较长的业务放在后台任务中运行
    background_tasks.add_task(
        upload_service.run_import_graph,
        import_file_path,file_dir,task_id
    )
    return UploadResponse(
        message=message,
        task_id=task_id
    )

# 定义任务状态查询接口
@app.get("/status/{task_id}",response_model=TaskStatusResponse)
def status(
        task_id: str,
        upload_service:UploadService = Depends(get_upload_service)
    ):

    result = upload_service.get_status(task_id)
    return result


if __name__ == '__main__':
    # 启动服务
    uvicorn.run(app,host="0.0.0.0",port=8001,log_level="info")
