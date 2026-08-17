import json
import time
from pathlib import Path
from knowledge.processor.import_process.base import BaseNode
from knowledge.processor.import_process.exceptions import StateFieldError
from knowledge.processor.import_process.state import ImportGraphState, get_default_state
from knowledge.utils.task_util import add_running_task, add_done_task, add_node_duration


class EntryNode(BaseNode):

    name = "entry_node"
    def process(self,state:ImportGraphState) -> ImportGraphState:
        self.log_step("Step1","获取并校验State参数")
        # 1.校验state参数 import_file_path, file_dir
        import_file_path = state.get("import_file_path")
        file_dir = state.get("file_dir")

        # 2.校验参数
        if not import_file_path:
            raise StateFieldError(
                node_name=self.name,
                field_name="import_file_path",
                message="导入文件不能为空"
            )

        if not file_dir:
            raise StateFieldError(
                node_name=self.name,
                field_name="file_dir",
                message="导入文件目录不能为空"
            )

        # 3.检查文件是否存在
        self.log_step("Step2","检查文件是否存在")
        path = Path(import_file_path)
        if not path.exists():
            raise StateFieldError(
                node_name=self.name,
                field_name="import_file_path",
                message="导入文件不存在"
            )

        # 4.判断文件类型
        self.log_step("Step3","判断文件类型")
        ext = path.suffix.lower()
        if ext == ".pdf":
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = import_file_path
        elif ext == ".md":
            state["is_md_read_enabled"] = True
            state["md_path"] = import_file_path
        else:
            raise StateFieldError(
                node_name=self.name,
                field_name="import_file_path",
                message="不支持的文件类型"
            )

        state["file_title"] = path.stem

        return state

# 测试
