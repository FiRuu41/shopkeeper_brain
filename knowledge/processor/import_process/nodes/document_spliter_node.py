import logging
import os
import re
import json
from typing import Tuple, List, Dict, Any

from knowledge.processor.import_process.base import BaseNode, T, setup_logging
from knowledge.processor.import_process.exceptions import DocumentSplitError
from knowledge.processor.import_process.state import ImportGraphState
from knowledge.utils.markdown_utils import MarkdownTableLinearizer
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DocumentSpliterNode(BaseNode):
    name = "document_spliter_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        self.log_step("Step1","正在获取文档内容和标题")
        md_content,file_title = self._get_inputs(state)

        self.log_step("Step2", "正在按照文档标题切分文档")
        section_list = self._split_by_headings(md_content,file_title)

        self.log_step("Step3", "正在进行二次切分与合并处理")
        final_section_list = self._split_and_merge_sections(section_list)

        self.log_step("Step4", "正在组装最终结果")
        chunks = self._assmbel_chunks(final_section_list)

        self.log_step("Step5", "正在备份chunks")
        self._backup_chunks(state,chunks)

        self.log_step("Step6", "正在返回最终结果")
        state["chunks"] = chunks
        self._log_summary(md_content, chunks)


        return state

    def _get_inputs(self, state:ImportGraphState) -> Tuple[str,str]:
        # 1. 获取并验证 md_content
        md_content = state.get("md_content")
        if md_content:
            md_content = md_content.replace("\r\n","\n").replace("\r","\n")
        else:
            raise DocumentSplitError(
                node_name=self.name,
                message="未找到md文档数据"
            )

        # 2. 获取文件标题
        file_title = state.get("file_title","")
        return md_content,file_title

    def _split_by_headings(self, md_content, file_title) -> List[Dict[str,Any]]:
        """
        Args:
            md_content: 文档内容
            file_title: 文档标题
        Returns:
            [
                {
                    "file_title":"RS-12万用表",
                    "parent_title":"父标题",
                    "title":"标题",
                    "body":"内容部分"
                }
            ]

        """

        is_in_code_block = False
        section_list = []
        current_section = []
        current_title = ""
        current_title_level = 0
        hierarchy = [""]*7

        def _get_section():
            # a.内容
            body_content = "\n".join(current_section)
            if body_content:
                # b.标题
                title = current_title if current_title else file_title
                # c.父标题
                parent_title = ""
                for i in range(current_title_level - 1, 0, -1):
                    if hierarchy[i]:
                        parent_title = hierarchy[i]
                        break
                parent_title = parent_title if parent_title else file_title
                # 对body_content的表格进行文本化
                body_content = MarkdownTableLinearizer.process(body_content)
                # d.构造section
                section_list.append({
                    "file_title": file_title,
                    "parent_title": parent_title,
                    "title": title,
                    "body": body_content
                })



        content_lines = md_content.split("\n")
        # 定义md文档的标题正则表达式
        title_pattern = re.compile(r"^\s*(#{1,6})\s+(.+)")
        # 遍历md文档内容的每一行
        for line in content_lines:
            line = line.strip()
            if line.startswith("```") or line.startswith("~~~"):
                is_in_code_block = not is_in_code_block
            # 匹配标题行
            match = None
            if not is_in_code_block:
                match = title_pattern.match(line)
            if match:
                # 将current_section的内容构建成一个section
                _get_section()
                # 完整section构建之后
                current_section = []
                current_title_level = len(match.group(1))  # 标题级别
                current_title = line # 标题
                hierarchy[current_title_level] = current_title
                for i in range(current_title_level+1,len(hierarchy)):
                    hierarchy[i] = ""
            else:
                current_section.append(line)
        # 构建最后一个section
        _get_section()
        # 按标题完成切分后，输出数据块列表摘要
        # self._log_summary(md_content,section_list)
        return section_list

    def _log_summary(self, raw_content, sections):
        lines_count = raw_content.count("\n") + 1
        self.logger.info(f"原文档行数: {lines_count}")
        self.logger.info(f"最终切分章节数: {len(sections)}")
        self.logger.info(f"最大切片长度: {self.config.max_content_length}")

        if sections:
            self.logger.info("章节预览:")
            for i, sec in enumerate(sections[:5]):
                title = sec.get("title", "")[:50]
                self.logger.info(f"  {i + 1}. {title}...")
            if len(sections) > 5:
                self.logger.info(f"  ... 还有 {len(sections) - 5} 个章节")

    def _split_and_merge_sections(self, section_list:List[Dict[str,Any]]) -> List[Dict[str,Any]]:
        # 先对长的section进行二次切分
        splitted_section_list = self._split_long_sections(section_list)
        # 再对短的section进行合并
        final_section_list = self._merge_short_sections(splitted_section_list)
        # 返回切分/合并后的section列表
        return final_section_list

    def _split_long_sections(self, section_list:List[Dict[str,Any]]) -> List[Dict[str,Any]]:
        splitted_section_list = []
        for section in section_list: # title body
            file_title = section.get("file_title","")
            parent_title = section.get("parent_title","")
            title = section.get("title","")
            body_content = section.get("body","")
            total_len = len(f"{title}\n\n{body_content}")
            if total_len > self.config.max_content_length:
                # 切分
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.config.max_content_length - len(title + "\n\n"),
                    chunk_overlap=0,
                    separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
                    keep_separator=False  # 切分后的内容是否保留分隔符
                )
                texts = text_splitter.split_text(body_content)
                # 对切分后的texts列表中的每个文本都构造一个section
                for i,text in enumerate(texts):
                    splitted_section_list.append({
                        "file_title": file_title,
                        "parent_title": parent_title,
                        "title": title,
                        "body": text,
                        "part": i+1
                    })
            else:
                splitted_section_list.append(section)
        return splitted_section_list

    def _merge_short_sections(self, splitted_section_list:List[Dict[str,Any]]) -> List[Dict[str,Any]]:
        """
        贪心累加算法
        Args:
            splitted_section_list:
        Returns:
            final_section_list
        """
        final_section_list = []
        if not splitted_section_list:
            return final_section_list
        # 获取第一个section
        current_section = splitted_section_list[0]
        # 从splitted_section_list取出下一个section
        for i in range(1,len(splitted_section_list)):
            next_section = splitted_section_list[i]
            is_same_parent = current_section.get("parent_title") == next_section.get("parent_title")
            # 判断current_section的长度是否小于最小阈值
            current_section_len = len(current_section.get("title")+"\n\n"+current_section.get("body"))
            # 是否合并
            if is_same_parent and current_section_len < self.config.min_content_length:
                # 合并
                current_section["body"] = current_section.get("title") + "\n\n" + current_section.get("body") + "\n\n" + next_section.get("title") + "\n\n" + next_section.get("body")
                current_section["title"] = current_section["parent_title"]
                if "part" in next_section:
                    current_section["part"] = next_section["part"]
            else:
                # 不合并
                final_section_list.append(current_section)
                current_section = next_section
        # 添加最后一个section
        final_section_list.append(current_section)
        # 对final_section_list中带有part的section重新进行编号
        """
            {
                "标题1":1,
                "标题2":1,
            }
        """
        order_dict = {}
        result_list = []
        for section in final_section_list:
            if "part" in section:
                title = section.get("parent_title")
                part_index = order_dict.get(title, 0) + 1
                section["part"] = part_index
                order_dict[title] = part_index
            result_list.append(section)
        return result_list

    def _assmbel_chunks(self, final_section_list:List[Dict[str,Any]]) -> List[Dict[str,Any]]:
        chunks = []
        for section in final_section_list:
            file_title = section.get("file_title","")
            parent_title = section.get("parent_title", "")
            title = section.get("title", "")
            body = section.get("body", "")
            content = f"{title}\n\n{body}"
            chunk = {
                "file_title":file_title,
                "parent_title":parent_title,
                "title":title,
                "content":content
            }
            if "part" in section:
                chunk["part"] = section.get("part")
            chunks.append(chunk)
        return chunks

    def _backup_chunks(self, state, sections):
        # 优先使用 file_dir，兼容 local_dir
        local_dir = state.get("file_dir", state.get("local_dir", ""))
        if not local_dir:
            self.logger.debug("未设置 file_dir/local_dir，跳过备份")
            return

        try:
            os.makedirs(local_dir, exist_ok=True)
            output_path = os.path.join(local_dir, "chunks.json")
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(sections, f, ensure_ascii=False, indent=4)
            self.logger.info(f"已备份到: {output_path}")
        except Exception as e:
            self.logger.warning(f"备份失败: {e}")
