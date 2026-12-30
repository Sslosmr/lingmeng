"""文本节点及其 Markdown 正文；版本检查和持久化由画布服务负责。"""

from datetime import datetime
from typing import Literal
from uuid import UUID

from lingmeng.nodes.nodeModels import DataModel, EmptyConfig, NodeHandle, NodeState, Utf8Text, Version


class NodeDocument(DataModel):
    id: UUID
    nodeId: UUID
    format: Literal["markdown"]
    content: Utf8Text
    revision: Version
    createdAt: datetime
    updatedAt: datetime

    def toDto(self) -> dict:
        return self.model_dump(mode="json", include={"id", "nodeId", "format", "content", "revision"})

    def updateContent(self, content: str) -> None:
        # 文档内容已经由请求模型校验；版本检查及提交仍由 CanvasService 负责。
        self.content = content
        self.revision += 1


class TextNode(NodeState):
    type: Literal["remote-textNode"]
    config: EmptyConfig

    @staticmethod
    def defaultConfig() -> EmptyConfig:
        return EmptyConfig()

    @staticmethod
    def handles() -> list[NodeHandle]:
        return [NodeHandle(id="text", type="source", dataType="STRING", label="文本输出")]
