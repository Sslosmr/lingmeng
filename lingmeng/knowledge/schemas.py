"""R1 资料库边界：写操作有稳定身份，导入明确指定原始对象和版本。"""

from typing import Literal
from uuid import UUID

from pydantic import Field, StrictBool, StrictInt, model_validator

from lingmeng.nodes.nodeModels import DataModel, Name, Utf8Text, Version
from lingmeng.schemas import CommandInput


class UploadInput(CommandInput):
    name: Name
    sha256: str
    byteSize: int
    expectedVersionId: UUID | None = None


class ImportInput(CommandInput):
    sourceType: Literal["attachment", "nodeDocument"]
    sourceId: UUID
    expectedRevision: Version | None = None

    @model_validator(mode="after")
    def requireRevision(self) -> "ImportInput":
        if (self.sourceType == "nodeDocument") != (self.expectedRevision is not None):
            raise ValueError("文本节点导入须提供正文版本，附件导入不接受正文版本")
        return self


class DisableInput(CommandInput):
    expectedKnowledgeRevision: StrictInt = Field(ge=0, le=9007199254740991)
    expectedVersionId: UUID


class SearchInput(DataModel):
    query: Utf8Text = Field(min_length=1, max_length=1000, description="单条明确完整的查询问题。exact 模式按单个连续字面短语匹配（不支持 OR、正则或多词并列），多组关键词请分次查询。")
    documentIds: list[UUID] | None = Field(default=None, min_length=1, max_length=100)
    mode: Literal["hybrid", "bm25", "dense", "exact"] = Field(default="hybrid", description="hybrid 为向量与 BM25 的 RRF 融合；bm25 / dense 用于单路检索；exact 精确匹配连续短语、编号或标题。")
    rerank: StrictBool = Field(default=False, description="仅 hybrid 模式可选开启相关性重排，适合同义改写较多或候选竞争激烈的问题。")
    contextMode: Literal["chunk", "neighbor", "parent"] = Field(
        default="chunk", description="chunk 仅返回命中子段；neighbor 附带相邻完整段落；parent 优先返回较短父段，过长时退回相邻段落。",
    )

    @model_validator(mode="after")
    def requireHybridForRerank(self) -> "SearchInput":
        if self.rerank and self.mode != "hybrid":
            raise ValueError("重排仅用于混合检索")
        return self


class ReindexInput(CommandInput):
    expectedVersionId: UUID


class ConfirmScopeInput(CommandInput):
    scopeId: UUID


class KnowledgeReference(DataModel):
    retrievalId: UUID
    evidenceId: UUID


class ReadPage(DataModel):
    offset: StrictInt = Field(default=0, ge=0)
    limit: StrictInt = Field(default=8000, ge=1, le=8000)


class ReadInput(ReadPage, KnowledgeReference):
    pass


class ReadCitation(ReadPage):
    citation: str = Field(description="使用资料回执的短引用，例如 [E1]。")
