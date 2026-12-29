"""节点共用的基础状态和值类型；具体节点及配置定义在 nodes/ 对应模块。"""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field,
    StrictInt, StrictStr, field_validator,
)


# 前端使用 JavaScript number，版本号必须在其安全整数范围内。
safeInteger = 9007199254740991
Version = Annotated[StrictInt, Field(ge=1, le=safeInteger)]


def validateText(value: str) -> str:
    if "\x00" in value:
        raise ValueError("文本不能包含空字符")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise ValueError("文本必须为有效的 UTF-8 字符") from None
    return value


def trimName(value: object) -> object:
    # 只裁剪字符串；其他类型交给 StrictStr 拒绝，不擅自转换成字符串。
    if isinstance(value, str):
        return value.strip()
    return value


Utf8Text = Annotated[StrictStr, AfterValidator(validateText)]
Name = Annotated[
    Utf8Text,
    BeforeValidator(trimName),
    Field(min_length=1, max_length=200),
]


class DataModel(BaseModel):
    # 拒绝请求中未声明的字段，并避免在错误中回显可能敏感的原始输入。
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class Position(DataModel):
    x: Annotated[float, Field(strict=True, ge=-1000000, le=1000000, allow_inf_nan=False)]
    y: Annotated[float, Field(strict=True, ge=-1000000, le=1000000, allow_inf_nan=False)]

    @field_validator("x", "y")
    @classmethod
    def normalizeZero(cls, value: float) -> float:
        if value:
            return value
        return 0.0


class TextToken(DataModel):
    type: Literal["text"]
    text: Utf8Text


class ReferenceToken(DataModel):
    type: Literal["reference"]
    sourceNodeId: UUID
    sourceHandle: Literal["text", "image", "video", "audio"]


PromptToken = Annotated[TextToken | ReferenceToken, Field(discriminator="type")]


class ReferenceOrder(DataModel):
    # in 是 Python 关键字；内部叫 inValues，JSON 仍使用前端约定的 "in"。
    inValues: list[StrictStr] = Field(alias="in", max_length=100)


class EmptyConfig(DataModel):
    """当前文本和普通素材节点没有专属配置；未知字段仍会被拒绝。"""


class NodeHandle(DataModel):
    id: str
    type: Literal["source", "target"]
    dataType: Literal["STRING", "IMAGE", "VIDEO", "AUDIO"] | list[Literal["STRING", "IMAGE", "VIDEO", "AUDIO"]]
    label: str


class NodeSource(DataModel):
    """入边保留目标端口，区分同一文本用于风格还是歌词。"""

    sourceNodeId: UUID
    sourceHandle: str
    targetHandle: str


class NodeState(DataModel):
    """已存在节点的共同状态；与字段可省略的创建请求分开。"""

    id: UUID
    canvasId: UUID
    label: Name
    position: Position
    configRevision: Version
    activeJobId: UUID | None
    deletedAt: datetime | None


class ImageReference(DataModel):
    """生成时固定的图片输入。上游替换输出后，这些值仍然指向原资源。"""

    sourceNodeId: UUID
    sourceHandle: Literal["image"]
    assetId: UUID
    storageKey: str
    mimeType: Literal["image/png", "image/jpeg", "image/webp"]
    byteSize: int
    sha256: str
    width: int
    height: int


class PreparedReference(DataModel):
    """准备后的临时地址单独保存，不写回不可变的生成输入快照。"""

    assetId: UUID
    url: str
    expiresAt: datetime
