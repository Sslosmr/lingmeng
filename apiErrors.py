"""业务错误与“必须存在”的读取规则；不依赖画布或任务模块。"""

from typing import TypeVar


Value = TypeVar("Value")


class ApiError(Exception):
    def __init__(self, status: int, errorCode: str, message: str, **details: object) -> None:
        super().__init__(message)
        self.status = status
        self.body = {
            "code": status,
            "data": {"errorCode": errorCode, **details},
            "message": message,
        }


def required(value: Value | None) -> Value:
    """类型变量表示：传入哪种非空类型，就返回哪种类型，不做转换。"""
    if value is None:
        raise ApiError(404, "resourceNotFound", "资源不存在")
    return value
