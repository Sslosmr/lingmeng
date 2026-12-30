"""固定一套向量配置。远端调用不持有数据库连接，调用方按批次保存结果。"""

import math
import re
import unicodedata
from threading import Event

import httpx

from lingmeng.apiErrors import ApiError
from lingmeng.config import ApiConfig


embeddingProfile = {
    "provider": "siliconflow", "model": "Qwen/Qwen3-Embedding-8B", "dimensions": 1024,
    "normalization": "nfkcWhitespaceLowerV1", "documentTemplate": "searchTextV1",
    "queryInstruction": "Given a question about project scripts, characters or production rules, retrieve passages that answer it.",
}


def normalizeQuery(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value)).strip().lower()


class EmbeddingService:
    def __init__(self, config: ApiConfig) -> None:
        self.key = config.embeddingApiKey
        self.client = httpx.Client(trust_env=False)

    @property
    def configured(self) -> bool:
        return bool(self.key and self.key.get_secret_value().strip())

    def embed(self, texts: list[str], stopped: Event, timeout: float = 20, attempts: int = 1) -> tuple[list[list[float]], dict]:
        if not self.configured:
            raise ApiError(503, "embeddingNotConfigured", "向量模型未配置，请设置 embeddingApiKey")
        if not 1 <= len(texts) <= 16 or any(not value.strip() for value in texts):
            raise ApiError(422, "invalidEmbeddingInput", "每批向量输入须包含 1～16 个非空片段")
        for attempt in range(attempts):
            if stopped.is_set():
                raise InterruptedError("向量处理已停止")
            try:
                response = self.client.post(
                    "https://api.siliconflow.cn/v1/embeddings",
                    headers={"Authorization": f"Bearer {self.key.get_secret_value()}"},
                    json={"model": embeddingProfile["model"], "dimensions": embeddingProfile["dimensions"],
                          "encoding_format": "float", "input": texts},
                    timeout=httpx.Timeout(timeout, connect=min(5, timeout)),
                )
            except httpx.HTTPError:
                if attempt + 1 < attempts and not stopped.wait(1):
                    continue
                raise ApiError(503, "embeddingUnavailable", "向量服务连接失败或超时，可稍后继续") from None
            if response.status_code == 429 or response.status_code >= 500:
                if attempt + 1 < attempts and not stopped.wait(1):
                    continue
            if response.status_code != 200:
                raise ApiError(503, "embeddingRejected", f"向量服务未接受请求（HTTP {response.status_code}）")
            try:
                data = response.json()
                rows = sorted(data["data"], key=lambda row: row["index"])
                if [row["index"] for row in rows] != list(range(len(texts))):
                    raise ValueError("向量顺序无效")
                if data["model"] != embeddingProfile["model"]:
                    raise ValueError("向量模型不匹配")
                vectors = []
                for row in rows:
                    values = row["embedding"]
                    if len(values) != embeddingProfile["dimensions"] or any(
                        isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) for value in values
                    ):
                        raise ValueError("向量维度或数值无效")
                    norm = math.sqrt(sum(value * value for value in values))
                    if not math.isfinite(norm) or norm == 0:
                        raise ValueError("向量长度无效")
                    vectors.append([value / norm for value in values])
                tokens = data.get("usage", {}).get("prompt_tokens")
                usage = {"requests": attempt + 1, "inputTokens": tokens if type(tokens) is int and tokens >= 0 else None}
            except (ValueError, KeyError, TypeError, OverflowError):
                raise ApiError(502, "invalidEmbeddingResponse", "向量服务返回的模型、顺序、维度或数值无效") from None
            if stopped.is_set():
                raise InterruptedError("向量处理已停止，本批未提交")
            return vectors, usage
        raise ApiError(503, "embeddingUnavailable", "向量服务暂时不可用")

    def query(self, query: str, stopped: Event, timeout: float) -> tuple[list[float], dict]:
        text = f"Instruct: {embeddingProfile['queryInstruction']}\nQuery: {normalizeQuery(query)}"
        vectors, usage = self.embed([text], stopped, timeout)
        return vectors[0], usage

    def close(self) -> None:
        self.client.close()
