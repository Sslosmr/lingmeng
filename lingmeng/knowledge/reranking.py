"""在固定的混合候选中按查询与正文的相关性重排。"""

import math
import unicodedata
from threading import Event

import httpx

from lingmeng.apiErrors import ApiError
from lingmeng.config import ApiConfig


rerankModel = "BAAI/bge-reranker-v2-m3"
rerankPairByteLimit = 7680


def candidateText(chunk: dict, title: str) -> str:
    heading = " / ".join([title, *chunk["locator"]["headingPath"]])
    heading = heading.encode("utf-8")[:512].decode("utf-8", errors="ignore")
    # 入库时 searchText 的尾部是完整原文子段，最多 1000 个 Unicode 字符。
    body = chunk["searchText"][-(chunk["end"] - chunk["start"]):]
    return f"{heading}\n{body}"


class KnowledgeReranker:
    def __init__(self, config: ApiConfig) -> None:
        self.key = config.embeddingApiKey
        self.client = httpx.Client(trust_env=False)

    def score(self, query: str, documents: list[str], timeout: float, stopped: Event) -> tuple[list[float], dict]:
        if stopped.is_set():
            raise InterruptedError("重排已停止")
        if not self.key or not self.key.get_secret_value().strip():
            raise ApiError(503, "rerankNotConfigured", "重排服务未配置")
        # ACT: 保留完整的入库子段，用规范化后的字节数限制请求，不在服务端加载模型 tokenizer。
        queryBytes = len(unicodedata.normalize("NFKC", query).encode("utf-8"))
        if any(queryBytes + len(unicodedata.normalize("NFKC", text).encode("utf-8")) > rerankPairByteLimit
               for text in documents):
            raise ApiError(422, "rerankInputTooLarge", "重排输入超过单对长度预算")
        try:
            response = self.client.post(
                "https://api.siliconflow.cn/v1/rerank",
                headers={"Authorization": f"Bearer {self.key.get_secret_value()}"},
                json={"model": rerankModel, "query": query, "documents": documents, "top_n": len(documents),
                      "return_documents": False, "max_chunks_per_doc": 1},
                timeout=httpx.Timeout(timeout, connect=min(3, timeout)),
            )
        except httpx.HTTPError:
            raise ApiError(503, "rerankUnavailable", "重排服务连接失败或超时") from None
        if stopped.is_set():
            raise InterruptedError("重排已停止")
        if response.status_code != 200:
            raise ApiError(503, "rerankRejected", f"重排服务未接受请求（HTTP {response.status_code}）")
        try:
            data = response.json()
            scores = {}
            for item in data["results"]:
                index, score = item["index"], item["relevance_score"]
                if type(index) is not int or index in scores or type(score) not in {float, int} or not math.isfinite(score):
                    raise ValueError("重排结果身份或分数无效")
                scores[index] = score
            if scores.keys() != set(range(len(documents))):
                raise ValueError("重排结果未覆盖原候选")
        except (ValueError, KeyError, TypeError, OverflowError):
            raise ApiError(502, "invalidRerankResponse", "重排服务返回的索引或分数无效") from None

        meta = data.get("meta")
        tokenUsage = meta.get("tokens") if isinstance(meta, dict) else None
        tokens = tokenUsage.get("input_tokens") if isinstance(tokenUsage, dict) else None
        return [scores[index] for index in range(len(documents))], {
            "requests": 1, "inputTokens": tokens if type(tokens) is int and tokens >= 0 else None,
        }

    def close(self) -> None:
        self.client.close()
