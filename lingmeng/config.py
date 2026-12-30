"""从环境变量构造并校验启动配置，不在业务函数内反复读取配置。"""

import os
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError


projectRoot = Path(__file__).resolve().parents[1]


class ApiConfig(BaseModel):
    # Pydantic 模型负责运行时校验；frozen=True 防止启动后意外修改配置。
    # SecretStr 防止普通打印泄露凭据，真正连接时才通过 get_secret_value 取值。
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    databaseUrl: SecretStr
    dataDirectory: Path = projectRoot / "data"
    frontendOrigin: str = "http://127.0.0.1:5173"
    apiHost: Literal["127.0.0.1"] = "127.0.0.1"
    apiPort: int = Field(default=8000, ge=1, le=65535)
    enableOpenApi: bool = False
    mcpAccessToken: SecretStr | None = None
    mediaApiKey: SecretStr | None = None
    mediaProxyUrl: str | None = None
    mediaDownloadHosts: str = "upload.apimart.ai,getapib.org"
    mediaApiBase: Literal["https://api.apimart.ai/v1"] = "https://api.apimart.ai/v1"
    mediaConnectionId: str = Field(default="apimartLocal", pattern=r"^[a-zA-Z][a-zA-Z0-9]{0,63}$")
    mediaConfigVersion: int = Field(default=1, ge=1, le=9007199254740991)
    mediaProbePath: Path | None = None
    agentFfmpegPath: Path | None = None
    brokerUrl: SecretStr | None = None
    workerConcurrency: int = Field(default=2, ge=1, le=8)
    agentApiKey: SecretStr | None = None
    agentBaseUrl: str | None = None
    agentModel: str | None = Field(default=None, min_length=1, max_length=120)
    agentSupportsImages: bool = False
    agentImageMaxDimension: int = Field(default=2048, ge=512, le=4096)
    agentImageMaxBytes: int = Field(default=4194304, ge=65536, le=8388608)
    agentInputMaxBytes: int = Field(default=16777216, ge=1048576, le=33554432)
    agentInputTokenBudget: int | None = Field(default=None, ge=8000, le=2000000)
    agentContextWindow: int | None = Field(default=None, ge=16000, le=2000000)
    agentOutputTokenReserve: int = Field(default=4096, ge=1024, le=16384)
    agentContextSafetyTokens: int | None = Field(default=None, ge=1024, le=16384)
    agentSummaryMaxCharacters: int = Field(default=4000, ge=500, le=8000)
    agentRecentExchanges: int = Field(default=6, ge=2, le=20)
    embeddingApiKey: SecretStr | None = None

    @property
    def agentInputLimit(self) -> int:
        deepseek = bool(self.agentBaseUrl and urlsplit(self.agentBaseUrl).hostname == "api.deepseek.com" and self.agentModel in {
            "deepseek-flash", "deepseek-v4-pro", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp",
        })
        window = self.agentContextWindow or (1048576 if deepseek else 65536)
        safety = self.agentContextSafetyTokens or (12288 if deepseek else 4096)
        available = window - self.agentOutputTokenReserve - safety
        return min(self.agentInputTokenBudget or available, available)

    @model_validator(mode="after")
    def validateAgentBudget(self) -> "ApiConfig":
        if self.agentInputLimit < 8000:
            raise ValueError("模型窗口扣除输出预留与安全余量后，输入预算至少为 8000")
        return self

    @field_validator("mcpAccessToken")
    @classmethod
    def validateMcpAccessToken(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", value.get_secret_value()):
            raise ValueError("mcpAccessToken 必须为 32 至 256 位的 URL 安全凭证")
        return value

    @field_validator("agentBaseUrl")
    @classmethod
    def validateAgentBaseUrl(cls, value: str | None) -> str | None:
        if value is None:
            return value
        try:
            parts = urlsplit(value)
            localHttp = parts.scheme == "http" and parts.hostname in {"127.0.0.1", "localhost", "::1"}
            valid = (
                (parts.scheme == "https" or localHttp)
                and bool(parts.hostname)
                and not (parts.username or parts.password or parts.query or parts.fragment)
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("agentBaseUrl 必须是无凭据的 HTTPS 地址或本机 HTTP 地址")
        return value.rstrip("/")

    @field_validator("mediaProbePath")
    @classmethod
    def validateMediaProbe(cls, value: Path | None) -> Path | None:
        if value is not None and (not value.is_absolute() or not value.is_file()):
            raise ValueError("mediaProbePath 必须为已有 ffprobe 可执行文件的绝对路径")
        return value

    @field_validator("agentFfmpegPath")
    @classmethod
    def validateAgentFfmpeg(cls, value: Path | None) -> Path | None:
        if value is not None and (not value.is_absolute() or not value.is_file()):
            raise ValueError("agentFfmpegPath 必须为已有 ffmpeg 可执行文件的绝对路径")
        return value

    @field_validator("mediaDownloadHosts")
    @classmethod
    def validateMediaHosts(cls, value: str) -> str:
        hosts = value.split(",")
        valid = bool(hosts) and len(hosts) <= 10
        hostPattern = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+"
        for host in hosts:
            if not re.fullmatch(hostPattern, host):
                valid = False
                break
        if not valid:
            raise ValueError("mediaDownloadHosts 必须是逗号分隔的明确 HTTPS 域名，不支持通配符")
        return value

    @field_validator("mediaProxyUrl")
    @classmethod
    def validateMediaProxy(cls, value: str | None) -> str | None:
        if value is None:
            return value
        try:
            parts = urlsplit(value)
            valid = (
                parts.scheme == "http"
                and parts.hostname == "127.0.0.1"
                and parts.port is not None
                and parts.netloc == f"127.0.0.1:{parts.port}"
                and not (parts.path or parts.query or parts.fragment)
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("mediaProxyUrl 只允许无凭据的本机 http://127.0.0.1:端口")
        return value

    @field_validator("brokerUrl")
    @classmethod
    def validateBrokerUrl(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return value
        try:
            parts = urlsplit(value.get_secret_value())
            valid = (
                parts.scheme == "amqp"
                and parts.hostname in {"127.0.0.1", "localhost", "::1"}
                and parts.port == 5672
                and bool(parts.username and parts.password)
                and parts.path == "/toonflow"
                and not (parts.query or parts.fragment)
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("brokerUrl 必须指向本机 5672 端口的 toonflow vhost，并包含独立账号凭据")
        return value

    @field_validator("databaseUrl")
    @classmethod
    def validateDatabaseUrl(cls, value: SecretStr) -> SecretStr:
        try:
            databaseUrl = make_url(value.get_secret_value())
            valid = (
                databaseUrl.drivername == "postgresql+psycopg"
                and databaseUrl.host in {"127.0.0.1", "localhost", "::1"}
                and bool(databaseUrl.username and databaseUrl.password and databaseUrl.database)
                and databaseUrl.database not in {"postgres", "template0", "template1"}
                and not databaseUrl.query
            )
        except (ArgumentError, TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError("databaseUrl 必须是带凭据的本机 postgresql+psycopg 独立业务数据库地址")
        return value

    @field_validator("dataDirectory")
    @classmethod
    def validateDataDirectory(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError("dataDirectory 必须为绝对路径")
        return value.resolve()

    @field_validator("frontendOrigin")
    @classmethod
    def validateFrontendOrigin(cls, value: str) -> str:
        try:
            origin = urlsplit(value)
            valid = (
                origin.scheme == "http"
                and origin.hostname == "127.0.0.1"
                and origin.port is not None
                and origin.netloc == f"127.0.0.1:{origin.port}"
                and not (origin.path or origin.query or origin.fragment)
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("frontendOrigin 必须为 http://127.0.0.1:端口，不带路径")
        return value


def readConfig() -> ApiConfig:
    # 只读取模型声明过的环境变量，避免把其他系统环境变量当成配置传入。
    values = {}
    for fieldName in ApiConfig.model_fields:
        if fieldName in os.environ:
            values[fieldName] = os.environ[fieldName]
    return ApiConfig.model_validate(values)
