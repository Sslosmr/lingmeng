"""数据库画布 MCP 的本机监听、鉴权和设置持久化。"""

import asyncio
import errno
import json
import os
import secrets
import socket
from hmac import compare_digest
from ipaddress import ip_address
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

import uvicorn
from mcp.server import MCPServer
from pydantic import Field, SecretStr, StrictBool, StrictInt, ValidationError, field_validator
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

from lingmeng.apiErrors import ApiError
from lingmeng.config import ApiConfig
from lingmeng.mcp.mcpCanvas import mcpPath
from lingmeng.nodes.nodeModels import DataModel


Port = Annotated[StrictInt, Field(ge=1, le=65535)]


class McpUpdate(DataModel):
    enabled: StrictBool | None = None
    preferredPort: Port | None = None


class McpSettings(DataModel):
    enabled: StrictBool
    preferredPort: Port
    token: SecretStr | None = None

    @field_validator("token")
    @classmethod
    def validateToken(cls, value: SecretStr | None) -> SecretStr | None:
        return ApiConfig.validateMcpAccessToken(value)


def saveSettings(path: Path, settings: McpSettings) -> None:
    temporary = None
    try:
        data = settings.model_dump(exclude={"token"})
        if settings.token is not None:
            data["token"] = settings.token.get_secret_value()
        with NamedTemporaryFile(dir=path.parent, prefix="mcp", delete=False) as output:
            temporary = Path(output.name)
            if os.name != "nt":
                os.fchmod(output.fileno(), 0o600)
            output.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class McpRuntime:
    def __init__(self, config: ApiConfig, server: MCPServer) -> None:
        self.config = config
        self.app = server.streamable_http_app(streamable_http_path=mcpPath, json_response=True)
        self.manager = server.session_manager
        self.path = config.dataDirectory / "mcpSettings.json"
        self.settings = McpSettings(enabled=config.mcpAccessToken is not None, preferredPort=config.apiPort)
        self.port: int | None = None
        self.listener: uvicorn.Server | None = None
        self.error: str | None = None
        self.lock = asyncio.Lock()

    def endpoint(self, port: int | None = None) -> str:
        return f"http://{self.config.apiHost}:{port or self.port or self.settings.preferredPort}{mcpPath}"

    def accessToken(self) -> SecretStr | None:
        return self.config.mcpAccessToken or self.settings.token

    def status(self) -> dict:
        # 锁定的 SDK 直接维护会话生命周期，避免另存一份过期的连接列表。
        sessions = self.manager._server_instances
        return {
            "enabled": self.settings.enabled, "preferredPort": self.settings.preferredPort,
            "defaultPort": self.config.apiPort, "port": self.port, "endpoint": self.endpoint(),
            "sessionCount": sum(not item.is_terminated for item in sessions.values()) if self.port else 0,
            "error": self.error,
        }

    def clientConfig(self) -> dict:
        token = self.accessToken()
        if self.port is None or token is None:
            raise ApiError(409, "mcpDisabled", "请先开启数据库画布 MCP")
        return {"url": self.endpoint(), "headers": {"Authorization": f"Bearer {token.get_secret_value()}"}}

    def loadSettings(self) -> McpSettings:
        try:
            return McpSettings.model_validate_json(self.path.read_bytes())
        except FileNotFoundError:
            return self.settings

    async def start(self) -> None:
        try:
            self.settings = await asyncio.to_thread(self.loadSettings)
        except (OSError, ValidationError):
            self.settings = McpSettings(enabled=False, preferredPort=self.config.apiPort)
            self.error = "无法读取数据库画布 MCP 设置，请重新保存"
            return
        if not self.settings.enabled:
            return
        try:
            await self.apply(McpUpdate(), persist=False)
        except (ApiError, OSError):
            self.error = "无法启动数据库画布 MCP，请检查首选端口和数据目录"

    async def update(self, request: McpUpdate) -> dict:
        task = asyncio.create_task(self.apply(request))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise

    async def apply(self, request: McpUpdate, *, persist: bool = True) -> dict:
        async with self.lock:
            nextSettings = self.settings.model_copy(update=request.model_dump(exclude_none=True))
            if nextSettings.enabled and not self.accessToken():
                nextSettings.token = SecretStr(secrets.token_urlsafe(32))
                persist = True
            port = None
            listener = None
            if nextSettings.enabled:
                port, listener = await self.listen(nextSettings.preferredPort)
            try:
                if persist:
                    await asyncio.to_thread(saveSettings, self.path, nextSettings)
            except OSError:
                if listener is not None and listener is not self.listener:
                    await listener.shutdown()
                raise ApiError(503, "mcpSettingsUnavailable", "无法保存数据库画布 MCP 设置") from None

            previous = self.listener
            oldPort = self.port
            self.settings, self.port, self.listener = nextSettings, port, listener
            self.error = None
            if oldPort is not None and oldPort != port:
                await self.closeSessions()
            if previous is not None and previous is not listener:
                await previous.shutdown()
            return self.status()

    async def listen(self, preferredPort: int) -> tuple[int, uvicorn.Server | None]:
        if preferredPort == self.config.apiPort:
            return preferredPort, None
        # ACT: 与原版一致，直接绑定并有限顺延，避免先探测再绑定的时间窗口。
        for port in range(preferredPort, min(preferredPort + 32, 65536)):
            if port == self.config.apiPort:
                continue
            if port == self.port and self.listener is not None:
                return port, self.listener
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                if os.name == "nt":
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((self.config.apiHost, port))
            except OSError as error:
                sock.close()
                if error.errno in {errno.EADDRINUSE, errno.EACCES, 10013, 10048}:
                    continue
                raise

            async def mcpOnly(scope: Scope, receive: Receive, send: Send) -> None:
                await self.handle(port, scope, receive, send)

            listener = uvicorn.Server(uvicorn.Config(
                mcpOnly, host=self.config.apiHost, port=port, lifespan="off", ws="none",
                proxy_headers=False, log_config=None, access_log=False, server_header=False,
                timeout_graceful_shutdown=3,
            ))
            try:
                # 独立监听复用 FastAPI 事件循环，主服务继续管理进程信号。
                listener.config.load()
                listener.lifespan = listener.config.lifespan_class(listener.config)
                await listener.startup(sockets=[sock])
            except OSError:
                sock.close()
                raise
            return port, listener
        raise ApiError(409, "mcpPortUnavailable", "首选端口及相邻端口不可用，原 MCP 地址仍可用时将继续使用")

    async def closeSessions(self) -> None:
        await asyncio.gather(*(item.terminate() for item in list(self.manager._server_instances.values())))

    async def close(self) -> None:
        self.port = None
        await self.closeSessions()
        if self.listener is not None:
            await self.listener.shutdown()
            self.listener = None

    async def handle(self, port: int, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["path"] != mcpPath or self.port != port:
            await JSONResponse({"message": "MCP 未开启或地址已变化"}, status_code=404)(scope, receive, send)
            return
        headers = Headers(scope=scope)
        authority = f"{self.config.apiHost}:{port}"
        try:
            ip = ip_address((scope.get("client") or ("", 0))[0])
            local = (getattr(ip, "ipv4_mapped", None) or ip).is_loopback
        except ValueError:
            local = False
        if (
            not local or headers.getlist("host") != [authority]
            or headers.getlist("origin") not in ([], [f"http://{authority}"])
            or any(name in headers for name in ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip"))
        ):
            await JSONResponse({"message": "只允许本机客户端访问 MCP"}, status_code=403)(scope, receive, send)
            return
        token = self.accessToken()
        authorization = headers.getlist("authorization")
        if token is None or len(authorization) != 1 or not compare_digest(
            authorization[0].encode("latin-1"), f"Bearer {token.get_secret_value()}".encode("ascii"),
        ):
            await JSONResponse({"message": "MCP 访问凭证无效"}, status_code=401,
                               headers={"WWW-Authenticate": 'Bearer realm="ToonFlow"'})(scope, receive, send)
            return
        await self.app(scope, receive, send)
