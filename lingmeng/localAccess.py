"""位于路由之前的 ASGI 中间件：校验本机来源并限制请求体大小。

scope 是连接/请求信息；receive 读取客户端消息；send 向客户端发送消息。
通过校验后调用 self.app，将请求继续交给 FastAPI。
"""

import re
from ipaddress import ip_address
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from lingmeng.config import ApiConfig
from lingmeng.knowledge.parsing import documentFileLimit
from lingmeng.mcp.mcpCanvas import mcpPath
from lingmeng.mcp.mcpRuntime import McpRuntime


class LocalAccess:
    def __init__(self, app: ASGIApp, config: ApiConfig, mcp: McpRuntime) -> None:
        self.app = app
        self.config = config
        self.mcp = mcp
        self.apiAuthority = f"{config.apiHost}:{config.apiPort}"
        self.allowedHosts = {
            self.apiAuthority,
            urlsplit(config.frontendOrigin).netloc,
        }

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if scope["path"] == mcpPath:
            await self.mcp.handle(self.config.apiPort, scope, receive, send)
            return
        headers = Headers(scope=scope)
        try:
            client = scope.get("client")
            if not client:
                client = ("", 0)
            clientAddress = ip_address(client[0])
            mappedAddress = getattr(clientAddress, "ipv4_mapped", None)
            localClient = clientAddress.is_loopback or bool(mappedAddress and mappedAddress.is_loopback)
        except ValueError:
            localClient = False
        duplicateHeader = False
        for name in ("host", "origin", "referer", "x-toonflow-workspace"):
            if len(headers.getlist(name)) > 1:
                duplicateHeader = True
                break

        forwardedHeader = False
        for name in ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip"):
            if name in headers:
                forwardedHeader = True
                break
        allowed = (
            localClient
            and headers.get("host", "").lower() in self.allowedHosts
            and not duplicateHeader
            and not forwardedHeader
        )
        publicPaths = {"/api/v2/health"}
        if self.config.enableOpenApi:
            publicPaths.update({"/api/v2/docs", "/api/v2/openapi.json"})
        if scope["path"] not in publicPaths or scope["method"] != "GET":
            origin = headers.get("origin")
            if origin is None:
                try:
                    referer = urlsplit(headers.get("referer", ""))
                    origin = f"{referer.scheme}://{referer.netloc}"
                except ValueError:
                    origin = ""
            allowed = (
                allowed
                and origin == self.config.frontendOrigin
                and headers.get("x-toonflow-workspace") == "1"
            )
        if not allowed:
            response = JSONResponse(
                status_code=403,
                content={"code": 403, "data": {"errorCode": "accessDenied"}, "message": "请求不符合本机访问约定"},
            )
            await response(scope, receive, send)
            return
        # 只有这个精确路由采用流式接收，其他写请求仍受原来的 2 MiB 限制。
        uploadRoute = re.fullmatch(
            r"/api/v2/projects/[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}/assets",
            scope["path"],
        )
        knowledgeUpload = re.fullmatch(
            r"/api/v2/projects/[0-9a-fA-F-]{36}/knowledge/documents(?:/[0-9a-fA-F-]{36}/versions)?",
            scope["path"],
        )
        if scope["method"] == "POST" and (uploadRoute or knowledgeUpload):
            receivedBytes = 0
            uploadLimit = documentFileLimit if knowledgeUpload else 104857600

            async def receiveUpload() -> Message:
                nonlocal receivedBytes
                message = await receive()
                receivedBytes += len(message.get("body", b""))
                # multipart 预留 64 KiB；图片自身仍限制 50 MiB，音视频限制 100 MiB。
                if receivedBytes > uploadLimit + 65536:
                    # 当前锁定的 Starlette 会在解析失败时关闭已创建的上传暂存文件。
                    raise HTTPException(status_code=413)
                return message

            await self.app(scope, receiveUpload, send)
            return
        if scope["method"] in {"POST", "PUT", "PATCH"}:
            # 在业务解析 JSON 之前按实际收到的字节计数，不信任 Content-Length。
            body = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                body.extend(message.get("body", b""))
                if len(body) > 2097152:
                    response = JSONResponse(status_code=413, content={
                        "code": 413, "data": {"errorCode": "payloadTooLarge"}, "message": "请求不能超过 2 MiB",
                    })
                    await response(scope, receive, send)
                    return
                if not message.get("more_body", False):
                    break
            consumed = False

            async def receiveBody():
                # 中间件已经读过请求体，需向下游重放一次。
                # nonlocal 表示修改外层 consumed，而不是创建同名局部变量。
                nonlocal consumed
                if not consumed:
                    consumed = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            await self.app(scope, receiveBody, send)
            return
        await self.app(scope, receive, send)
