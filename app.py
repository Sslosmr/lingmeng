"""FastAPI 的装配入口：管理资源生命周期，注册路由并统一错误响应。"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.engine import make_url
from starlette.exceptions import HTTPException

from apiErrors import ApiError
from canvas import CanvasService
from commandExecutor import CommandExecutor
from config import ApiConfig
from database import createDatabase, requireSchema
from localAccess import LocalAccess
from mcpCanvas import createCanvasMcp
from mcpRoutes import router as mcpRouter
from mcpRuntime import McpRuntime
from generation import GenerationService
from agentService import AgentService
from agentRoutes import router as agentRouter
from routes import router
from knowledge.service import KnowledgeService
from knowledge.embedding import EmbeddingService
from knowledge.indexing import KnowledgeIndexer
from knowledge.reranking import KnowledgeReranker
from knowledge.retrieval import KnowledgeRetrieval
from knowledge.routes import router as knowledgeRouter


def createApp(config: ApiConfig) -> FastAPI:
    mcpServer = createCanvasMcp(config, lambda: app.state.canvas, lambda: app.state.generation)
    mcpRuntime = McpRuntime(config, mcpServer)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Engine 管理连接池，供各请求复用；具体连接在每个业务事务内取得和释放。
        engine = createDatabase(config)
        embeddings = EmbeddingService(config)
        reranker = KnowledgeReranker(config)
        try:
            try:
                # 同步数据库操作交给线程执行，避免阻塞处理 HTTP 请求的事件循环。
                await asyncio.to_thread(requireSchema, engine)
            except SQLAlchemyError:
                raise RuntimeError(
                    "数据库连接或结构读取失败，请检查本机 PostgreSQL、配置与显式迁移结果"
                ) from None

            mediaDirectory = config.dataDirectory / "media"
            await asyncio.to_thread(mediaDirectory.mkdir, parents=True, exist_ok=True)
            app.state.database = engine
            app.state.config = config
            # 服务对象只持有可复用依赖，Connection 仍在每次调用中创建和关闭。
            commands = CommandExecutor(engine)
            app.state.commands = commands
            app.state.canvas = CanvasService(engine, commands)
            app.state.generation = GenerationService(engine, config, commands)
            knowledge = KnowledgeService(engine, commands, config.dataDirectory, embeddings)
            indexer = KnowledgeIndexer(knowledge)
            retrieval = KnowledgeRetrieval(knowledge, reranker)
            await asyncio.to_thread(indexer.recover)
            app.state.knowledge = knowledge
            app.state.knowledgeIndexer = indexer
            app.state.knowledgeRetrieval = retrieval
            checkpointUrl = make_url(config.databaseUrl.get_secret_value()).set(drivername="postgresql")
            async with AsyncPostgresSaver.from_conn_string(checkpointUrl.render_as_string(hide_password=False)) as checkpointer:
                await checkpointer.setup()
                agent = AgentService(engine, app.state.canvas, app.state.generation, config, checkpointer, retrieval)
                await asyncio.to_thread(agent.recoverInterruptedRuns)
                app.state.agent = agent
                try:
                    async with mcpServer.session_manager.run():
                        await mcpRuntime.start()
                        try:
                            yield
                        finally:
                            await mcpRuntime.close()
                finally:
                    try:
                        await agent.close()
                    finally:
                        await indexer.close()
        finally:
            await asyncio.to_thread(reranker.close)
            await asyncio.to_thread(embeddings.close)
            await asyncio.to_thread(engine.dispose)

    docsUrl = None
    openApiUrl = None
    if config.enableOpenApi:
        docsUrl = "/api/v2/docs"
        openApiUrl = "/api/v2/openapi.json"

    app = FastAPI(
        title="ToonFlow API",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=docsUrl,
        openapi_url=openApiUrl,
        redoc_url=None,
        swagger_ui_oauth2_redirect_url=None,
        redirect_slashes=False,
    )
    app.state.mcp = mcpRuntime
    app.add_middleware(LocalAccess, config=config, mcp=mcpRuntime)
    app.include_router(router)
    app.include_router(agentRouter)
    app.include_router(knowledgeRouter)
    app.include_router(mcpRouter)

    # @app.exception_handler 注册处理函数；业务代码抛出异常后，由框架调用它。
    @app.exception_handler(ApiError)
    async def apiError(request: Request, error: ApiError) -> JSONResponse:
        return JSONResponse(status_code=error.status, content=error.body)

    @app.get("/api/v2/health")
    def health() -> dict:
        return {
            "code": 200,
            "data": {"status": "alive", "service": "toonflowApi"},
            "message": "服务已启动",
        }

    @app.exception_handler(RequestValidationError)
    async def validationError(request: Request, error: RequestValidationError) -> JSONResponse:
        status = 422
        errorCode = "validationFailed"
        fields = []
        for item in error.errors():
            if item["type"] == "payloadTooLarge":
                status = 413
                errorCode = "payloadTooLarge"
            fields.append({
                "loc": item["loc"],
                "message": item["msg"],
                "type": item["type"],
            })

        return JSONResponse(
            status_code=status,
            content={
                "code": status,
                "data": {"errorCode": errorCode, "fields": fields},
                "message": "请求参数无效",
            },
        )

    @app.exception_handler(HTTPException)
    async def httpError(request: Request, error: HTTPException) -> JSONResponse:
        errorCode = "invalidRequest"
        message = "请求的资源或方法不可用"
        if error.status_code == 404:
            errorCode = "resourceNotFound"
        elif error.status_code == 413:
            errorCode = "payloadTooLarge"
            message = "上传请求超过该入口的大小限制"

        return JSONResponse(
            status_code=error.status_code,
            headers=error.headers,
            content={
                "code": error.status_code,
                "data": {"errorCode": errorCode},
                "message": message,
            },
        )

    @app.exception_handler(Exception)
    async def unexpectedError(request: Request, error: Exception) -> JSONResponse:
        # 只记录异常类型，避免 SQL 参数、连接字符串或凭据进入日志和响应。
        logging.getLogger("toonflowApi").error("请求处理失败（%s）", type(error).__name__)
        return JSONResponse(
            status_code=503,
            content={
                "code": 503,
                "data": {"errorCode": "temporarilyUnavailable"},
                "message": "服务暂时不可用",
            },
        )

    return app
