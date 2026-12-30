"""设置页面使用的数据库画布 MCP 管理接口。"""

from fastapi import APIRouter, Request, Response
from fastapi.responses import FileResponse

from lingmeng.config import projectRoot
from lingmeng.mcp.mcpRuntime import McpUpdate
from lingmeng.routes import success


router = APIRouter(prefix="/api/v2/mcp")
skillPath = projectRoot / "skills" / "databaseMcp.md"


@router.get("/status")
async def status(request: Request, response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    return success(request.app.state.mcp.status())


@router.put("/settings")
async def saveSettings(body: McpUpdate, request: Request) -> dict:
    return success(await request.app.state.mcp.update(body))


@router.post("/clientConfig")
async def clientConfig(request: Request, response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    return success(request.app.state.mcp.clientConfig())


@router.get("/skill")
def skill() -> FileResponse:
    return FileResponse(skillPath, media_type="text/markdown", filename="SKILL.md", headers={"Cache-Control": "no-store"})
