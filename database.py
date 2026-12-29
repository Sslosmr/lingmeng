"""数据库连接池与结构版本检查；此处不会自动创建或迁移业务表。"""

from pathlib import Path

from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from config import ApiConfig


def createDatabase(config: ApiConfig) -> Engine:
    # Engine 可在进程内共用，Connection 只在取得它的线程和 with 作用域内使用。
    # pool_pre_ping 在借出连接时检查连接是否存活，hide_parameters 防止记录敏感参数。
    return create_engine(
        config.databaseUrl.get_secret_value(),
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=0,
        pool_timeout=5,
        hide_parameters=True,
        connect_args={
            "connect_timeout": 5,
            "options": "-c statement_timeout=5000 -c lock_timeout=5000 -c timezone=UTC",
        },
    )


def requireSchema(engine: Engine) -> None:
    # 比较迁移文件的目标版本与数据库已安装版本；不匹配时由操作者显式迁移。
    configPath = Path(__file__).resolve().parent / "pyproject.toml"
    migrationConfig = Config(toml_file=str(configPath))
    migrationScripts = ScriptDirectory.from_config(migrationConfig)
    expectedHeads = set(migrationScripts.get_heads())

    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
        migrationContext = MigrationContext.configure(connection)
        installedHeads = set(migrationContext.get_current_heads())

    if installedHeads != expectedHeads:
        raise RuntimeError("数据库结构版本不匹配，请显式执行 Alembic upgrade head 后重启")
