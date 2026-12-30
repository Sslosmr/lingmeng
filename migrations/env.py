from alembic import context

from lingmeng.config import readConfig
from lingmeng.database import createDatabase


config = readConfig()
if context.is_offline_mode():
    context.configure(url=config.databaseUrl.get_secret_value(), literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = createDatabase(config)
    try:
        with engine.connect() as connection:
            context.configure(connection=connection)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()
