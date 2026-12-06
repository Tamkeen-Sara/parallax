"""Alembic environment of the store. ``Store`` passes an open connection and its site id in
``config.attributes``; there is no ini file and no autogeneration."""

from alembic import context

connection = context.config.attributes["connection"]
context.configure(connection=connection, target_metadata=None, transaction_per_migration=False)
with context.begin_transaction():
    context.run_migrations()
