"""Schema migrations of the shared store, run with Alembic.

``Store`` upgrades its database to the newest revision every time it opens one, so nobody runs a
migration by hand; ``parallax db current`` and ``parallax db upgrade`` show and apply them
explicitly. A database made before migrations existed is recognised by its tables and stamped
with the revision it matches before the upgrade. Revisions are frozen: they never import table
definitions from ``store.py``, because those describe only the newest schema.
"""

HEAD = "0004"
