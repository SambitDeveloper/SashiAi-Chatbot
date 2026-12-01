"""The collection registry and the plan contract derived from it, plus the declarative files they are read from.

- resident_schema.yaml: collections, fields, relations and filter semantics (read by registry.py).
- intent_routes.yaml: the assistant's language configuration (routes, cue words, fast-path rules).

Every module that reads one of these files takes its path from here.
"""

from pathlib import Path

SCHEMA_DIR = Path(__file__).resolve().parent
RESIDENT_SCHEMA_FILE = SCHEMA_DIR / "resident_schema.yaml"
INTENT_ROUTES_FILE = SCHEMA_DIR / "intent_routes.yaml"
