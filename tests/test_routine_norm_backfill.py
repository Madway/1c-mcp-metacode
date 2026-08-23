from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

try:
    __import__("config")
except ModuleNotFoundError as exc:
    if exc.name not in {"pydantic", "pydantic_settings", "dotenv"}:
        raise
    fake_config = types.ModuleType("config")
    fake_config.settings = SimpleNamespace()
    sys.modules["config"] = fake_config

if "neo4j" not in sys.modules:
    fake_neo4j = types.ModuleType("neo4j")
    fake_exc = types.ModuleType("neo4j.exceptions")

    class Neo4jError(Exception):
        pass

    fake_exc.Neo4jError = Neo4jError
    fake_neo4j.exceptions = fake_exc
    sys.modules["neo4j"] = fake_neo4j
    sys.modules["neo4j.exceptions"] = fake_exc

from graphdb.indexes import (  # noqa: E402
    _ROUTINE_NORM_BACKFILL_BATCH,
    backfill_routine_norm_fields,
)


class _FakeResult:
    def __init__(self, updated: int) -> None:
        self._updated = updated

    def single(self):
        return {"updated": self._updated}


class _FakeSession:
    def __init__(self, updates) -> None:
        self.updates = list(updates)
        self.limits = []

    def run(self, query, **params):
        self.limits.append(params["limit"])
        if "name_norm IS NULL" not in query:
            raise AssertionError(query)
        return _FakeResult(self.updates.pop(0))


class BackfillRoutineNormTests(unittest.TestCase):
    def test_batch_query_limits_and_filters_null(self) -> None:
        self.assertIn("LIMIT $limit", _ROUTINE_NORM_BACKFILL_BATCH)
        self.assertIn("r.name_norm IS NULL", _ROUTINE_NORM_BACKFILL_BATCH)
        self.assertNotIn("IN TRANSACTIONS", _ROUTINE_NORM_BACKFILL_BATCH)

    def test_loops_until_short_batch(self) -> None:
        session = _FakeSession([2000, 2000, 17])
        self.assertEqual(backfill_routine_norm_fields(session, batch_size=2000), 4017)
        self.assertEqual(session.limits, [2000, 2000, 2000])

    def test_empty_graph(self) -> None:
        session = _FakeSession([0])
        self.assertEqual(backfill_routine_norm_fields(session, batch_size=2000), 0)


if __name__ == "__main__":
    unittest.main()
