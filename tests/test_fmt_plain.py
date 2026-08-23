from __future__ import annotations

import json
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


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
    fake_config.settings = SimpleNamespace(
        response_format="json",
        response_compact_refs=True,
        response_json_compact=True,
        enable_debug=False,
        query_default_limit=50,
        query_max_results=200,
        project_name="БУХ_ПРОД",
    )
    sys.modules["config"] = fake_config

# typed_tools pulls Neo4j + loader on import; stub them for unit tests.
if "neo4j_loader" not in sys.modules:
    fake_loader = types.ModuleType("neo4j_loader")

    class _Dummy:  # noqa: D401
        pass

    fake_loader.Neo4jLoader = _Dummy
    sys.modules["neo4j_loader"] = fake_loader

if "neo4j" not in sys.modules:
    fake_neo4j = types.ModuleType("neo4j")
    fake_graph = types.ModuleType("neo4j.graph")
    fake_graph.Node = type("Node", (), {})
    fake_graph.Relationship = type("Relationship", (), {})
    fake_neo4j.graph = fake_graph
    sys.modules["neo4j"] = fake_neo4j
    sys.modules["neo4j.graph"] = fake_graph

from mcpsrv.typed_tools import (  # noqa: E402
    _fmt_dict,
    _inject_plain_refs,
    _plain_ref_from_qn,
)


class FmtPlainTests(unittest.TestCase):
    def test_plain_ref_from_qn(self) -> None:
        self.assertEqual(
            _plain_ref_from_qn("БУХ_ПРОД/БУХ_ПРОД/Документы/СчетФактураВыданный"),
            "Документы.СчетФактураВыданный",
        )
        self.assertEqual(
            _plain_ref_from_qn(
                "БУХ_ПРОД/БУХ_ПРОД/Документы/СчетФактураВыданный/Attribute/Контрагент"
            ),
            "Документы.СчетФактураВыданный.Контрагент",
        )

    def test_inject_ref_from_category_and_name(self) -> None:
        out = _inject_plain_refs({
            "category": "Документы",
            "name": "СчетФактураВыданный",
            "qualified_name": "БУХ_ПРОД/БУХ_ПРОД/Документы/СчетФактураВыданный",
        })
        self.assertEqual(out["ref"], "Документы.СчетФактураВыданный")

    def test_plain_skips_compact_refs(self) -> None:
        data = {
            "category": "Документы",
            "name": "СчетФактураВыданный",
            "qualified_name": "БУХ_ПРОД/БУХ_ПРОД/Документы/СчетФактураВыданный",
        }
        with mock.patch("mcpsrv.typed_tools.compact_refs_dict") as compact:
            text = _fmt_dict(data, apply_compact_refs=True, format="plain")
        compact.assert_not_called()
        parsed = json.loads(text)
        self.assertEqual(parsed["ref"], "Документы.СчетФактураВыданный")
        self.assertEqual(parsed["qualified_name"], data["qualified_name"])

    def test_compact_calls_compact_refs(self) -> None:
        data = {
            "category": "Документы",
            "name": "СчетФактураВыданный",
            "qualified_name": "БУХ_ПРОД/БУХ_ПРОД/Документы/СчетФактураВыданный",
        }
        with mock.patch("mcpsrv.typed_tools.compact_refs_dict", side_effect=lambda d, **_: d) as compact:
            _fmt_dict(data, apply_compact_refs=True, format="compact")
        compact.assert_called_once()


if __name__ == "__main__":
    unittest.main()
