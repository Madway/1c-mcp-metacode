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
    fake_config.settings = SimpleNamespace(query_default_limit=50, query_max_results=200)
    sys.modules["config"] = fake_config

from mcpsrv.queries import apply_match, apply_match_norm  # noqa: E402


class ApplyMatchTests(unittest.TestCase):
    def test_exact_is_bare_equality(self) -> None:
        pred = apply_match("m.name", "name", "exact")
        self.assertEqual(pred, "m.name = $name")
        self.assertNotIn("toLower(", pred)

    def test_contains_and_starts_with_keep_ci(self) -> None:
        self.assertEqual(
            apply_match("m.name", "name", "contains"),
            "toLower(m.name) CONTAINS toLower($name)",
        )
        self.assertEqual(
            apply_match("m.name", "name", "starts_with"),
            "toLower(m.name) STARTS WITH toLower($name)",
        )

    def test_norm_exact_lowers_only_param(self) -> None:
        pred = apply_match_norm("r.name_norm", "text", "exact")
        self.assertEqual(pred, "r.name_norm = toLower($text)")
        self.assertNotIn("toLower(r.name_norm)", pred)


if __name__ == "__main__":
    unittest.main()
