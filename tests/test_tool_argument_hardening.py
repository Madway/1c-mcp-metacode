from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from _dependency_stubs import ensure_config_stub, ensure_neo4j_stubs  # noqa: E402

ensure_config_stub(
    response_format="json",
    response_compact_refs=False,
    response_json_compact=True,
    enable_debug=False,
    query_default_limit=50,
    query_max_results=200,
    project_name="P",
    allowed_projects=["P"],
    vec_max_category_filters=5,
    object_summary_categories=["Документы"],
)
ensure_neo4j_stubs(loader=True)

from console import agent as console_agent  # noqa: E402
from mcpsrv import resolvers, typed_tools  # noqa: E402


class _FakeMcp:
    def __init__(self) -> None:
        self.fn = None

    def tool(self):
        def decorator(fn):
            self.fn = fn
            return fn

        return decorator


class OptionalReferenceNormalizationTests(unittest.TestCase):
    def test_normalizes_only_nullish_optional_reference_values(self) -> None:
        for value in (None, "", "  ", "null", " NULL ", "None", "undefined"):
            with self.subTest(value=value):
                self.assertIsNone(
                    resolvers.normalize_optional_reference(value, field_name="owner_ref")
                )

        self.assertEqual(
            resolvers.normalize_optional_reference(" Документы.ЗаказКлиента "),
            "Документы.ЗаказКлиента",
        )
        with self.assertRaisesRegex(ValueError, "must be a string or null"):
            resolvers.normalize_optional_reference(42, field_name="owner_ref")

    def test_resolve_config_treats_string_null_as_absent(self) -> None:
        loader = mock.Mock()

        self.assertIsNone(resolvers.resolve_config(loader, "null", "P"))

        loader.execute_query_readonly.assert_not_called()

    def test_resolve_config_keeps_explicit_missing_config_error(self) -> None:
        loader = mock.Mock()
        loader.execute_query_readonly.return_value = [{"name": "Base"}]

        with self.assertRaisesRegex(ValueError, "Config 'missing-config' not found"):
            resolvers.resolve_config(loader, "missing-config", "P")

    def test_ambiguous_object_still_requires_category_or_qualified_name(self) -> None:
        loader = mock.Mock()
        loader.execute_query_readonly.return_value = [
            {
                "category_name": "Документы",
                "name": "ЗаказКлиента",
                "qualified_name": "P/Base/Документы/ЗаказКлиента",
            },
            {
                "category_name": "ОбщиеКартинки",
                "name": "ЗаказКлиента",
                "qualified_name": "P/Base/ОбщиеКартинки/ЗаказКлиента",
            },
        ]

        with mock.patch.object(resolvers, "default_base_config", return_value="Base"):
            with self.assertRaises(ValueError) as raised:
                resolvers.resolve_object_ref(loader, "ЗаказКлиента", "P")

        message = str(raised.exception)
        self.assertIn("Ambiguous object name 'ЗаказКлиента'", message)
        self.assertIn("Документы.ЗаказКлиента", message)
        self.assertIn("ОбщиеКартинки.ЗаказКлиента", message)
        self.assertIn("P/Base/Документы/ЗаказКлиента", message)


class ToolArgumentHardeningTests(unittest.TestCase):
    def test_find_predefined_values_ignores_nullish_owner_but_keeps_literal_criterion(self) -> None:
        calls = []

        def run_query(_loader, cypher, params, _project):
            calls.append((cypher, dict(params)))
            return []

        with mock.patch.object(typed_tools, "_init_loader", return_value=object()), \
             mock.patch.object(typed_tools, "_resolve_project", return_value="P"), \
             mock.patch.object(typed_tools, "_run_query", side_effect=run_query), \
             mock.patch.object(typed_tools, "resolve_object_ref") as resolve_object:
            text = typed_tools.find_predefined_values(
                mode="name",
                criterion="null",
                criterion_match="exact",
                owner_object="null",
                limit=5,
                project_name="P",
            )

        self.assertEqual(json.loads(text)["page"]["returned"], 0)
        resolve_object.assert_not_called()
        actual_params = next(params for cypher, params in calls if "HAS_PREDEFINED" in cypher)
        self.assertEqual(actual_params["name"], "null")
        self.assertIsNone(actual_params["owner_qn"])

    def test_routine_id_lookup_never_resolves_owner(self) -> None:
        mcp = _FakeMcp()
        typed_tools._register_get_bsl_routine_body(mcp)
        queries = []

        def run_query(_loader, cypher, params, _project):
            queries.append((cypher, dict(params)))
            return []

        with mock.patch.object(typed_tools, "_init_loader", return_value=object()), \
             mock.patch.object(typed_tools, "_init_search_ready_loader") as search_loader, \
             mock.patch.object(typed_tools, "_resolve_project", return_value="P"), \
             mock.patch.object(typed_tools, "_lookup_config", return_value="Base"), \
             mock.patch.object(typed_tools, "normalize_qn_ref") as normalize_owner, \
             mock.patch.object(typed_tools, "_run_query", side_effect=run_query):
            text = mcp.fn(
                routine_ref="a" * 40,
                routine_ref_type="id",
                routine_owner_ref="null",
                project_name="P",
            )

        self.assertEqual(json.loads(text)["page"]["returned"], 0)
        search_loader.assert_not_called()
        normalize_owner.assert_not_called()
        self.assertEqual(queries[0][1]["routine_id"], "a" * 40)
        self.assertNotIn("owner_qn", queries[0][1])

    def test_routine_name_lookup_still_applies_real_owner(self) -> None:
        mcp = _FakeMcp()
        typed_tools._register_get_bsl_routine_body(mcp)
        queries = []

        def run_query(_loader, cypher, params, _project):
            queries.append((cypher, dict(params)))
            return []

        owner_qn = "P/Base/Документы/ЗаказКлиента"
        with mock.patch.object(typed_tools, "_init_loader", return_value=object()), \
             mock.patch.object(typed_tools, "_resolve_project", return_value="P"), \
             mock.patch.object(typed_tools, "_lookup_config", return_value="Base"), \
             mock.patch.object(typed_tools, "normalize_qn_ref", return_value=owner_qn) as normalize_owner, \
             mock.patch.object(typed_tools, "_run_query", side_effect=run_query):
            mcp.fn(
                routine_ref="ОбработкаПроведения",
                routine_ref_type="name",
                routine_owner_ref=" Документы.ЗаказКлиента ",
                project_name="P",
            )

        normalize_owner.assert_called_once_with(
            mock.ANY, "Документы.ЗаказКлиента", "P", "Base",
        )
        self.assertEqual(queries[0][1]["owner_qn"], owner_qn)
        self.assertIn("owner_qn:$owner_qn", queries[0][0])

    def test_find_form_links_ignores_other_mode_fields_and_nullish_routine_owner(self) -> None:
        mcp = _FakeMcp()
        typed_tools._register_find_form_links(mcp)
        calls = []

        def run_query(_loader, cypher, params, _project):
            calls.append((cypher, dict(params)))
            return []

        with mock.patch.object(typed_tools, "_init_search_ready_loader", return_value=object()), \
             mock.patch.object(typed_tools, "_resolve_project", return_value="P"), \
             mock.patch.object(typed_tools, "resolve_config", return_value="Base"), \
             mock.patch.object(typed_tools, "normalize_qn_ref") as normalize_owner, \
             mock.patch.object(typed_tools, "_run_query", side_effect=run_query):
            text = mcp.fn(
                mode="events_handled_by_routine",
                binding_target="null",
                target_type="attribute",
                binding_target_match="contains",
                routine_ref="СформироватьДокументыТранзит",
                routine_owner_ref="null",
                project_name="P",
            )

        self.assertEqual(json.loads(text)["page"]["returned"], 0)
        normalize_owner.assert_not_called()
        params = calls[0][1]
        self.assertEqual(params["routine_name"], "СформироватьДокументыТранзит")
        self.assertNotIn("owner_qn", params)
        self.assertNotIn("binding_target", params)

    def test_modules_of_owner_does_not_enable_search_for_irrelevant_routine_name(self) -> None:
        mcp = _FakeMcp()
        typed_tools._register_get_bsl_modules(mcp)

        with mock.patch.object(typed_tools, "_init_loader", return_value=object()) as plain_loader, \
             mock.patch.object(typed_tools, "_init_search_ready_loader") as search_loader, \
             mock.patch.object(typed_tools, "_resolve_project", return_value="P"), \
             mock.patch.object(typed_tools, "_lookup_config", return_value="Base"), \
             mock.patch.object(
                 typed_tools,
                 "normalize_qn_ref",
                 return_value="P/Base/Документы/ЗаказКлиента",
             ), \
             mock.patch.object(typed_tools, "_run_query", return_value=[]):
            text = mcp.fn(
                mode="modules_of_owner",
                owner_ref="Документы.ЗаказКлиента",
                routine_name="null",
                routine_name_match="contains",
                project_name="P",
            )

        self.assertEqual(json.loads(text)["modules"], [])
        plain_loader.assert_called_once_with()
        search_loader.assert_not_called()

    def test_object_summary_search_treats_string_null_config_as_absent(self) -> None:
        mcp = _FakeMcp()
        fake_loader = SimpleNamespace(driver=object())

        with mock.patch(
            "graphdb.object_summary_search_service.search_objects_by_summary",
            return_value=[],
        ) as search:
            typed_tools._register_find_objects_by_summary(mcp)
            with mock.patch.object(typed_tools, "_init_loader", return_value=fake_loader), \
                 mock.patch.object(typed_tools, "_resolve_project", return_value="P"):
                text = asyncio.run(mcp.fn(
                    query="отгрузка заказа клиента",
                    config="null",
                    include_summary="brief",
                    project_name="P",
                ))

        self.assertEqual(json.loads(text)["count"], 0)
        self.assertIsNone(search.call_args.kwargs["config_name"])


class ConsoleAgentInstructionTests(unittest.TestCase):
    def test_instructions_define_nullable_mode_and_ambiguity_contract(self) -> None:
        instructions = console_agent._build_instructions()

        self.assertIn("настоящий JSON null", instructions)
        self.assertIn("никогда не строки 'null', 'None' или 'undefined'", instructions)
        self.assertIn("параметров, относящихся к выбранному mode", instructions)
        self.assertIn("после ошибки 'Ambiguous object name'", instructions)
        self.assertIn("полным qualified_name", instructions)
        self.assertIn("уточнить категорию вместо выбора первого результата", instructions)


if __name__ == "__main__":
    unittest.main()
