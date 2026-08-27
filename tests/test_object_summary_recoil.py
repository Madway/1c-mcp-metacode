from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))


from graphdb.object_summary_pipeline import (  # noqa: E402
    BuildAttemptResult,
    ObjectSummaryEmbeddingResult,
    ObjectSummaryIndexer,
    SingleObjectJobResult,
    _build_meta_dict,
    _filter_startup_candidates_by_retry,
    _run_single_object_summary_job_owned,
)
from graphdb import object_summary_queries  # noqa: E402
from graphdb.embedding_service import EmbeddingAvailability  # noqa: E402
from config import settings  # noqa: E402
from incremental.state import IncrementalLoadingState  # noqa: E402
from mcpsrv import index_status, runtime_state  # noqa: E402
from object_summary import coordinator  # noqa: E402
from object_summary.llm import classify_llm_exception  # noqa: E402
from object_summary.recoil import (  # noqa: E402
    SummaryCandidate,
    SummaryPassStats,
    _collect_create_candidates,
    _collect_due_retries,
    _fair_candidate_order,
    _process_candidates,
    _read_profile_size_policy,
    _run_bounded_s2_catchup,
    run_hash_baseline,
    run_scheduled_object_summary_pass,
)


class FakeHttpError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class ObjectSummaryStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.state = IncrementalLoadingState(
            Path(self.tmp.name) / "incremental.sqlite", "TEST",
        )

    def tearDown(self) -> None:
        runtime_state.clear_degraded_reason("embedding:object_summary")
        self.state.close()
        self.tmp.cleanup()

    def test_hash_lookup_prefers_scope_and_rejects_ambiguity(self) -> None:
        qn = "TEST/Config/Документы/Заказ"
        self.state.upsert_object_state("xml", qn, "base-hash", set())
        self.assertEqual(("xml", "base-hash"), self.state.get_object_hash_by_qn(qn))

        self.state.upsert_object_state("xml_ext:Ext", qn, "ext-hash", set())
        self.assertIsNone(self.state.get_object_hash_by_qn(qn))
        self.assertEqual(
            ("xml_ext:Ext", "ext-hash"),
            self.state.get_object_hash_by_qn(qn, "xml_ext:Ext"),
        )

    def test_retry_persists_backoff_blocks_and_resets_on_new_hash(self) -> None:
        kwargs = {
            "source_type": "xml",
            "object_qn": "TEST/Config/Документы/Заказ",
            "target_hash": "h1",
            "action": "refresh",
            "error_class": "object",
            "error": "invalid response",
            "max_failures": 3,
            "base_delay_seconds": 10,
            "max_delay_seconds": 100,
        }
        first = self.state.record_object_summary_failure(**kwargs, now=100)
        self.assertEqual(1, first["failure_count"])
        self.assertEqual(110, first["next_retry_at"])
        self.assertEqual([], self.state.list_due_object_summary_retries(now=109))
        self.assertEqual(1, len(self.state.list_due_object_summary_retries(now=110)))

        second = self.state.record_object_summary_failure(**kwargs, now=110)
        self.assertEqual(2, second["failure_count"])
        self.assertEqual(130, second["next_retry_at"])

        third = self.state.record_object_summary_failure(**kwargs, now=130)
        self.assertEqual("blocked", third["status"])
        self.assertIsNone(third["next_retry_at"])

        new_target = dict(kwargs)
        new_target["target_hash"] = "h2"
        reset = self.state.record_object_summary_failure(**new_target, now=200)
        self.assertEqual(1, reset["failure_count"])
        self.assertIsNone(
            self.state.get_object_summary_retry(
                source_type="xml",
                object_qn=kwargs["object_qn"],
                target_hash="h1",
            )
        )

    def test_control_state_roundtrip(self) -> None:
        self.assertFalse(self.state.is_object_summary_hash_baseline_complete())
        self.state.mark_object_summary_hash_baseline_complete(
            version=1, stats={"backfilled": 2}, now=10,
        )
        self.assertTrue(self.state.is_object_summary_hash_baseline_complete())

        self.state.set_object_summary_channel_pause(
            reason="billing", next_probe_at=500, error="insufficient credits", now=20,
        )
        pause = self.state.get_object_summary_channel_pause()
        self.assertEqual("billing", pause["reason"])
        self.assertEqual(500, pause["next_probe_at"])
        self.state.clear_object_summary_channel_pause()
        self.assertIsNone(self.state.get_object_summary_channel_pause())

        self.assertEqual("", self.state.get_object_summary_s1_cursor("base_create"))
        self.state.set_object_summary_s1_cursor("base_create", "Q-10", now=30)
        self.assertEqual(
            "Q-10", self.state.get_object_summary_s1_cursor("base_create"),
        )
        self.assertEqual(0, self.state.get_object_summary_s1_queue_cursor())
        self.state.set_object_summary_s1_queue_cursor(2, now=40)
        self.assertEqual(2, self.state.get_object_summary_s1_queue_cursor())


class ObjectSummaryPolicyTests(unittest.TestCase):
    def tearDown(self) -> None:
        owner = coordinator.current_owner()
        if owner:
            coordinator.release(owner)

    def test_llm_error_classification(self) -> None:
        self.assertEqual(
            "billing",
            classify_llm_exception(FakeHttpError(402, "Insufficient credits"))[0],
        )
        self.assertEqual(
            "auth",
            classify_llm_exception(FakeHttpError(401, "Unauthorized"))[0],
        )
        self.assertEqual(
            "provider",
            classify_llm_exception(FakeHttpError(429, "Rate limit"))[0],
        )
        self.assertEqual(
            "object",
            classify_llm_exception(FakeHttpError(400, "Context too long"))[0],
        )

    def test_process_coordinator_serializes_writers(self) -> None:
        self.assertTrue(coordinator.try_acquire("startup"))
        self.assertFalse(coordinator.try_acquire("manual"))
        self.assertEqual("startup", coordinator.current_owner())
        coordinator.release("startup")
        self.assertTrue(coordinator.try_acquire("manual"))

    def test_build_meta_writes_hash_only_when_supplied(self) -> None:
        common = {
            "qualified_name": "TEST/C/Документы/Заказ",
            "category": "Документы",
            "name": "Заказ",
            "config_name": "C",
            "llm_model": "model",
            "llm_elapsed_seconds": 1.0,
            "llm_usage_block": {},
            "validation_warnings": [],
            "publish_id": "p",
        }
        base_meta = _build_meta_dict(**common)
        self.assertNotIn("object_hash", base_meta)
        self.assertEqual("medium", base_meta["profile_size_policy"])
        self.assertEqual(
            "hash",
            _build_meta_dict(
                **common, object_hash="hash", profile_size_policy="large",
            )["object_hash"],
        )
        self.assertEqual(
            "large",
            _build_meta_dict(
                **common, object_hash="hash", profile_size_policy="large",
            )["profile_size_policy"],
        )

    def test_startup_create_respects_persistent_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "incremental.sqlite"
            state = IncrementalLoadingState(state_path, "TEST")
            qn = "TEST/Config/Документы/Заказ"
            state.record_object_summary_failure(
                source_type="xml",
                object_qn=qn,
                target_hash="h1",
                action="create",
                error_class="object",
                error="invalid",
                max_failures=1,
                now=1,
            )
            state.close()
            objects = [{
                "qualified_name": qn,
                "object_hash_source_type": "xml",
                "object_hash": "h1",
            }]
            with mock.patch.object(
                settings, "incremental_loading_state_path", str(state_path),
            ):
                eligible, skipped = _filter_startup_candidates_by_retry(
                    objects, "TEST",
                )
            self.assertEqual([], eligible)
            self.assertEqual([qn], skipped)


class ObjectSummaryRecoilTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.state = IncrementalLoadingState(
            Path(self.tmp.name) / "incremental.sqlite", "TEST",
        )

    def tearDown(self) -> None:
        runtime_state.clear_degraded_reason("embedding:object_summary")
        self.state.close()
        self.tmp.cleanup()

    def test_baseline_backfills_without_llm(self) -> None:
        qn = "TEST/Config/Документы/Заказ"
        self.state.upsert_object_state("xml", qn, "hash-1", set())
        object_dir = Path(self.tmp.name) / "summary"
        object_dir.mkdir()
        summary_path = object_dir / "summary.json"
        summary_path.write_text("{}", encoding="utf-8")
        meta_path = object_dir / "meta.json"
        meta_path.write_text(json.dumps({"object_qualified_name": qn}), encoding="utf-8")
        (object_dir / "profile.toon").write_text(
            "profile_schema_version: 2\nsize_policy: large\n",
            encoding="utf-8",
        )
        rows = [{
            "qualified_name": qn,
            "path": str(summary_path),
            "category": "Документы",
            "name": "Заказ",
            "config_name": "Config",
        }]

        with mock.patch(
            "object_summary.recoil.q.list_objects_with_summary_path",
            return_value=rows,
        ):
            stats = run_hash_baseline(None, self.state)

        self.assertEqual(1, stats.hash_backfilled)
        updated_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual("hash-1", updated_meta["object_hash"])
        self.assertEqual("large", updated_meta["profile_size_policy"])
        self.assertEqual(1, stats.profile_policy_backfilled)
        self.assertTrue(self.state.is_object_summary_hash_baseline_complete())

    def test_profile_policy_reader_supports_json_fallback(self) -> None:
        profile_path = Path(self.tmp.name) / "profile.toon"
        profile_path.write_text(
            json.dumps({"profile_schema_version": 2, "size_policy": "small"}),
            encoding="utf-8",
        )
        self.assertEqual("small", _read_profile_size_policy(profile_path))

    def test_billing_error_pauses_channel_without_blocking_object(self) -> None:
        candidate = SummaryCandidate(
            qualified_name="TEST/Config/Документы/Заказ",
            action="create",
            source_type="xml",
            target_hash="hash-1",
        )
        result = SingleObjectJobResult(
            ok=False,
            qualified_name=candidate.qualified_name,
            action="create",
            archive_dir=None,
            published=False,
            embedding_ok=False,
            error="insufficient credits",
            error_class="billing",
        )
        stats = SummaryPassStats()
        with mock.patch(
            "graphdb.object_summary_pipeline.run_single_object_summary_job",
            return_value=result,
        ):
            _process_candidates(
                None, self.state, [candidate], stats=stats, max_objects=1,
            )

        self.assertTrue(stats.channel_paused)
        self.assertEqual(
            "billing", self.state.get_object_summary_channel_pause()["reason"],
        )
        retry = self.state.get_object_summary_retry(
            source_type="xml",
            object_qn=candidate.qualified_name,
            target_hash=candidate.target_hash,
        )
        self.assertEqual(0, retry["failure_count"])
        self.assertEqual("pending", retry["status"])

    def test_scheduled_create_without_hash_is_eligible(self) -> None:
        rows = [{
            "qualified_name": "TEST/Config/Документы/БезХеша",
            "category": "Документы",
            "name": "БезХеша",
            "config_name": "Config",
        }]
        stats = SummaryPassStats()
        with mock.patch(
            "object_summary.recoil.q.list_generation_candidates_rotating",
            return_value=rows,
        ):
            candidates = _collect_create_candidates(
                None, self.state, limit=10, stats=stats,
            )
        self.assertEqual(1, len(candidates))
        self.assertEqual("create", candidates[0].action)
        self.assertEqual("", candidates[0].source_type)
        self.assertEqual("", candidates[0].target_hash)
        self.assertEqual(1, stats.create_queued)
        self.assertEqual(0, stats.hash_missing_skipped)

    def test_hashless_create_failure_uses_persistent_backoff(self) -> None:
        candidate = SummaryCandidate(
            qualified_name="TEST/Config/Документы/БезХеша",
            action="create",
            source_type="",
            target_hash="",
        )
        failed = SingleObjectJobResult(
            ok=False,
            qualified_name=candidate.qualified_name,
            action="create",
            archive_dir=None,
            published=False,
            embedding_ok=False,
            error="invalid summary",
            error_class="object",
        )
        with mock.patch(
            "graphdb.object_summary_pipeline.run_single_object_summary_job",
            return_value=failed,
        ):
            _process_candidates(
                None, self.state, [candidate],
                stats=SummaryPassStats(), max_objects=1,
            )

        retry = self.state.get_object_summary_retry(
            source_type="",
            object_qn=candidate.qualified_name,
            target_hash="",
        )
        self.assertIsNotNone(retry)
        self.assertEqual(1, retry["failure_count"])
        self.assertEqual("pending", retry["status"])

    def test_create_cursor_advances_past_blocked_head(self) -> None:
        blocked_qn = "TEST/Config/Документы/А"
        eligible_qn = "TEST/Config/Документы/Б"
        self.state.record_object_summary_failure(
            source_type="",
            object_qn=blocked_qn,
            target_hash="",
            action="create",
            error_class="object",
            error="invalid",
            max_failures=1,
            now=1,
        )
        windows = [
            [{
                "qualified_name": blocked_qn,
                "category": "Документы",
                "name": "А",
                "config_name": "Config",
            }],
            [{
                "qualified_name": eligible_qn,
                "category": "Документы",
                "name": "Б",
                "config_name": "Config",
            }],
        ]
        success = SingleObjectJobResult(
            ok=True,
            qualified_name=eligible_qn,
            action="create",
            archive_dir=None,
            published=True,
            embedding_ok=True,
        )
        with (
            mock.patch(
                "object_summary.recoil.q.list_generation_candidates_rotating",
                side_effect=windows,
            ) as query,
            mock.patch(
                "graphdb.object_summary_pipeline.run_single_object_summary_job",
                return_value=success,
            ) as job,
            mock.patch(
                "graphdb.object_summary_pipeline.ObjectSummaryIndexer."
                "_phase_s2_embed_for_qns",
                new=mock.AsyncMock(return_value=None),
            ),
        ):
            candidates = _collect_create_candidates(
                None, self.state, limit=1, stats=SummaryPassStats(),
            )
            _process_candidates(
                None, self.state, candidates,
                stats=SummaryPassStats(), max_objects=1,
            )

        self.assertEqual(2, query.call_count)
        self.assertEqual(blocked_qn, query.call_args_list[1].kwargs["after_qn"])
        job.assert_called_once()
        self.assertEqual(
            eligible_qn, job.call_args.kwargs["qualified_name"],
        )

    def test_create_scan_advances_past_backoff_head(self) -> None:
        backoff_qn = "TEST/Config/Документы/А"
        eligible_qn = "TEST/Config/Документы/Б"
        self.state.record_object_summary_failure(
            source_type="",
            object_qn=backoff_qn,
            target_hash="",
            action="create",
            error_class="object",
            error="invalid",
            max_failures=3,
            base_delay_seconds=100,
            now=100,
        )
        windows = [
            [{
                "qualified_name": backoff_qn,
                "category": "Документы",
                "name": "А",
                "config_name": "Config",
            }],
            [{
                "qualified_name": eligible_qn,
                "category": "Документы",
                "name": "Б",
                "config_name": "Config",
            }],
        ]
        stats = SummaryPassStats()
        with (
            mock.patch(
                "object_summary.recoil.q.list_generation_candidates_rotating",
                side_effect=windows,
            ),
            mock.patch("object_summary.recoil.time.time", return_value=101),
        ):
            candidates = _collect_create_candidates(
                None, self.state, limit=1, stats=stats,
            )

        self.assertEqual([eligible_qn], [item.qualified_name for item in candidates])
        self.assertEqual(2, stats.create_scanned)
        self.assertEqual(1, stats.create_backoff)
        self.assertEqual(1, stats.create_queued)

    def test_queue_class_start_rotates_when_budget_is_one(self) -> None:
        due = [SummaryCandidate("D", "create", "xml", "d")]
        refresh = [SummaryCandidate("R", "refresh", "xml", "r")]
        create = [SummaryCandidate("C", "create", "xml", "c")]

        first = _fair_candidate_order(
            self.state, due=due, refresh=refresh, create=create,
        )
        second = _fair_candidate_order(
            self.state, due=due, refresh=refresh, create=create,
        )
        third = _fair_candidate_order(
            self.state, due=due, refresh=refresh, create=create,
        )

        self.assertEqual(
            ["D", "R", "C"],
            [
                first[0].qualified_name,
                second[0].qualified_name,
                third[0].qualified_name,
            ],
        )

    def test_fair_order_deduplicates_by_obligation(self) -> None:
        due = [SummaryCandidate("Q", "refresh", "xml", "due")]
        refresh = [SummaryCandidate("Q", "refresh", "xml", "refresh")]
        create = [SummaryCandidate("Q", "create", "xml", "create")]
        self.state.set_object_summary_s1_queue_cursor(2)

        ordered = _fair_candidate_order(
            self.state, due=due, refresh=refresh, create=create,
        )

        self.assertEqual(1, len(ordered))
        self.assertEqual("due", ordered[0].target_hash)

    def test_base_rotating_query_wraps_after_tail(self) -> None:
        session = mock.MagicMock()
        session.run.side_effect = [
            [{"qualified_name": "Q3"}],
            [{"qualified_name": "Q1"}],
        ]
        driver = mock.MagicMock()
        driver.session.return_value.__enter__.return_value = session

        rows = object_summary_queries.list_generation_candidates_rotating(
            driver,
            project_name="TEST",
            categories=["Документы"],
            after_qn="Q2",
            limit=2,
        )

        self.assertEqual(["Q3", "Q1"], [row["qualified_name"] for row in rows])
        self.assertIn("> $cursor", session.run.call_args_list[0].args[0])
        self.assertIn("<= $cursor", session.run.call_args_list[1].args[0])

    def test_extension_rotating_query_wraps_after_tail(self) -> None:
        session = mock.MagicMock()
        session.run.side_effect = [
            [{"qualified_name": "E3"}],
            [{"qualified_name": "E1"}],
        ]
        driver = mock.MagicMock()
        driver.session.return_value.__enter__.return_value = session

        rows = object_summary_queries.list_extension_objects_rotating(
            driver,
            project_name="TEST",
            extension_names=["Ext"],
            only_own=True,
            categories=["Документы"],
            after_qn="E2",
            limit=2,
        )

        self.assertEqual(["E3", "E1"], [row["qualified_name"] for row in rows])
        self.assertIn("> $cursor", session.run.call_args_list[0].args[0])
        self.assertIn("<= $cursor", session.run.call_args_list[1].args[0])

    def test_storage_failure_retries_object_without_global_pause(self) -> None:
        candidate = SummaryCandidate(
            qualified_name="TEST/Config/Документы/Заказ",
            action="refresh",
            source_type="xml",
            target_hash="hash-1",
        )
        result = SingleObjectJobResult(
            ok=False,
            qualified_name=candidate.qualified_name,
            action="refresh",
            archive_dir=None,
            published=False,
            embedding_ok=False,
            error="archive_incomplete",
            error_class="storage",
        )
        with mock.patch(
            "graphdb.object_summary_pipeline.run_single_object_summary_job",
            return_value=result,
        ):
            _process_candidates(
                None, self.state, [candidate],
                stats=SummaryPassStats(), max_objects=1,
            )
        self.assertIsNone(self.state.get_object_summary_channel_pause())
        retry = self.state.get_object_summary_retry(
            source_type="xml",
            object_qn=candidate.qualified_name,
            target_hash=candidate.target_hash,
        )
        self.assertEqual(1, retry["failure_count"])

    def test_expired_channel_pause_allows_only_one_probe(self) -> None:
        self.state.set_object_summary_channel_pause(
            reason="billing", next_probe_at=0, error="insufficient credits", now=0,
        )
        candidates = [
            SummaryCandidate(
                qualified_name=f"TEST/Config/Документы/Заказ{i}",
                action="create",
                source_type="xml",
                target_hash=f"h{i}",
            )
            for i in range(2)
        ]
        result = SingleObjectJobResult(
            ok=True,
            qualified_name=candidates[0].qualified_name,
            action="create",
            archive_dir=None,
            published=True,
            embedding_ok=False,
        )
        with (
            mock.patch(
                "graphdb.object_summary_pipeline.run_single_object_summary_job",
                return_value=result,
            ) as run_job,
            mock.patch(
                "graphdb.object_summary_pipeline.ObjectSummaryIndexer._phase_s2_embed_for_qns",
                new=mock.AsyncMock(),
            ),
        ):
            _process_candidates(
                None, self.state, candidates,
                stats=SummaryPassStats(), max_objects=20,
            )
        self.assertEqual(1, run_job.call_count)
        self.assertIsNone(self.state.get_object_summary_channel_pause())

    def test_s2_catchup_is_bounded(self) -> None:
        candidates = [
            {"qualified_name": "Q1", "path": "/tmp/1"},
            {"qualified_name": "Q2", "path": "/tmp/2"},
        ]
        with (
            mock.patch(
                "object_summary.recoil.q.list_objects_needing_summary_embedding_rotating",
                return_value=candidates,
            ) as list_candidates,
            mock.patch(
                "graphdb.object_summary_pipeline.ObjectSummaryIndexer._phase_s2_embed_candidates",
                new=mock.AsyncMock(),
            ) as embed,
        ):
            _run_bounded_s2_catchup(None, self.state, limit=2)
        self.assertEqual(2, list_candidates.call_args.kwargs["limit"])
        self.assertEqual("Q2", self.state.get_object_summary_s2_cursor())
        embed.assert_awaited_once_with(candidates, total_is_complete=False)

    def test_s2_recovery_probe_unavailable_defers_without_second_request(self) -> None:
        candidates = [{"qualified_name": "Q1", "path": "/tmp/1"}]
        availability = EmbeddingAvailability(
            enabled=True,
            available=False,
            reason="timeout",
        )
        indexer = ObjectSummaryIndexer(
            None, embedding_availability=availability,
        )
        with mock.patch(
            "graphdb.embedding_service.get_embedding_service",
        ) as get_service:
            outcome = asyncio.run(
                indexer._phase_s2_embed_candidates(candidates)
            )

        get_service.assert_not_called()
        self.assertEqual("provider_unavailable", outcome.error_code)
        self.assertIn(
            "embedding:object_summary",
            runtime_state.get_degraded_reasons(),
        )

    def test_successful_recovery_probe_clears_empty_s2_degraded_state(self) -> None:
        runtime_state.set_degraded_reason(
            "embedding:object_summary",
            "embedding unavailable: timeout",
        )
        availability = EmbeddingAvailability(
            enabled=True,
            available=True,
            dimension=4096,
        )
        indexer = ObjectSummaryIndexer(
            None, embedding_availability=availability,
        )
        with mock.patch.object(
            indexer, "_s2_vector_index_online", return_value=True,
        ):
            outcome = asyncio.run(
                indexer._phase_s2_embed_candidates([])
            )

        self.assertTrue(outcome.complete)
        self.assertNotIn(
            "embedding:object_summary",
            runtime_state.get_degraded_reasons(),
        )

    def test_unavailable_empty_s2_has_no_fabricated_deferred_item(self) -> None:
        availability = EmbeddingAvailability(
            enabled=True,
            available=False,
            reason="timeout",
        )
        indexer = ObjectSummaryIndexer(
            None, embedding_availability=availability,
        )
        outcome = asyncio.run(indexer._phase_s2_embed_candidates([]))

        self.assertEqual("provider_unavailable", outcome.error_code)
        self.assertEqual(0, outcome.deferred)

    def test_bounded_s2_keeps_degraded_until_full_queue_is_complete(self) -> None:
        runtime_state.set_degraded_reason(
            "embedding:object_summary",
            "embedding unavailable: timeout",
        )
        availability = EmbeddingAvailability(
            enabled=True,
            available=True,
            dimension=4096,
        )
        indexer = ObjectSummaryIndexer(
            None, embedding_availability=availability,
        )
        service = SimpleNamespace(
            text_format_profile="qwen3",
            transport="openrouter",
            effective_chunk_chars=4000,
            model="test-model",
        )
        result = ObjectSummaryEmbeddingResult(
            ok=True,
            qualified_name="Q1",
        )
        with (
            mock.patch.object(
                indexer, "_s2_vector_index_online", return_value=True,
            ),
            mock.patch(
                "graphdb.embedding_service.get_embedding_service",
                return_value=service,
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.embed_summary_for_object",
                return_value=result,
            ),
        ):
            outcome = asyncio.run(
                indexer._phase_s2_embed_candidates(
                    [{"qualified_name": "Q1"}],
                    total_is_complete=False,
                )
            )

        self.assertFalse(outcome.complete)
        self.assertGreater(outcome.deferred, 0)
        self.assertIn(
            "embedding:object_summary",
            runtime_state.get_degraded_reasons(),
        )

    def test_manual_mode_still_runs_s2_recovery(self) -> None:
        settings_obj = SimpleNamespace(
            incremental_loading_enabled=True,
            enable_routine_description_embedding=False,
            enable_metadata_description_embedding=False,
            enable_bsl_code_search=False,
            object_summary_enabled=True,
        )
        index_status.init_from_settings(settings_obj)
        state = mock.Mock()
        state.is_object_summary_hash_baseline_complete.return_value = True
        s2_outcome = SimpleNamespace(
            total=0,
            done=0,
            failed=0,
            deferred=0,
            complete=True,
            error_code="",
        )
        with (
            mock.patch.object(settings, "object_summary_enabled", True),
            mock.patch.object(
                settings, "object_summary_generation_mode", "manual",
            ),
            mock.patch.object(
                settings, "object_summary_scheduled_max_objects_per_pass", 20,
            ),
            mock.patch("object_summary.recoil.try_acquire", return_value=True),
            mock.patch("object_summary.recoil.release"),
            mock.patch(
                "object_summary.recoil._reconcile_rows", return_value=[],
            ),
            mock.patch(
                "object_summary.recoil._run_bounded_s2_catchup",
                return_value=s2_outcome,
            ) as s2,
        ):
            run_scheduled_object_summary_pass(None, state, None)

        s2.assert_called_once()
        task = index_status.build_status_payload()["background_tasks"][
            "OBJECT_SUMMARY"
        ]
        self.assertEqual("completed", task["status"])

    def test_partial_sync_defers_s0_s1_but_still_runs_s2(self) -> None:
        settings_obj = SimpleNamespace(
            incremental_loading_enabled=True,
            enable_routine_description_embedding=False,
            enable_metadata_description_embedding=False,
            enable_bsl_code_search=False,
            object_summary_enabled=True,
        )
        index_status.init_from_settings(settings_obj)
        state = mock.Mock()
        s2_outcome = SimpleNamespace(
            total=0,
            done=0,
            failed=0,
            deferred=0,
            complete=True,
            error_code="",
        )
        with (
            mock.patch.object(settings, "object_summary_enabled", True),
            mock.patch.object(
                settings, "object_summary_scheduled_max_objects_per_pass", 20,
            ),
            mock.patch("object_summary.recoil.try_acquire", return_value=True),
            mock.patch("object_summary.recoil.release"),
            mock.patch("object_summary.recoil.run_hash_baseline") as baseline,
            mock.patch("object_summary.recoil._reconcile_rows") as reconcile,
            mock.patch("object_summary.recoil._process_candidates") as process,
            mock.patch(
                "object_summary.recoil._run_bounded_s2_catchup",
                return_value=s2_outcome,
            ) as s2,
        ):
            stats = run_scheduled_object_summary_pass(
                None,
                state,
                None,
                graph_complete_for_summary=False,
            )

        baseline.assert_not_called()
        reconcile.assert_not_called()
        process.assert_not_called()
        s2.assert_called_once()
        self.assertEqual(1, stats.deferred)
        task = index_status.build_status_payload()["background_tasks"][
            "OBJECT_SUMMARY"
        ]
        self.assertEqual("failed", task["status"])
        self.assertEqual("partial_failure", task["error_code"])
        self.assertIn("не полностью", task["note"])

    def test_manual_mode_s2_outage_marks_failed(self) -> None:
        settings_obj = SimpleNamespace(
            incremental_loading_enabled=True,
            enable_routine_description_embedding=False,
            enable_metadata_description_embedding=False,
            enable_bsl_code_search=False,
            object_summary_enabled=True,
        )
        index_status.init_from_settings(settings_obj)
        state = mock.Mock()
        state.is_object_summary_hash_baseline_complete.return_value = True
        s2_outcome = SimpleNamespace(
            total=0,
            done=0,
            failed=0,
            deferred=0,
            complete=False,
            error_code="provider_unavailable",
        )
        with (
            mock.patch.object(settings, "object_summary_enabled", True),
            mock.patch.object(
                settings, "object_summary_generation_mode", "manual",
            ),
            mock.patch.object(
                settings, "object_summary_scheduled_max_objects_per_pass", 20,
            ),
            mock.patch("object_summary.recoil.try_acquire", return_value=True),
            mock.patch("object_summary.recoil.release"),
            mock.patch(
                "object_summary.recoil._reconcile_rows", return_value=[],
            ),
            mock.patch(
                "object_summary.recoil._run_bounded_s2_catchup",
                return_value=s2_outcome,
            ),
        ):
            run_scheduled_object_summary_pass(None, state, None)

        task = index_status.build_status_payload()["background_tasks"][
            "OBJECT_SUMMARY"
        ]
        self.assertEqual("failed", task["status"])
        self.assertEqual("provider_unavailable", task["error_code"])

    def test_unprocessed_refresh_remains_in_persistent_queue(self) -> None:
        candidates = [
            SummaryCandidate(
                qualified_name=f"TEST/Config/Документы/Заказ{i}",
                action="refresh",
                source_type="xml",
                target_hash=f"h{i}",
            )
            for i in range(2)
        ]
        failed = SingleObjectJobResult(
            ok=False,
            qualified_name=candidates[0].qualified_name,
            action="refresh",
            archive_dir=None,
            published=False,
            embedding_ok=False,
            error="invalid summary",
            error_class="object",
        )
        with mock.patch(
            "graphdb.object_summary_pipeline.run_single_object_summary_job",
            return_value=failed,
        ):
            _process_candidates(
                None, self.state, candidates,
                stats=SummaryPassStats(), max_objects=1,
            )

        due = self.state.list_due_object_summary_retries(now=10**10)
        self.assertEqual(2, len(due))
        by_qn = {item["object_qn"]: item for item in due}
        self.assertEqual(1, by_qn[candidates[0].qualified_name]["failure_count"])
        self.assertEqual(0, by_qn[candidates[1].qualified_name]["failure_count"])

    def test_changed_result_stays_due_without_failure_increment(self) -> None:
        candidate = SummaryCandidate(
            qualified_name="TEST/Config/Документы/Заказ",
            action="refresh",
            source_type="xml",
            target_hash="hash-old",
        )
        changed = SingleObjectJobResult(
            ok=False,
            qualified_name=candidate.qualified_name,
            action="refresh",
            archive_dir=None,
            published=False,
            embedding_ok=False,
            error="object_changed_during_generation",
            error_class="changed",
        )
        stats = SummaryPassStats()
        with mock.patch(
            "graphdb.object_summary_pipeline.run_single_object_summary_job",
            return_value=changed,
        ):
            _process_candidates(
                None, self.state, [candidate], stats=stats, max_objects=1,
            )

        retry = self.state.get_object_summary_retry(
            source_type="xml",
            object_qn=candidate.qualified_name,
            target_hash="hash-old",
        )
        self.assertIsNotNone(retry)
        self.assertEqual(0, retry["failure_count"])
        self.assertEqual("pending", retry["status"])
        self.assertEqual(0, stats.failed)
        self.assertEqual(1, stats.deferred)

    def test_due_retry_replaces_changed_hash_identity(self) -> None:
        qn = "TEST/Config/Документы/Заказ"
        self.state.upsert_object_state("xml", qn, "hash-new", set())
        self.state.queue_object_summary_retry(
            source_type="xml",
            object_qn=qn,
            target_hash="hash-old",
            action="refresh",
            next_retry_at=0,
            now=0,
        )
        with mock.patch(
            "object_summary.recoil.q.get_generation_objects_by_qns",
            return_value=[{
                "qualified_name": qn,
                "object_summary_path": "summary.json",
            }],
        ):
            candidates = _collect_due_retries(None, self.state, limit=10)

        self.assertEqual(1, len(candidates))
        self.assertEqual("hash-new", candidates[0].target_hash)
        self.assertIsNone(
            self.state.get_object_summary_retry(
                source_type="xml", object_qn=qn, target_hash="hash-old",
            )
        )

    def test_refresh_does_not_clear_summary_fields_before_publish(self) -> None:
        qn = "TEST/Config/Документы/Заказ"
        self.state.upsert_object_state("xml", qn, "hash-1", set())
        archive = Path(self.tmp.name) / "archive"
        archive.mkdir()
        for name in ("profile.toon", "summary.json", "summary.md", "meta.json"):
            (archive / name).write_text("ok", encoding="utf-8")
        artifacts = SimpleNamespace(search_text="text")
        build = BuildAttemptResult(
            ok=True,
            qualified_name=qn,
            artifacts=artifacts,
            provider="test",
            model="test",
            input_tokens=1,
            output_tokens=1,
            total_tokens=2,
            cost_amount=0.0,
            cost_unit="USD",
            cost_source="test",
            duration_ms=1,
        )
        call_order: list[str] = []

        def _track_clear(*_args, **_kwargs):
            call_order.append("clear")

        def _track_publish(*_args, **_kwargs):
            call_order.append("publish")

        with (
            mock.patch(
                "graphdb.object_summary_pipeline.q.get_generation_object_by_qn",
                return_value={
                    "qualified_name": qn,
                    "config_name": "Config",
                    "category": "Документы",
                    "name": "Заказ",
                },
            ),
            mock.patch(
                "object_summary.llm.get_object_summary_llm",
                return_value=object(),
            ),
            mock.patch(
                "graphdb.object_summary_pipeline._flush_llm_attempt_metrics",
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.os_storage.object_dir",
                return_value=Path(self.tmp.name) / "object",
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.os_storage.archive_summary_files",
                return_value=archive,
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.build_summary_artifacts",
                return_value=build,
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.write_summary_artifacts",
                return_value=Path(self.tmp.name) / "summary.json",
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.q.publish_summary_atomic",
                side_effect=_track_publish,
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.q.clear_summary_fields",
                side_effect=_track_clear,
            ),
        ):
            result = _run_single_object_summary_job_owned(
                None,
                project_name="TEST",
                qualified_name=qn,
                action="refresh",
                expected_object_hash="hash-1",
                expected_source_type="xml",
                incremental_state=self.state,
                embed=False,
            )

        self.assertTrue(result.ok)
        self.assertTrue(result.published)
        self.assertEqual(["publish"], call_order)

    def test_hash_change_during_llm_is_not_published(self) -> None:
        qn = "TEST/Config/Документы/Заказ"
        self.state.upsert_object_state("xml", qn, "hash-new", set())
        artifacts = SimpleNamespace(search_text="stale")
        build = BuildAttemptResult(
            ok=True,
            qualified_name=qn,
            artifacts=artifacts,
            provider="test",
            model="test",
            input_tokens=1,
            output_tokens=1,
            total_tokens=2,
            cost_amount=0.0,
            cost_unit="USD",
            cost_source="test",
            duration_ms=1,
        )
        with (
            mock.patch(
                "graphdb.object_summary_pipeline.q.get_generation_object_by_qn",
                return_value={
                    "qualified_name": qn,
                    "config_name": "Config",
                    "category": "Документы",
                    "name": "Заказ",
                },
            ),
            mock.patch(
                "object_summary.llm.get_object_summary_llm",
                return_value=object(),
            ),
            mock.patch(
                "graphdb.object_summary_pipeline._flush_llm_attempt_metrics",
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.build_summary_artifacts",
                return_value=build,
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.write_summary_artifacts",
            ) as write,
            mock.patch(
                "graphdb.object_summary_pipeline.q.publish_summary_atomic",
            ) as publish,
        ):
            result = _run_single_object_summary_job_owned(
                None,
                project_name="TEST",
                qualified_name=qn,
                action="create",
                expected_object_hash="hash-old",
                expected_source_type="xml",
                incremental_state=self.state,
                embed=False,
            )

        self.assertFalse(result.ok)
        self.assertFalse(result.published)
        self.assertEqual("object_changed_during_generation", result.error)
        write.assert_not_called()
        publish.assert_not_called()

    def test_local_state_detects_hash_change_during_llm_and_closes(self) -> None:
        qn = "TEST/Config/Документы/Заказ"
        state = mock.Mock()
        state.get_object_hash_by_qn.side_effect = [
            ("xml", "hash-old"),
            ("xml", "hash-new"),
        ]
        artifacts = SimpleNamespace(search_text="stale")
        build = BuildAttemptResult(
            ok=True, qualified_name=qn, artifacts=artifacts,
            provider="test", model="test", input_tokens=1, output_tokens=1,
            total_tokens=2, cost_amount=0.0, cost_unit="USD",
            cost_source="test", duration_ms=1,
        )
        with (
            mock.patch(
                "incremental.state.IncrementalLoadingState", return_value=state,
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.q.get_generation_object_by_qn",
                return_value={
                    "qualified_name": qn,
                    "config_name": "Config",
                    "category": "Документы",
                    "name": "Заказ",
                },
            ),
            mock.patch(
                "object_summary.llm.get_object_summary_llm", return_value=object(),
            ),
            mock.patch(
                "graphdb.object_summary_pipeline._flush_llm_attempt_metrics",
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.build_summary_artifacts",
                return_value=build,
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.write_summary_artifacts",
            ) as write,
            mock.patch(
                "graphdb.object_summary_pipeline.q.publish_summary_atomic",
            ) as publish,
        ):
            result = _run_single_object_summary_job_owned(
                None,
                project_name="TEST",
                qualified_name=qn,
                action="create",
                embed=False,
            )

        self.assertEqual("object_changed_during_generation", result.error)
        write.assert_not_called()
        publish.assert_not_called()
        state.close.assert_called_once()

    def test_local_hash_read_failure_fails_closed(self) -> None:
        qn = "TEST/Config/Документы/Заказ"
        state = mock.Mock()
        state.get_object_hash_by_qn.side_effect = [
            ("xml", "hash-old"),
            RuntimeError("sqlite busy"),
        ]
        build = BuildAttemptResult(
            ok=True, qualified_name=qn,
            artifacts=SimpleNamespace(search_text="stale"),
            provider="test", model="test", input_tokens=1, output_tokens=1,
            total_tokens=2, cost_amount=0.0, cost_unit="USD",
            cost_source="test", duration_ms=1,
        )
        with (
            mock.patch(
                "incremental.state.IncrementalLoadingState", return_value=state,
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.q.get_generation_object_by_qn",
                return_value={
                    "qualified_name": qn,
                    "config_name": "Config",
                    "category": "Документы",
                    "name": "Заказ",
                },
            ),
            mock.patch(
                "object_summary.llm.get_object_summary_llm", return_value=object(),
            ),
            mock.patch(
                "graphdb.object_summary_pipeline._flush_llm_attempt_metrics",
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.build_summary_artifacts",
                return_value=build,
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.write_summary_artifacts",
            ) as write,
            mock.patch(
                "graphdb.object_summary_pipeline.q.publish_summary_atomic",
            ) as publish,
        ):
            result = _run_single_object_summary_job_owned(
                None,
                project_name="TEST",
                qualified_name=qn,
                action="create",
                embed=False,
            )

        self.assertEqual("changed", result.error_class)
        write.assert_not_called()
        publish.assert_not_called()
        state.close.assert_called_once()

    def test_refresh_change_before_publish_restores_archive(self) -> None:
        qn = "TEST/Config/Документы/Заказ"
        state = mock.Mock()
        state.get_object_hash_by_qn.side_effect = [
            ("xml", "hash-old"),
            ("xml", "hash-old"),
            ("xml", "hash-new"),
        ]
        archive = Path(self.tmp.name) / "freshness-archive"
        archive.mkdir()
        for name in ("profile.toon", "summary.json", "summary.md", "meta.json"):
            (archive / name).write_text("old", encoding="utf-8")
        build = BuildAttemptResult(
            ok=True, qualified_name=qn,
            artifacts=SimpleNamespace(search_text="stale"),
            provider="test", model="test", input_tokens=1, output_tokens=1,
            total_tokens=2, cost_amount=0.0, cost_unit="USD",
            cost_source="test", duration_ms=1,
        )
        with (
            mock.patch(
                "incremental.state.IncrementalLoadingState", return_value=state,
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.q.get_generation_object_by_qn",
                return_value={
                    "qualified_name": qn,
                    "config_name": "Config",
                    "category": "Документы",
                    "name": "Заказ",
                },
            ),
            mock.patch(
                "object_summary.llm.get_object_summary_llm", return_value=object(),
            ),
            mock.patch(
                "graphdb.object_summary_pipeline._flush_llm_attempt_metrics",
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.os_storage.object_dir",
                return_value=Path(self.tmp.name) / "object",
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.os_storage.archive_summary_files",
                return_value=archive,
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.build_summary_artifacts",
                return_value=build,
            ),
            mock.patch(
                "graphdb.object_summary_pipeline.write_summary_artifacts",
                return_value=Path(self.tmp.name) / "object" / "summary.json",
            ) as write,
            mock.patch(
                "graphdb.object_summary_pipeline.os_storage."
                "restore_summary_files_from_archive",
                return_value=4,
            ) as restore,
            mock.patch(
                "graphdb.object_summary_pipeline.q.publish_summary_atomic",
            ) as publish,
        ):
            result = _run_single_object_summary_job_owned(
                None,
                project_name="TEST",
                qualified_name=qn,
                action="refresh",
                embed=False,
            )

        self.assertEqual("object_changed_during_generation", result.error)
        write.assert_called_once()
        restore.assert_called_once_with(
            archive, Path(self.tmp.name) / "object",
        )
        publish.assert_not_called()
        state.close.assert_called_once()

    def test_local_state_closes_on_success_build_and_publish_failure(self) -> None:
        qn = "TEST/Config/Документы/Заказ"
        successful_build = BuildAttemptResult(
            ok=True, qualified_name=qn,
            artifacts=SimpleNamespace(search_text="fresh"),
            provider="test", model="test", input_tokens=1, output_tokens=1,
            total_tokens=2, cost_amount=0.0, cost_unit="USD",
            cost_source="test", duration_ms=1,
        )
        failed_build = BuildAttemptResult(
            ok=False, qualified_name=qn, artifacts=None,
            provider="test", model="test", input_tokens=1, output_tokens=0,
            total_tokens=1, cost_amount=0.0, cost_unit="USD",
            cost_source="test", duration_ms=1,
            error="invalid", error_class="object",
        )
        cases = (
            ("success", successful_build, None, True),
            ("build", failed_build, None, False),
            ("publish", successful_build, RuntimeError("neo4j down"), False),
        )
        for label, build, publish_error, expected_ok in cases:
            with self.subTest(label=label):
                state = mock.Mock()
                state.get_object_hash_by_qn.return_value = ("xml", "hash-1")
                with (
                    mock.patch(
                        "incremental.state.IncrementalLoadingState",
                        return_value=state,
                    ),
                    mock.patch(
                        "graphdb.object_summary_pipeline.q."
                        "get_generation_object_by_qn",
                        return_value={
                            "qualified_name": qn,
                            "config_name": "Config",
                            "category": "Документы",
                            "name": "Заказ",
                        },
                    ),
                    mock.patch(
                        "object_summary.llm.get_object_summary_llm",
                        return_value=object(),
                    ),
                    mock.patch(
                        "graphdb.object_summary_pipeline."
                        "_flush_llm_attempt_metrics",
                    ),
                    mock.patch(
                        "graphdb.object_summary_pipeline."
                        "build_summary_artifacts",
                        return_value=build,
                    ),
                    mock.patch(
                        "graphdb.object_summary_pipeline."
                        "write_summary_artifacts",
                        return_value=Path(self.tmp.name) / "summary.json",
                    ),
                    mock.patch(
                        "graphdb.object_summary_pipeline.q."
                        "publish_summary_atomic",
                        side_effect=publish_error,
                    ),
                    mock.patch(
                        "graphdb.object_summary_pipeline.logger.exception",
                    ),
                ):
                    result = _run_single_object_summary_job_owned(
                        None,
                        project_name="TEST",
                        qualified_name=qn,
                        action="create",
                        embed=False,
                    )

                self.assertEqual(expected_ok, result.ok)
                state.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
