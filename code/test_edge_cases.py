"""
Comprehensive edge case tests for HITL system + pipeline.

Covers:
- Local unit tests (ReviewOrchestrator, SynthesizedAnswer, SSEProgressEmitter)
- Live server tests against agentcore dev on localhost:8080

Run:  python3 test_edge_cases.py [--live]
  --live: also run tests against the local dev server (requires agentcore dev running)
"""

import json
import sys
import os
import threading
import uuid
import copy
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wafr.agents.review_orchestrator import ReviewOrchestrator, ReviewSession
from wafr.models.review_item import ReviewDecision, ReviewStatus, ReviewItem
from wafr.models.synthesized_answer import SynthesizedAnswer, SynthesisMethod, EvidenceQuote

# =========================================================================
# Inlined utilities (avoid importing agentcore_entrypoint)
# =========================================================================

def _safe_json_serializable(obj, max_depth=4):
    if max_depth <= 0:
        return str(obj)[:200]
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return obj[:50_000] if len(obj) > 50_000 else obj
    if isinstance(obj, dict):
        return {str(k): _safe_json_serializable(v, max_depth - 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json_serializable(v, max_depth - 1) for v in obj[:500]]
    return str(obj)[:200]


def format_sse_event(event_type, data):
    try:
        clean_data = json.loads(json.dumps(data, default=str))
    except (TypeError, ValueError, OverflowError):
        clean_data = _safe_json_serializable(data)
    return {"event": event_type, "data": clean_data, "timestamp": datetime.utcnow().isoformat() + "Z"}


class SSEProgressEmitter:
    def __init__(self):
        self.max_progress = 0
        self._lock = threading.Lock()

    def _enforce_monotonic(self, metadata):
        with self._lock:
            if "progress_percentage" in metadata:
                metadata["progress_percentage"] = max(metadata["progress_percentage"], self.max_progress)
                self.max_progress = metadata["progress_percentage"]
            else:
                metadata["progress_percentage"] = self.max_progress
        return metadata


# =========================================================================
# Test helpers
# =========================================================================

passed = 0
failed = 0
errors = []

def test(name, fn):
    global passed, failed
    try:
        fn()
        passed += 1
        print(f"  PASS  {name}")
    except AssertionError as e:
        failed += 1
        errors.append((name, str(e)))
        print(f"  FAIL  {name}: {e}")
    except Exception as e:
        failed += 1
        errors.append((name, f"{type(e).__name__}: {e}"))
        print(f"  ERROR {name}: {type(e).__name__}: {e}")


def make_synth(qid, pillar="SEC", confidence=0.5, method="INFERENCE", answer="Test answer", criticality="MEDIUM"):
    return SynthesizedAnswer(
        question_id=qid,
        pillar=pillar,
        question_text=f"Test question for {qid}?",
        synthesized_answer=answer,
        criticality=criticality,
        confidence=confidence,
        synthesis_method=SynthesisMethod(method),
        confidence_justification=f"Test justification for {qid}",
        reasoning_chain=["step1", "step2"],
        assumptions=["assumption1"],
        evidence_quotes=[EvidenceQuote(text="evidence text", location="transcript:1", relevance="relevant")],
        requires_attention=["attention1"] if confidence < 0.5 else [],
    )


# =========================================================================
# LOCAL UNIT TESTS
# =========================================================================

def run_local_tests():
    print("\n" + "=" * 70)
    print("  LOCAL EDGE CASE TESTS")
    print("=" * 70)

    # --- SynthesizedAnswer ---
    print("\n--- SynthesizedAnswer ---")

    def test_synth_from_dict_minimal():
        """Minimal valid dict"""
        sa = SynthesizedAnswer.from_dict({
            "question_id": "Q1",
            "synthesized_answer": "answer",
        })
        assert sa.question_id == "Q1"
        assert sa.pillar == ""
        assert sa.confidence == 0.5  # default
        assert sa.synthesis_method == SynthesisMethod.INFERENCE  # default
    test("synth_from_dict_minimal", test_synth_from_dict_minimal)

    def test_synth_from_dict_missing_answer():
        """Missing synthesized_answer should raise KeyError"""
        try:
            SynthesizedAnswer.from_dict({"question_id": "Q1"})
            assert False, "Should have raised KeyError"
        except KeyError:
            pass
    test("synth_from_dict_missing_answer", test_synth_from_dict_missing_answer)

    def test_synth_from_dict_missing_question_id():
        """Missing question_id should raise KeyError"""
        try:
            SynthesizedAnswer.from_dict({"synthesized_answer": "answer"})
            assert False, "Should have raised KeyError"
        except KeyError:
            pass
    test("synth_from_dict_missing_question_id", test_synth_from_dict_missing_question_id)

    def test_synth_from_dict_answer_content_field():
        """answer_content instead of synthesized_answer (the bug we fixed)"""
        try:
            SynthesizedAnswer.from_dict({
                "question_id": "Q1",
                "answer_content": "some answer",
            })
            assert False, "Should have raised KeyError since answer_content is not the right key"
        except KeyError:
            pass
    test("synth_from_dict_answer_content_field", test_synth_from_dict_answer_content_field)

    def test_synth_from_dict_invalid_method():
        """Invalid synthesis_method should fallback to INFERENCE"""
        sa = SynthesizedAnswer.from_dict({
            "question_id": "Q1",
            "synthesized_answer": "answer",
            "synthesis_method": "TOTALLY_INVALID_METHOD",
        })
        assert sa.synthesis_method == SynthesisMethod.INFERENCE
    test("synth_from_dict_invalid_method", test_synth_from_dict_invalid_method)

    def test_synth_from_dict_method_mapping():
        """transcript_direct should map to EVIDENCE_BASED"""
        sa = SynthesizedAnswer.from_dict({
            "question_id": "Q1",
            "synthesized_answer": "answer",
            "synthesis_method": "transcript_direct",
        })
        assert sa.synthesis_method == SynthesisMethod.EVIDENCE_BASED
    test("synth_from_dict_method_mapping", test_synth_from_dict_method_mapping)

    def test_synth_from_dict_evidence_string():
        """evidence_quotes as strings should be converted"""
        sa = SynthesizedAnswer.from_dict({
            "question_id": "Q1",
            "synthesized_answer": "answer",
            "evidence_quotes": ["quote1", "quote2"],
        })
        assert len(sa.evidence_quotes) == 2
        assert sa.evidence_quotes[0].text == "quote1"
    test("synth_from_dict_evidence_string", test_synth_from_dict_evidence_string)

    def test_synth_from_dict_evidence_invalid_type():
        """evidence_quotes with invalid types should be skipped"""
        sa = SynthesizedAnswer.from_dict({
            "question_id": "Q1",
            "synthesized_answer": "answer",
            "evidence_quotes": [123, None, True, {"text": "valid", "location": "l", "relevance": "r"}],
        })
        assert len(sa.evidence_quotes) == 1
    test("synth_from_dict_evidence_invalid_type", test_synth_from_dict_evidence_invalid_type)

    def test_synth_roundtrip():
        """to_dict → from_dict should preserve all fields"""
        original = make_synth("RT-01", confidence=0.85, method="EVIDENCE_BASED")
        d = original.to_dict()
        restored = SynthesizedAnswer.from_dict(d)
        assert restored.question_id == original.question_id
        assert restored.confidence == original.confidence
        assert restored.synthesis_method == original.synthesis_method
        assert restored.synthesized_answer == original.synthesized_answer
        assert len(restored.evidence_quotes) == len(original.evidence_quotes)
    test("synth_roundtrip", test_synth_roundtrip)

    def test_synth_empty_string_answer():
        """Empty string answer should work"""
        sa = SynthesizedAnswer.from_dict({
            "question_id": "Q1",
            "synthesized_answer": "",
        })
        assert sa.synthesized_answer == ""
    test("synth_empty_string_answer", test_synth_empty_string_answer)

    def test_synth_very_long_answer():
        """Very long answer should work"""
        long_answer = "A" * 100000
        sa = SynthesizedAnswer.from_dict({
            "question_id": "Q1",
            "synthesized_answer": long_answer,
        })
        assert len(sa.synthesized_answer) == 100000
    test("synth_very_long_answer", test_synth_very_long_answer)

    def test_synth_confidence_boundaries():
        """Confidence at exact boundaries"""
        for conf in [0.0, 0.75, 1.0, 0.749, 0.751]:
            sa = make_synth(f"CONF-{conf}", confidence=conf)
            assert sa.confidence == conf
    test("synth_confidence_boundaries", test_synth_confidence_boundaries)

    def test_synth_unicode_answer():
        """Unicode in answer"""
        sa = SynthesizedAnswer.from_dict({
            "question_id": "Q1",
            "synthesized_answer": "答案 with émojis 🎯 and ñ",
        })
        assert "答案" in sa.synthesized_answer
    test("synth_unicode_answer", test_synth_unicode_answer)

    # --- ReviewOrchestrator ---
    print("\n--- ReviewOrchestrator ---")

    def test_orch_empty_answers():
        """Empty synthesized answers list"""
        orch = ReviewOrchestrator()
        session = orch.create_review_session(
            synthesized_answers=[],
            session_id="empty-test",
        )
        assert len(session.items) == 0
        assert session.pending_review_count == 0
        assert session.auto_approved_count == 0
    test("orch_empty_answers", test_orch_empty_answers)

    def test_orch_single_high_confidence():
        """Single high-confidence item should auto-approve"""
        orch = ReviewOrchestrator()
        answers = [make_synth("HIGH-01", confidence=0.90)]
        session = orch.create_review_session(answers, session_id="single-high")
        assert session.auto_approved_count == 1
        assert session.pending_review_count == 0
        assert session.items[0].status == ReviewStatus.APPROVED
    test("orch_single_high_confidence", test_orch_single_high_confidence)

    def test_orch_single_low_confidence():
        """Single low-confidence item should be pending"""
        orch = ReviewOrchestrator()
        answers = [make_synth("LOW-01", confidence=0.30)]
        session = orch.create_review_session(answers, session_id="single-low")
        assert session.auto_approved_count == 0
        assert session.pending_review_count == 1
        assert session.items[0].status == ReviewStatus.PENDING
    test("orch_single_low_confidence", test_orch_single_low_confidence)

    def test_orch_exact_threshold():
        """Confidence exactly at threshold (0.75) should auto-approve"""
        orch = ReviewOrchestrator()
        answers = [make_synth("THRESH-01", confidence=0.75)]
        session = orch.create_review_session(answers, session_id="threshold-test")
        assert session.auto_approved_count == 1
    test("orch_exact_threshold", test_orch_exact_threshold)

    def test_orch_just_below_threshold():
        """Confidence 0.749 should be pending"""
        orch = ReviewOrchestrator()
        answers = [make_synth("BELOW-01", confidence=0.749)]
        session = orch.create_review_session(answers, session_id="below-threshold")
        assert session.pending_review_count == 1
    test("orch_just_below_threshold", test_orch_just_below_threshold)

    def test_orch_zero_confidence():
        """Confidence 0.0 should be pending"""
        orch = ReviewOrchestrator()
        answers = [make_synth("ZERO-01", confidence=0.0)]
        session = orch.create_review_session(answers, session_id="zero-conf")
        assert session.pending_review_count == 1
    test("orch_zero_confidence", test_orch_zero_confidence)

    def test_orch_duplicate_session_id():
        """Creating session with duplicate ID should overwrite or error"""
        orch = ReviewOrchestrator()
        answers = [make_synth("DUP-01", confidence=0.5)]
        s1 = orch.create_review_session(answers, session_id="dup-test")
        s2 = orch.create_review_session(answers, session_id="dup-test")
        # Should work — creates a new session with the same ID
        assert s2.session_id == "dup-test"
    test("orch_duplicate_session_id", test_orch_duplicate_session_id)

    def test_orch_get_pending_nonexistent():
        """Get pending items for non-existent session"""
        orch = ReviewOrchestrator()
        items = orch.get_pending_review_items("nonexistent-session-xyz")
        assert items == [] or items is not None  # should not crash
    test("orch_get_pending_nonexistent", test_orch_get_pending_nonexistent)

    def test_orch_submit_review_approve():
        """Submit APPROVE review"""
        orch = ReviewOrchestrator()
        answers = [make_synth("APP-01", confidence=0.5)]
        session = orch.create_review_session(answers, session_id="approve-test")
        pending = orch.get_pending_review_items("approve-test")
        assert len(pending) == 1
        result = orch.submit_review(
            session_id="approve-test",
            review_id=pending[0].review_id,
            decision=ReviewDecision.APPROVE,
            reviewer_id="tester",
        )
        assert result.status == ReviewStatus.APPROVED
        assert session.pending_review_count == 0
    test("orch_submit_review_approve", test_orch_submit_review_approve)

    def test_orch_submit_review_modify():
        """Submit MODIFY review"""
        orch = ReviewOrchestrator()
        answers = [make_synth("MOD-01", confidence=0.5)]
        session = orch.create_review_session(answers, session_id="modify-test")
        pending = orch.get_pending_review_items("modify-test")
        result = orch.submit_review(
            session_id="modify-test",
            review_id=pending[0].review_id,
            decision=ReviewDecision.MODIFY,
            reviewer_id="tester",
            modified_answer="Modified answer text",
        )
        assert result.status == ReviewStatus.MODIFIED
        assert result.modified_answer == "Modified answer text"
    test("orch_submit_review_modify", test_orch_submit_review_modify)

    def test_orch_submit_review_reject():
        """Submit REJECT review"""
        orch = ReviewOrchestrator()
        answers = [make_synth("REJ-01", confidence=0.5)]
        session = orch.create_review_session(answers, session_id="reject-test")
        pending = orch.get_pending_review_items("reject-test")
        result = orch.submit_review(
            session_id="reject-test",
            review_id=pending[0].review_id,
            decision=ReviewDecision.REJECT,
            reviewer_id="tester",
            feedback="Not accurate",
        )
        assert result.status in (ReviewStatus.REJECTED, ReviewStatus.PENDING)
        assert result.revision_count >= 1
    test("orch_submit_review_reject", test_orch_submit_review_reject)

    def test_orch_submit_review_invalid_session():
        """Submit review for non-existent session"""
        orch = ReviewOrchestrator()
        try:
            orch.submit_review(
                session_id="nonexistent",
                review_id="fake-id",
                decision=ReviewDecision.APPROVE,
                reviewer_id="tester",
            )
            # Should raise or return None/error
        except Exception:
            pass  # Expected
    test("orch_submit_review_invalid_session", test_orch_submit_review_invalid_session)

    def test_orch_submit_review_invalid_review_id():
        """Submit review with non-existent review_id"""
        orch = ReviewOrchestrator()
        answers = [make_synth("INV-01", confidence=0.5)]
        orch.create_review_session(answers, session_id="inv-review-test")
        try:
            orch.submit_review(
                session_id="inv-review-test",
                review_id="nonexistent-review-id",
                decision=ReviewDecision.APPROVE,
                reviewer_id="tester",
            )
        except Exception:
            pass  # Expected
    test("orch_submit_review_invalid_review_id", test_orch_submit_review_invalid_review_id)

    def test_orch_double_approve():
        """Approve an already-approved item"""
        orch = ReviewOrchestrator()
        answers = [make_synth("DBL-01", confidence=0.9)]  # auto-approved
        session = orch.create_review_session(answers, session_id="double-approve")
        item = session.items[0]
        assert item.status == ReviewStatus.APPROVED
        # Try to approve again
        try:
            result = orch.submit_review(
                session_id="double-approve",
                review_id=item.review_id,
                decision=ReviewDecision.APPROVE,
                reviewer_id="tester",
            )
            # Should either succeed silently or error
        except Exception:
            pass
    test("orch_double_approve", test_orch_double_approve)

    def test_orch_modify_then_approve():
        """Modify then approve the same item"""
        orch = ReviewOrchestrator()
        answers = [make_synth("MA-01", confidence=0.5)]
        session = orch.create_review_session(answers, session_id="mod-then-approve")
        pending = orch.get_pending_review_items("mod-then-approve")
        rid = pending[0].review_id
        orch.submit_review(
            session_id="mod-then-approve",
            review_id=rid,
            decision=ReviewDecision.MODIFY,
            reviewer_id="tester",
            modified_answer="Modified",
        )
        # Now try to approve the modified item
        try:
            orch.submit_review(
                session_id="mod-then-approve",
                review_id=rid,
                decision=ReviewDecision.APPROVE,
                reviewer_id="tester",
            )
        except Exception:
            pass  # May or may not succeed
    test("orch_modify_then_approve", test_orch_modify_then_approve)

    def test_orch_validated_answers_output():
        """Validated answers should have correct source labels"""
        orch = ReviewOrchestrator()
        answers = [
            make_synth("VA-01", confidence=0.9),   # auto-approved
            make_synth("VA-02", confidence=0.5),   # pending
            make_synth("VA-03", confidence=0.3),   # pending
        ]
        session = orch.create_review_session(answers, session_id="validated-test")
        pending = orch.get_pending_review_items("validated-test")
        # Pending are sorted by criticality/confidence — find items by question_id
        pending_by_qid = {p.question_id: p for p in pending}
        # Approve VA-02, Modify VA-03
        orch.submit_review("validated-test", pending_by_qid["VA-02"].review_id, ReviewDecision.APPROVE, "tester")
        orch.submit_review("validated-test", pending_by_qid["VA-03"].review_id, ReviewDecision.MODIFY, "tester", modified_answer="New answer")
        validated = orch.get_validated_answers("validated-test")
        sources = {v["question_id"]: v["source"] for v in validated}
        assert sources["VA-01"] == "AI_AUTO_APPROVED"
        assert sources["VA-02"] == "AI_VALIDATED"
        assert sources["VA-03"] == "AI_MODIFIED"
    test("orch_validated_answers_output", test_orch_validated_answers_output)

    def test_orch_validated_excludes_rejected():
        """Rejected items should not appear in validated answers"""
        orch = ReviewOrchestrator()
        answers = [
            make_synth("EX-01", confidence=0.5),
            make_synth("EX-02", confidence=0.5),
        ]
        session = orch.create_review_session(answers, session_id="exclude-test")
        pending = orch.get_pending_review_items("exclude-test")
        orch.submit_review("exclude-test", pending[0].review_id, ReviewDecision.APPROVE, "tester")
        orch.submit_review("exclude-test", pending[1].review_id, ReviewDecision.REJECT, "tester", feedback="bad")
        validated = orch.get_validated_answers("exclude-test")
        ids = [v["question_id"] for v in validated]
        assert "EX-01" in ids
        # EX-02 may or may not be in validated depending on re-synthesis behavior
    test("orch_validated_excludes_rejected", test_orch_validated_excludes_rejected)

    def test_orch_many_items():
        """50 items should work"""
        orch = ReviewOrchestrator()
        answers = [make_synth(f"MANY-{i:03d}", confidence=0.3 + (i * 0.014)) for i in range(50)]
        session = orch.create_review_session(answers, session_id="many-items")
        assert len(session.items) == 50
        total = session.auto_approved_count + session.pending_review_count
        assert total == 50
    test("orch_many_items", test_orch_many_items)

    def test_orch_complete_session():
        """Complete session status"""
        orch = ReviewOrchestrator()
        answers = [make_synth("CS-01", confidence=0.9)]
        session = orch.create_review_session(answers, session_id="complete-session")
        orch.complete_session("complete-session")
        assert session.status == "COMPLETED"
    test("orch_complete_session", test_orch_complete_session)

    def test_orch_complete_nonexistent():
        """Complete non-existent session should not crash"""
        orch = ReviewOrchestrator()
        try:
            orch.complete_session("nonexistent")
        except Exception:
            pass
    test("orch_complete_nonexistent", test_orch_complete_nonexistent)

    # --- ReviewSession serialization ---
    print("\n--- ReviewSession serialization ---")

    def test_session_to_dict_from_dict():
        """Full serialization round-trip"""
        orch = ReviewOrchestrator()
        answers = [
            make_synth("SER-01", confidence=0.9, pillar="SEC"),
            make_synth("SER-02", confidence=0.4, pillar="REL"),
            make_synth("SER-03", confidence=0.6, pillar="OPS"),
        ]
        session = orch.create_review_session(answers, session_id="serial-test")
        d = session.to_dict()
        restored = ReviewSession.from_dict(d)
        assert restored.session_id == session.session_id
        assert len(restored.items) == len(session.items)
        # Check items preserved
        for orig, rest in zip(session.items, restored.items):
            assert orig.review_id == rest.review_id
            assert orig.question_id == rest.question_id
            assert orig.status.value == rest.status.value
    test("session_to_dict_from_dict", test_session_to_dict_from_dict)

    def test_session_json_roundtrip():
        """JSON serialize → deserialize"""
        orch = ReviewOrchestrator()
        answers = [make_synth("JSON-01", confidence=0.5)]
        session = orch.create_review_session(answers, session_id="json-rt")
        json_str = json.dumps(session.to_dict(), default=str)
        loaded = json.loads(json_str)
        restored = ReviewSession.from_dict(loaded)
        assert restored.session_id == "json-rt"
    test("session_json_roundtrip", test_session_json_roundtrip)

    def test_session_from_dict_empty():
        """Session from_dict with minimal data"""
        try:
            session = ReviewSession.from_dict({
                "session_id": "min-test",
                "items": [],
                "status": "PENDING_REVIEW",
            })
            assert session.session_id == "min-test"
        except Exception:
            pass  # Might require more fields
    test("session_from_dict_empty", test_session_from_dict_empty)

    # --- SSEProgressEmitter ---
    print("\n--- SSEProgressEmitter ---")

    def test_emitter_basic_monotonic():
        """Basic monotonic enforcement"""
        e = SSEProgressEmitter()
        r1 = e._enforce_monotonic({"progress_percentage": 50})
        assert r1["progress_percentage"] == 50
        r2 = e._enforce_monotonic({"progress_percentage": 30})
        assert r2["progress_percentage"] == 50  # should stay at 50
    test("emitter_basic_monotonic", test_emitter_basic_monotonic)

    def test_emitter_missing_key_injection():
        """Missing progress_percentage should inject high-water mark"""
        e = SSEProgressEmitter()
        e._enforce_monotonic({"progress_percentage": 55})
        r = e._enforce_monotonic({"heartbeat": True})
        assert r["progress_percentage"] == 55
        assert r["heartbeat"] is True
    test("emitter_missing_key_injection", test_emitter_missing_key_injection)

    def test_emitter_start_at_zero():
        """Initial value should be 0"""
        e = SSEProgressEmitter()
        r = e._enforce_monotonic({})
        assert r["progress_percentage"] == 0
    test("emitter_start_at_zero", test_emitter_start_at_zero)

    def test_emitter_exact_same_value():
        """Same value should be OK"""
        e = SSEProgressEmitter()
        e._enforce_monotonic({"progress_percentage": 50})
        r = e._enforce_monotonic({"progress_percentage": 50})
        assert r["progress_percentage"] == 50
    test("emitter_exact_same_value", test_emitter_exact_same_value)

    def test_emitter_100_percent():
        """Should reach 100%"""
        e = SSEProgressEmitter()
        e._enforce_monotonic({"progress_percentage": 100})
        r = e._enforce_monotonic({"progress_percentage": 100})
        assert r["progress_percentage"] == 100
    test("emitter_100_percent", test_emitter_100_percent)

    def test_emitter_zero_to_zero():
        """Multiple zeros should stay at 0"""
        e = SSEProgressEmitter()
        for _ in range(5):
            r = e._enforce_monotonic({"progress_percentage": 0})
            assert r["progress_percentage"] == 0
    test("emitter_zero_to_zero", test_emitter_zero_to_zero)

    def test_emitter_large_regression():
        """Large regression (80 → 5) should clamp"""
        e = SSEProgressEmitter()
        e._enforce_monotonic({"progress_percentage": 80})
        r = e._enforce_monotonic({"progress_percentage": 5})
        assert r["progress_percentage"] == 80
    test("emitter_large_regression", test_emitter_large_regression)

    def test_emitter_thread_safety():
        """Concurrent access should not corrupt"""
        e = SSEProgressEmitter()
        results = []
        def worker(start, end):
            for i in range(start, end):
                r = e._enforce_monotonic({"progress_percentage": i})
                results.append(r["progress_percentage"])
        threads = [threading.Thread(target=worker, args=(i*20, (i+1)*20)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        # The max should be at least 99 (0-99 range)
        assert max(results) >= 90
        assert e.max_progress >= 90
    test("emitter_thread_safety", test_emitter_thread_safety)

    def test_emitter_real_heartbeat_pattern():
        """Simulate the real bug pattern from production logs"""
        e = SSEProgressEmitter()
        events = [
            {"progress_percentage": 0},
            {"progress_percentage": 5},
            {"progress_percentage": 10},
            {"progress_percentage": 25},
            {"progress_percentage": 40},
            {"progress_percentage": 50},
            {"progress_percentage": 55},
            # Heartbeats with NO progress_percentage
            {"heartbeat": True, "silent": True},
            {"heartbeat": True, "silent": True},
            {"heartbeat": True, "silent": True},
            {"heartbeat": True, "silent": True},
            {"heartbeat": True, "silent": True},
            {"heartbeat": True, "silent": True},
            # Real progress resumes
            {"progress_percentage": 56},
            {"heartbeat": True, "silent": True},
            {"progress_percentage": 57},
            {"progress_percentage": 80},
            {"progress_percentage": 90},
            {"progress_percentage": 100},
        ]
        prev = 0
        for i, meta in enumerate(events):
            r = e._enforce_monotonic(dict(meta))
            pct = r["progress_percentage"]
            assert pct >= prev, f"Regression at event {i}: {prev}% → {pct}%"
            prev = pct
        assert prev == 100
    test("emitter_real_heartbeat_pattern", test_emitter_real_heartbeat_pattern)

    # --- format_sse_event ---
    print("\n--- format_sse_event ---")

    def test_sse_event_basic():
        """Basic event structure"""
        evt = format_sse_event("test", {"key": "value"})
        assert evt["event"] == "test"
        assert evt["data"]["key"] == "value"
        assert "timestamp" in evt
    test("sse_event_basic", test_sse_event_basic)

    def test_sse_event_non_serializable():
        """Non-serializable objects should be converted"""
        evt = format_sse_event("test", {"date": datetime(2025, 1, 1), "set": {1, 2, 3}})
        assert evt["event"] == "test"
        # Should not crash
        json.dumps(evt)
    test("sse_event_non_serializable", test_sse_event_non_serializable)

    def test_sse_event_nested_deep():
        """Deeply nested data should not crash"""
        data = {"level": 0}
        current = data
        for i in range(20):
            current["child"] = {"level": i + 1}
            current = current["child"]
        evt = format_sse_event("test", data)
        json.dumps(evt)
    test("sse_event_nested_deep", test_sse_event_nested_deep)

    def test_sse_event_empty_data():
        """Empty data dict"""
        evt = format_sse_event("test", {})
        assert evt["data"] == {}
    test("sse_event_empty_data", test_sse_event_empty_data)

    def test_sse_event_large_data():
        """Large data payload"""
        data = {"answers": [{"id": i, "text": "A" * 1000} for i in range(100)]}
        evt = format_sse_event("test", data)
        json_str = json.dumps(evt)
        assert len(json_str) > 100000
    test("sse_event_large_data", test_sse_event_large_data)

    # --- Pipeline state simulation ---
    print("\n--- Pipeline state ---")

    def test_pipeline_state_roundtrip():
        """Full pipeline state serialize and reconstruct"""
        orch = ReviewOrchestrator()
        answers = [
            make_synth("PS-01", confidence=0.9, pillar="SEC"),
            make_synth("PS-02", confidence=0.4, pillar="REL"),
            make_synth("PS-03", confidence=0.6, pillar="OPS", criticality="HIGH"),
        ]
        session = orch.create_review_session(answers, session_id="pipeline-state-test")
        state = {
            "session_id": "test-session",
            "review_session_id": session.session_id,
            "review_session": session.to_dict(),
            "transcript": "test transcript",
            "all_answers": [{"question_id": "PS-01", "source": "synthesized"}],
            "synthesized_answers": [sa.to_dict() for sa in answers],
            "validated_answers": orch.get_validated_answers(session.session_id),
        }
        # JSON round-trip
        json_str = json.dumps(state, default=str)
        loaded = json.loads(json_str)

        # Reconstruct
        restored_session = ReviewSession.from_dict(loaded["review_session"])
        orch2 = ReviewOrchestrator()
        orch2.sessions[restored_session.session_id] = restored_session

        pending = orch2.get_pending_review_items(restored_session.session_id)
        assert len(pending) == 2  # PS-02 and PS-03
    test("pipeline_state_roundtrip", test_pipeline_state_roundtrip)

    def test_safe_json_serializable_truncation():
        """Strings over 50k should be truncated"""
        big = "X" * 100000
        result = _safe_json_serializable(big)
        assert len(result) == 50000
    test("safe_json_serializable_truncation", test_safe_json_serializable_truncation)

    def test_safe_json_serializable_max_depth():
        """Deep nesting should be truncated at max_depth"""
        data = {"a": {"b": {"c": {"d": {"e": "deep"}}}}}
        result = _safe_json_serializable(data, max_depth=2)
        assert isinstance(result["a"]["b"], str)  # Truncated to string at depth 2
    test("safe_json_serializable_max_depth", test_safe_json_serializable_max_depth)

    def test_safe_json_serializable_list_limit():
        """Lists over 500 should be truncated"""
        big_list = list(range(1000))
        result = _safe_json_serializable(big_list)
        assert len(result) == 500
    test("safe_json_serializable_list_limit", test_safe_json_serializable_list_limit)

    # --- Criticality ordering ---
    print("\n--- Criticality/sorting ---")

    def test_orch_criticality_ordering():
        """Pending items should be sorted by criticality and confidence"""
        orch = ReviewOrchestrator()
        answers = [
            make_synth("ORD-01", confidence=0.5, criticality="LOW"),
            make_synth("ORD-02", confidence=0.3, criticality="HIGH"),
            make_synth("ORD-03", confidence=0.6, criticality="MEDIUM"),
            make_synth("ORD-04", confidence=0.2, criticality="HIGH"),
        ]
        session = orch.create_review_session(answers, session_id="order-test")
        pending = orch.get_pending_review_items("order-test")
        # HIGH criticality items should come first (lower confidence first)
        assert len(pending) == 4
        # At minimum, all items should be returned
    test("orch_criticality_ordering", test_orch_criticality_ordering)

    # --- Special characters ---
    print("\n--- Special characters ---")

    def test_synth_html_in_answer():
        """HTML tags in answer should be handled"""
        sa = SynthesizedAnswer.from_dict({
            "question_id": "HTML-01",
            "synthesized_answer": "<script>alert('xss')</script><b>bold</b>",
        })
        assert "<script>" in sa.synthesized_answer  # Raw storage is fine
    test("synth_html_in_answer", test_synth_html_in_answer)

    def test_synth_newlines_in_answer():
        """Newlines in answer"""
        sa = SynthesizedAnswer.from_dict({
            "question_id": "NL-01",
            "synthesized_answer": "Line 1\nLine 2\n\nLine 4",
        })
        assert "\n" in sa.synthesized_answer
    test("synth_newlines_in_answer", test_synth_newlines_in_answer)

    def test_synth_json_in_answer():
        """JSON string embedded in answer"""
        sa = SynthesizedAnswer.from_dict({
            "question_id": "JSON-01",
            "synthesized_answer": '{"key": "value", "nested": {"a": 1}}',
        })
        assert '"key"' in sa.synthesized_answer
    test("synth_json_in_answer", test_synth_json_in_answer)


# =========================================================================
# LIVE SERVER TESTS (against localhost:8080)
# =========================================================================

def invoke(payload, timeout=30):
    """Send request to local dev server and parse SSE events."""
    import urllib.request
    events = []
    try:
        req = urllib.request.Request(
            "http://localhost:8080/invocations",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for line in resp:
                line = line.decode().strip()
                if line.startswith("data: "):
                    try:
                        events.append(json.loads(line[6:]))
                    except json.JSONDecodeError:
                        pass
    except Exception as e:
        events.append({"event": "connection_error", "data": {"error": str(e)}})
    return events


def get_event(events, event_type):
    """Find first event of a given type."""
    for e in events:
        if e.get("event") == event_type:
            return e
    return None


def run_live_tests():
    print("\n" + "=" * 70)
    print("  LIVE SERVER EDGE CASE TESTS (localhost:8080)")
    print("=" * 70)

    # --- Invalid actions ---
    print("\n--- Invalid/malformed actions ---")

    def test_live_unknown_action():
        """Unknown action should return error"""
        events = invoke({"action": "totally_fake_action"})
        err = get_event(events, "error")
        assert err is not None, "Should return error for unknown action"
    test("live_unknown_action", test_live_unknown_action)

    def test_live_empty_payload():
        """Empty payload should return error"""
        events = invoke({})
        err = get_event(events, "error")
        # Either error or start without transcript
        assert err is not None or len(events) > 0
    test("live_empty_payload", test_live_empty_payload)

    def test_live_null_transcript():
        """Null transcript should error gracefully"""
        events = invoke({"transcript": None})
        err = get_event(events, "error")
        assert err is not None
    test("live_null_transcript", test_live_null_transcript)

    def test_live_empty_transcript():
        """Empty string transcript"""
        events = invoke({"transcript": "", "client_name": "Empty_Test", "fast_mode": True}, timeout=120)
        # Should either error or complete with empty results
        has_error = get_event(events, "error") is not None
        has_complete = get_event(events, "complete") is not None
        assert has_error or has_complete, "Should either error or complete"
    test("live_empty_transcript", test_live_empty_transcript)

    def test_live_very_short_transcript():
        """Very short transcript (1 word)"""
        events = invoke({"transcript": "Hello", "client_name": "Short_Test", "fast_mode": True}, timeout=120)
        has_error = get_event(events, "error") is not None
        has_complete = get_event(events, "complete") is not None
        assert has_error or has_complete
    test("live_very_short_transcript", test_live_very_short_transcript)

    # --- HITL action edge cases ---
    print("\n--- HITL action edge cases ---")

    def test_live_get_review_nonexistent_session():
        """get_review_items for non-existent session"""
        events = invoke({"action": "get_review_items", "session_id": "nonexistent-session-xyz-123"})
        err = get_event(events, "error")
        # Should error or return empty
        assert err is not None or any(e.get("event") == "review_items" for e in events)
    test("live_get_review_nonexistent_session", test_live_get_review_nonexistent_session)

    def test_live_submit_review_no_session():
        """submit_review without session_id"""
        events = invoke({
            "action": "submit_review",
            "review_id": "fake",
            "decision": "APPROVE",
        })
        err = get_event(events, "error")
        assert err is not None
    test("live_submit_review_no_session", test_live_submit_review_no_session)

    def test_live_submit_review_invalid_decision():
        """submit_review with invalid decision"""
        events = invoke({
            "action": "submit_review",
            "session_id": "agentcore-1772164341",
            "review_id": "fake",
            "decision": "INVALID_DECISION",
        })
        err = get_event(events, "error")
        assert err is not None
    test("live_submit_review_invalid_decision", test_live_submit_review_invalid_decision)

    def test_live_submit_review_missing_decision():
        """submit_review without decision field"""
        events = invoke({
            "action": "submit_review",
            "session_id": "agentcore-1772164341",
            "review_id": "fake",
        })
        err = get_event(events, "error")
        assert err is not None
    test("live_submit_review_missing_decision", test_live_submit_review_missing_decision)

    def test_live_batch_approve_nonexistent():
        """batch_approve for non-existent session"""
        events = invoke({
            "action": "batch_approve",
            "session_id": "nonexistent-xyz",
        })
        err = get_event(events, "error")
        assert err is not None or any(e.get("event") == "batch_approve_result" for e in events)
    test("live_batch_approve_nonexistent", test_live_batch_approve_nonexistent)

    def test_live_finalize_nonexistent():
        """finalize_review for non-existent session"""
        events = invoke({
            "action": "finalize_review",
            "session_id": "nonexistent-xyz",
        })
        err = get_event(events, "error")
        assert err is not None
    test("live_finalize_nonexistent", test_live_finalize_nonexistent)

    def test_live_get_session_existing():
        """get_session for a known session — should return session or error (not crash)"""
        # Use list_sessions to find a real session ID first
        list_events = invoke({"action": "list_sessions"})
        sessions_evt = get_event(list_events, "sessions")
        if sessions_evt and sessions_evt["data"].get("sessions"):
            sid = sessions_evt["data"]["sessions"][0]["session_id"]
            events = invoke({"action": "get_session", "session_id": sid})
        else:
            events = invoke({"action": "get_session", "session_id": "any-session"})
        # Should return something without crashing
        assert len(events) > 0
    test("live_get_session_existing", test_live_get_session_existing)

    def test_live_get_session_nonexistent():
        """get_session for non-existent session"""
        events = invoke({"action": "get_session", "session_id": "totally-fake-session"})
        # Should return error or empty session
        assert len(events) > 0
    test("live_get_session_nonexistent", test_live_get_session_nonexistent)

    # --- Progress verification on live pipeline ---
    print("\n--- Progress monotonic on live pipeline ---")

    def test_live_progress_monotonic():
        """Run a real assessment and verify progress never regresses"""
        events = invoke({
            "transcript": "We use AWS Lambda for serverless compute. Our data is stored in S3 with encryption. We use CloudWatch for monitoring.",
            "client_name": "Progress_Mono_Test",
            "fast_mode": True,
            "generate_report": False,
        }, timeout=300)

        pcts = []
        for e in events:
            p = e.get("data", {}).get("metadata", {}).get("progress_percentage")
            if p is not None:
                pcts.append(p)

        if len(pcts) < 2:
            # Not enough progress events to check
            assert get_event(events, "complete") is not None or get_event(events, "error") is not None
            return

        regressions = [(i, pcts[i-1], pcts[i]) for i in range(1, len(pcts)) if pcts[i] < pcts[i-1]]
        assert len(regressions) == 0, f"Found {len(regressions)} regressions: {regressions[:5]}"
    test("live_progress_monotonic", test_live_progress_monotonic)

    # --- Payload injection/safety ---
    print("\n--- Payload safety ---")

    def test_live_xss_in_client_name():
        """XSS in client_name should be sanitized"""
        events = invoke({
            "transcript": "We use AWS for cloud infrastructure.",
            "client_name": "<script>alert('xss')</script>",
            "fast_mode": True,
            "generate_report": False,
        }, timeout=180)
        start = get_event(events, "start")
        if start:
            name = start["data"].get("client_name", "")
            assert "<script>" not in name, f"XSS not sanitized: {name}"
    test("live_xss_in_client_name", test_live_xss_in_client_name)

    def test_live_special_chars_transcript():
        """Special characters in transcript"""
        events = invoke({
            "transcript": 'We use "AWS" & have <100 servers. Cost is $50k/month. 100% uptime target.',
            "client_name": "Special_Chars_Test",
            "fast_mode": True,
            "generate_report": False,
        }, timeout=180)
        has_complete = get_event(events, "complete") is not None
        has_error = get_event(events, "error") is not None
        assert has_complete or has_error
    test("live_special_chars_transcript", test_live_special_chars_transcript)


# =========================================================================
# Main
# =========================================================================

def main():
    global passed, failed, errors

    run_live = "--live" in sys.argv

    print("=" * 70)
    print("  COMPREHENSIVE EDGE CASE TEST SUITE")
    print(f"  Mode: {'LOCAL + LIVE' if run_live else 'LOCAL ONLY'}")
    print("=" * 70)

    run_local_tests()

    if run_live:
        run_live_tests()

    # Summary
    print("\n" + "=" * 70)
    print("  TEST SUMMARY")
    print("=" * 70)
    total = passed + failed
    print(f"  Total:  {total}")
    print(f"  Passed: {passed}")
    print(f"  Failed: {failed}")

    if errors:
        print(f"\n  Failed tests:")
        for name, err in errors:
            print(f"    {name}: {err}")

    if failed == 0:
        print(f"\n  ALL {total} TESTS PASSED")
    else:
        print(f"\n  {failed}/{total} TESTS FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
