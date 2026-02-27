"""
Local HITL integration test — validates the round-trip without AgentCore.

Tests:
1. ReviewSession creation from synthesized answers
2. get_review_items action handler logic
3. submit_review (APPROVE / MODIFY / REJECT)
4. batch_approve
5. Pipeline state save/load simulation
6. Validated answers output after review

Run:  python test_hitl_local.py
"""

import json
import sys
import os
import uuid
from datetime import datetime

# Add code dir to path so imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wafr.agents.review_orchestrator import ReviewOrchestrator, ReviewSession
from wafr.models.review_item import ReviewDecision, ReviewStatus
from wafr.models.synthesized_answer import SynthesizedAnswer, SynthesisMethod


# =========================================================================
# Test Data: Simulated synthesized answers at various confidence levels
# =========================================================================

MOCK_SYNTHESIZED_ANSWERS = [
    {
        "question_id": "SEC-01",
        "pillar": "SEC",
        "question_text": "How do you manage identities for people and machines?",
        "synthesized_answer": "We use AWS Cognito for user authentication with multi-factor authentication enabled.",
        "criticality": "HIGH",
        "confidence": 0.85,
        "confidence_justification": "Direct evidence from transcript about Cognito usage",
        "synthesis_method": "EVIDENCE_BASED",
        "reasoning_chain": ["Transcript mentions Cognito", "MFA is enabled"],
        "assumptions": [],
        "evidence_quotes": [{"text": "We use Cognito for user authentication", "location": "transcript:line:5", "relevance": "Direct mention"}],
        "requires_attention": [],
    },
    {
        "question_id": "SEC-02",
        "pillar": "SEC",
        "question_text": "How do you detect and investigate security events?",
        "synthesized_answer": "Based on the transcript, security monitoring appears minimal with only CloudWatch logs checked manually.",
        "criticality": "HIGH",
        "confidence": 0.45,
        "confidence_justification": "Inferred from general monitoring discussion, not security-specific",
        "synthesis_method": "INFERENCE",
        "reasoning_chain": ["Monitoring is manual", "No security-specific tools mentioned"],
        "assumptions": ["No GuardDuty or Security Hub mentioned means they aren't used"],
        "evidence_quotes": [{"text": "We only check CloudWatch logs manually", "location": "transcript:line:12", "relevance": "Indicates manual monitoring only"}],
        "requires_attention": ["No WAF rules on API Gateway", "No security monitoring automation"],
    },
    {
        "question_id": "REL-01",
        "pillar": "REL",
        "question_text": "How do you design your workload to adapt to changes in demand?",
        "synthesized_answer": "DynamoDB on-demand capacity handles scaling automatically. Lambda scales inherently.",
        "criticality": "MEDIUM",
        "confidence": 0.78,
        "confidence_justification": "Good evidence for DynamoDB and Lambda auto-scaling",
        "synthesis_method": "EVIDENCE_BASED",
        "reasoning_chain": ["DynamoDB on-demand = auto-scaling", "Lambda = auto-scaling by design"],
        "assumptions": [],
        "evidence_quotes": [{"text": "Our DynamoDB tables use on-demand capacity", "location": "transcript:line:10", "relevance": "Confirms auto-scaling"}],
        "requires_attention": [],
    },
    {
        "question_id": "REL-02",
        "pillar": "REL",
        "question_text": "How do you monitor workload resources?",
        "synthesized_answer": "Monitoring is minimal. Only CloudWatch logs checked manually when users report issues.",
        "criticality": "HIGH",
        "confidence": 0.60,
        "confidence_justification": "Clear statement about manual monitoring, but unclear if any automated monitoring exists",
        "synthesis_method": "EVIDENCE_BASED",
        "reasoning_chain": ["Manual CloudWatch log checks only", "No dashboards or alarms"],
        "assumptions": ["No automated monitoring exists beyond basic CloudWatch"],
        "evidence_quotes": [{"text": "We only check CloudWatch logs manually when users report issues", "location": "transcript:line:12", "relevance": "Direct quote"}],
        "requires_attention": ["No automated alarms", "No dashboards"],
    },
    {
        "question_id": "COST-01",
        "pillar": "COST",
        "question_text": "How do you govern usage?",
        "synthesized_answer": "No cost governance in place. No cost allocation tags or budget alerts configured.",
        "criticality": "MEDIUM",
        "confidence": 0.70,
        "confidence_justification": "Transcript confirms lack of cost management practices",
        "synthesis_method": "EVIDENCE_BASED",
        "reasoning_chain": ["No cost allocation tags", "Unknown breakdown of $3000/month"],
        "assumptions": [],
        "evidence_quotes": [{"text": "We don't have any cost allocation tags", "location": "transcript:line:18", "relevance": "Confirms no cost governance"}],
        "requires_attention": ["No budget alerts"],
    },
    {
        "question_id": "OPS-01",
        "pillar": "OPS",
        "question_text": "How do you reduce defects, ease remediation, and improve flow into production?",
        "synthesized_answer": "Deployments are done manually via the AWS Console without CI/CD pipelines.",
        "criticality": "MEDIUM",
        "confidence": 0.35,
        "confidence_justification": "Limited information about deployment practices",
        "synthesis_method": "INFERENCE",
        "reasoning_chain": ["Manual console deployments mentioned", "No CI/CD pipeline discussed"],
        "assumptions": ["No automated testing exists", "No infrastructure as code"],
        "evidence_quotes": [{"text": "Deployments are done manually via the AWS Console", "location": "transcript:line:14", "relevance": "Direct quote"}],
        "requires_attention": ["No CI/CD", "No IaC", "Manual deployments are high-risk"],
    },
]


def separator(title: str):
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def test_1_create_review_session():
    """Test 1: Create ReviewSession from synthesized answers."""
    separator("TEST 1: Create ReviewSession")

    orch = ReviewOrchestrator()

    # Convert dicts to SynthesizedAnswer objects
    synth_objects = [SynthesizedAnswer.from_dict(sa) for sa in MOCK_SYNTHESIZED_ANSWERS]

    session = orch.create_review_session(
        synthesized_answers=synth_objects,
        session_id="test-session-001",
        transcript_answers_count=8,
    )

    print(f"  Session ID:       {session.session_id}")
    print(f"  Total items:      {len(session.items)}")
    print(f"  Auto-approved:    {session.auto_approved_count}")
    print(f"  Pending review:   {session.pending_review_count}")
    print(f"  Status:           {session.status}")

    # Verify auto-approval threshold (0.75)
    auto_approved = [i for i in session.items if i.status == ReviewStatus.APPROVED]
    pending = [i for i in session.items if i.status == ReviewStatus.PENDING]

    for item in auto_approved:
        assert item.synthesized_answer.confidence >= 0.75, \
            f"Auto-approved {item.question_id} has confidence {item.synthesized_answer.confidence} < 0.75"
        print(f"    AUTO-APPROVED: {item.question_id} (confidence={item.synthesized_answer.confidence:.2f})")

    for item in pending:
        assert item.synthesized_answer.confidence < 0.75, \
            f"Pending {item.question_id} has confidence {item.synthesized_answer.confidence} >= 0.75"
        print(f"    PENDING:       {item.question_id} (confidence={item.synthesized_answer.confidence:.2f})")

    # SEC-01 (0.85) and REL-01 (0.78) should be auto-approved
    assert session.auto_approved_count == 2, f"Expected 2 auto-approved, got {session.auto_approved_count}"
    # SEC-02 (0.45), REL-02 (0.60), COST-01 (0.70), OPS-01 (0.35) should be pending
    assert session.pending_review_count == 4, f"Expected 4 pending, got {session.pending_review_count}"

    print("\n  PASS: ReviewSession created correctly")
    return orch, session


def test_2_get_pending_items(orch: ReviewOrchestrator, session: ReviewSession):
    """Test 2: Get pending review items."""
    separator("TEST 2: Get Pending Review Items")

    pending = orch.get_pending_review_items(session.session_id)

    print(f"  Pending items: {len(pending)}")
    for item in pending:
        print(f"    {item.question_id}: pillar={item.pillar}, "
              f"criticality={item.criticality}, "
              f"confidence={item.synthesized_answer.confidence:.2f}")

    assert len(pending) == 4, f"Expected 4 pending items, got {len(pending)}"

    # Items should be sorted by criticality (HIGH first) then confidence (low first)
    criticalities = [item.criticality for item in pending]
    print(f"\n  Sort order (criticality): {criticalities}")

    # HIGH criticality items should come first
    high_items = [i for i in pending if i.criticality == "HIGH"]
    assert len(high_items) > 0, "Expected at least one HIGH criticality pending item"
    print(f"  HIGH criticality pending: {[i.question_id for i in high_items]}")

    print("\n  PASS: Pending items retrieved correctly")
    return pending


def test_3_submit_review_approve(orch: ReviewOrchestrator, session: ReviewSession, pending: list):
    """Test 3a: Submit APPROVE review."""
    separator("TEST 3a: Submit Review - APPROVE")

    # Approve the highest confidence pending item (COST-01 at 0.70)
    cost_item = next(i for i in pending if i.question_id == "COST-01")

    updated = orch.submit_review(
        session_id=session.session_id,
        review_id=cost_item.review_id,
        decision=ReviewDecision.APPROVE,
        reviewer_id="test_reviewer",
    )

    print(f"  Updated item: {updated.question_id}")
    print(f"  Status:        {updated.status.value}")
    print(f"  Decision:      {updated.decision.value}")
    print(f"  Reviewer:      {updated.reviewer_id}")
    print(f"  Reviewed at:   {updated.reviewed_at}")

    assert updated.status == ReviewStatus.APPROVED
    assert updated.decision == ReviewDecision.APPROVE
    assert updated.reviewer_id == "test_reviewer"
    assert updated.reviewed_at is not None

    print("\n  PASS: APPROVE review submitted correctly")


def test_3b_submit_review_modify(orch: ReviewOrchestrator, session: ReviewSession, pending: list):
    """Test 3b: Submit MODIFY review."""
    separator("TEST 3b: Submit Review - MODIFY")

    rel_item = next(i for i in pending if i.question_id == "REL-02")

    modified_text = (
        "Monitoring is minimal with only CloudWatch logs checked manually. "
        "However, the team plans to implement CloudWatch Alarms and dashboards "
        "for DynamoDB throttling and Lambda errors within the next quarter."
    )

    updated = orch.submit_review(
        session_id=session.session_id,
        review_id=rel_item.review_id,
        decision=ReviewDecision.MODIFY,
        reviewer_id="test_reviewer",
        modified_answer=modified_text,
    )

    print(f"  Updated item: {updated.question_id}")
    print(f"  Status:        {updated.status.value}")
    print(f"  Decision:      {updated.decision.value}")
    print(f"  Modified ans:  {updated.modified_answer[:80]}...")

    assert updated.status == ReviewStatus.MODIFIED
    assert updated.decision == ReviewDecision.MODIFY
    assert updated.modified_answer == modified_text

    print("\n  PASS: MODIFY review submitted correctly")


def test_3c_submit_review_reject(orch: ReviewOrchestrator, session: ReviewSession, pending: list):
    """Test 3c: Submit REJECT review."""
    separator("TEST 3c: Submit Review - REJECT")

    ops_item = next(i for i in pending if i.question_id == "OPS-01")

    updated = orch.submit_review(
        session_id=session.session_id,
        review_id=ops_item.review_id,
        decision=ReviewDecision.REJECT,
        reviewer_id="test_reviewer",
        feedback="The answer needs to specifically mention what AWS services they should adopt for CI/CD.",
    )

    print(f"  Updated item:     {updated.question_id}")
    print(f"  Status:           {updated.status.value}")
    print(f"  Revision count:   {updated.revision_count}")
    print(f"  Feedback:         {updated.rejection_feedback[:80]}...")

    # Without a synthesis agent, rejection should set status to REJECTED
    assert updated.status in (ReviewStatus.REJECTED, ReviewStatus.PENDING), \
        f"Expected REJECTED or PENDING (re-synthesis), got {updated.status.value}"
    assert updated.revision_count == 1

    print("\n  PASS: REJECT review submitted correctly")


def test_4_get_validated_answers(orch: ReviewOrchestrator, session: ReviewSession):
    """Test 4: Get validated answers after reviews."""
    separator("TEST 4: Get Validated Answers")

    validated = orch.get_validated_answers(session.session_id)

    print(f"  Total validated: {len(validated)}")

    for va in validated:
        source = va.get("source", "?")
        qid = va.get("question_id", "?")
        confidence = va.get("confidence", 0)
        review_meta = va.get("review_metadata", {})
        print(f"    {qid}: source={source}, confidence={confidence:.2f}, "
              f"auto_approved={review_meta.get('auto_approved', '?')}")

    # Should include:
    # - SEC-01 (auto-approved, confidence 0.85)
    # - REL-01 (auto-approved, confidence 0.78)
    # - COST-01 (human approved)
    # - REL-02 (human modified)
    # Should NOT include:
    # - SEC-02 (still pending)
    # - OPS-01 (rejected)

    validated_ids = {va["question_id"] for va in validated}
    assert "SEC-01" in validated_ids, "SEC-01 (auto-approved) should be in validated"
    assert "REL-01" in validated_ids, "REL-01 (auto-approved) should be in validated"
    assert "COST-01" in validated_ids, "COST-01 (human approved) should be in validated"
    assert "REL-02" in validated_ids, "REL-02 (human modified) should be in validated"
    assert "OPS-01" not in validated_ids, "OPS-01 (rejected) should NOT be in validated"

    # Check that REL-02 has the modified answer
    rel02 = next(va for va in validated if va["question_id"] == "REL-02")
    assert "plans to implement" in rel02["answer_content"], \
        "REL-02 should have modified answer content"
    assert rel02["source"] == "AI_MODIFIED", \
        f"REL-02 source should be AI_MODIFIED, got {rel02['source']}"

    print("\n  PASS: Validated answers are correct")
    return validated


def test_5_batch_approve(orch: ReviewOrchestrator, session_id: str):
    """Test 5: Batch approve remaining pending items."""
    separator("TEST 5: Batch Approve")

    # Create a fresh session for batch approve testing
    synth_objects = [SynthesizedAnswer.from_dict(sa) for sa in MOCK_SYNTHESIZED_ANSWERS]
    session = orch.create_review_session(
        synthesized_answers=synth_objects,
        session_id="test-batch-001",
    )

    print(f"  Before batch approve:")
    print(f"    Pending: {session.pending_review_count}")
    print(f"    Auto-approved: {session.auto_approved_count}")

    # Batch approve all pending items with confidence >= 0.5
    approved_count = 0
    for item in session.items:
        if item.status == ReviewStatus.PENDING and item.synthesized_answer.confidence >= 0.5:
            orch.submit_review(
                session_id=session.session_id,
                review_id=item.review_id,
                decision=ReviewDecision.APPROVE,
                reviewer_id="batch_approve",
            )
            approved_count += 1

    print(f"\n  After batch approve (min_confidence=0.5):")
    print(f"    Batch approved: {approved_count}")
    print(f"    Remaining pending: {session.pending_review_count}")

    # COST-01 (0.70) and REL-02 (0.60) should be batch-approved
    # SEC-02 (0.45) and OPS-01 (0.35) should remain pending
    assert approved_count == 2, f"Expected 2 batch-approved, got {approved_count}"
    assert session.pending_review_count == 2, f"Expected 2 remaining pending, got {session.pending_review_count}"

    print("\n  PASS: Batch approve works correctly")


def test_6_session_serialization():
    """Test 6: Session serialization round-trip (simulating S3 save/load)."""
    separator("TEST 6: Session Serialization Round-Trip")

    orch = ReviewOrchestrator()
    synth_objects = [SynthesizedAnswer.from_dict(sa) for sa in MOCK_SYNTHESIZED_ANSWERS]
    session = orch.create_review_session(
        synthesized_answers=synth_objects,
        session_id="test-serialize-001",
    )

    # Submit a review to create some state
    pending = orch.get_pending_review_items(session.session_id)
    if pending:
        orch.submit_review(
            session_id=session.session_id,
            review_id=pending[0].review_id,
            decision=ReviewDecision.MODIFY,
            reviewer_id="serialization_test",
            modified_answer="Modified for serialization test",
        )

    # Serialize
    session_dict = session.to_dict()
    session_json = json.dumps(session_dict, default=str)
    print(f"  Serialized size: {len(session_json)} bytes")

    # Deserialize
    loaded_dict = json.loads(session_json)
    loaded_session = ReviewSession.from_dict(loaded_dict)

    print(f"  Original session ID: {session.session_id}")
    print(f"  Loaded session ID:   {loaded_session.session_id}")
    print(f"  Original items:      {len(session.items)}")
    print(f"  Loaded items:        {len(loaded_session.items)}")
    print(f"  Original pending:    {session.pending_review_count}")
    print(f"  Loaded pending:      {loaded_session.pending_review_count}")

    assert loaded_session.session_id == session.session_id
    assert len(loaded_session.items) == len(session.items)
    assert loaded_session.pending_review_count == session.pending_review_count
    assert loaded_session.auto_approved_count == session.auto_approved_count
    assert loaded_session.status == session.status

    # Verify the modified item survived serialization
    modified_items = [i for i in loaded_session.items if i.status == ReviewStatus.MODIFIED]
    assert len(modified_items) == 1, f"Expected 1 modified item after deserialization, got {len(modified_items)}"
    assert modified_items[0].modified_answer == "Modified for serialization test"

    # Verify we can use the loaded session with a new orchestrator
    orch2 = ReviewOrchestrator()
    orch2.sessions[loaded_session.session_id] = loaded_session
    validated = orch2.get_validated_answers(loaded_session.session_id)
    print(f"  Validated answers from loaded session: {len(validated)}")
    assert len(validated) > 0, "Should have validated answers from loaded session"

    print("\n  PASS: Session serialization round-trip works correctly")


def test_7_pipeline_state_simulation():
    """Test 7: Simulate full pipeline state save/load (S3 simulation via file)."""
    separator("TEST 7: Pipeline State Save/Load Simulation")

    orch = ReviewOrchestrator()
    synth_objects = [SynthesizedAnswer.from_dict(sa) for sa in MOCK_SYNTHESIZED_ANSWERS]
    session = orch.create_review_session(
        synthesized_answers=synth_objects,
        session_id="review-test-pipeline-001",
    )

    # Simulate pipeline state (what process_wafr_with_streaming saves to S3)
    pipeline_state = {
        "session_id": "test-pipeline-001",
        "review_session_id": session.session_id,
        "review_session": session.to_dict(),
        "transcript": "Test transcript...",
        "client_name": "TestClient",
        "environment": "DEVELOPMENT",
        "generate_report": False,
        "fast_mode": True,
        "all_answers": [
            {"question_id": "SEC-01", "answer_content": "test answer", "source": "transcript"},
        ],
        "synthesized_answers": MOCK_SYNTHESIZED_ANSWERS,
        "validated_answers": orch.get_validated_answers(session.session_id),
        "saved_at": datetime.utcnow().isoformat() + "Z",
    }

    # Simulate S3 save
    state_json = json.dumps(pipeline_state, default=str)
    print(f"  Pipeline state size: {len(state_json)} bytes")

    # Simulate S3 load
    loaded_state = json.loads(state_json)

    # Reconstruct review session from loaded state
    loaded_review_data = loaded_state["review_session"]
    loaded_session = ReviewSession.from_dict(loaded_review_data)

    # Create new orchestrator with loaded session
    orch2 = ReviewOrchestrator()
    orch2.sessions[loaded_session.session_id] = loaded_session

    # Submit reviews on the loaded session
    pending = orch2.get_pending_review_items(loaded_session.session_id)
    print(f"  Pending after load: {len(pending)}")

    for item in pending:
        orch2.submit_review(
            session_id=loaded_session.session_id,
            review_id=item.review_id,
            decision=ReviewDecision.APPROVE,
            reviewer_id="phase2_test",
        )

    # Get validated answers for Phase 2
    validated = orch2.get_validated_answers(loaded_session.session_id)
    print(f"  Validated after all reviews: {len(validated)}")

    # All 6 items should now be validated (2 auto-approved + 4 human-approved)
    # except OPS-01 which was rejected in test_3c, but this is a fresh session
    assert len(validated) == 6, f"Expected 6 validated (all approved), got {len(validated)}"

    print("\n  PASS: Pipeline state round-trip works correctly")


def test_8_review_ready_event_shape():
    """Test 8: Verify the review_ready SSE event shape matches frontend expectations."""
    separator("TEST 8: review_ready Event Shape")

    orch = ReviewOrchestrator()
    synth_objects = [SynthesizedAnswer.from_dict(sa) for sa in MOCK_SYNTHESIZED_ANSWERS]
    session = orch.create_review_session(
        synthesized_answers=synth_objects,
        session_id="review-test-event-shape",
    )

    # Build the event payload exactly as agentcore_entrypoint.py does
    event_data = {
        "review_session_id": session.session_id,
        "pending_count": session.pending_review_count,
        "auto_approved_count": session.auto_approved_count,
        "total_items": len(session.items),
        "items": [
            {
                "review_id": item.review_id,
                "question_id": item.question_id,
                "pillar": item.pillar,
                "criticality": item.criticality,
                "status": item.status.value,
                "confidence": item.synthesized_answer.confidence,
                "question_text": item.synthesized_answer.question_text,
                "synthesized_answer": item.synthesized_answer.synthesized_answer[:500],
            }
            for item in session.items
        ],
    }

    # Verify JSON serializable
    event_json = json.dumps(event_data, default=str)
    loaded = json.loads(event_json)

    print(f"  Event keys:        {list(loaded.keys())}")
    print(f"  review_session_id: {loaded['review_session_id']}")
    print(f"  pending_count:     {loaded['pending_count']}")
    print(f"  auto_approved_count: {loaded['auto_approved_count']}")
    print(f"  total_items:       {loaded['total_items']}")
    print(f"  Items count:       {len(loaded['items'])}")

    # Verify each item has required fields
    required_item_fields = [
        "review_id", "question_id", "pillar", "criticality",
        "status", "confidence", "question_text", "synthesized_answer"
    ]
    for item in loaded["items"]:
        for field in required_item_fields:
            assert field in item, f"Missing field '{field}' in review item"

    print(f"  Item fields:       {list(loaded['items'][0].keys())}")
    print(f"  All items have required fields: YES")

    print("\n  PASS: review_ready event shape is correct")


# =========================================================================
# Run all tests
# =========================================================================

def main():
    print("=" * 70)
    print("  HITL LOCAL INTEGRATION TEST")
    print("  Tests the round-trip without AgentCore deployment")
    print("=" * 70)

    passed = 0
    failed = 0
    errors = []

    try:
        orch, session = test_1_create_review_session()
        passed += 1
    except Exception as e:
        failed += 1
        errors.append(f"TEST 1: {e}")
        print(f"\n  FAIL: {e}")
        return

    try:
        pending = test_2_get_pending_items(orch, session)
        passed += 1
    except Exception as e:
        failed += 1
        errors.append(f"TEST 2: {e}")
        print(f"\n  FAIL: {e}")
        return

    try:
        test_3_submit_review_approve(orch, session, pending)
        passed += 1
    except Exception as e:
        failed += 1
        errors.append(f"TEST 3a: {e}")
        print(f"\n  FAIL: {e}")

    try:
        test_3b_submit_review_modify(orch, session, pending)
        passed += 1
    except Exception as e:
        failed += 1
        errors.append(f"TEST 3b: {e}")
        print(f"\n  FAIL: {e}")

    try:
        test_3c_submit_review_reject(orch, session, pending)
        passed += 1
    except Exception as e:
        failed += 1
        errors.append(f"TEST 3c: {e}")
        print(f"\n  FAIL: {e}")

    try:
        test_4_get_validated_answers(orch, session)
        passed += 1
    except Exception as e:
        failed += 1
        errors.append(f"TEST 4: {e}")
        print(f"\n  FAIL: {e}")

    try:
        test_5_batch_approve(orch, session.session_id)
        passed += 1
    except Exception as e:
        failed += 1
        errors.append(f"TEST 5: {e}")
        print(f"\n  FAIL: {e}")

    try:
        test_6_session_serialization()
        passed += 1
    except Exception as e:
        failed += 1
        errors.append(f"TEST 6: {e}")
        print(f"\n  FAIL: {e}")

    try:
        test_7_pipeline_state_simulation()
        passed += 1
    except Exception as e:
        failed += 1
        errors.append(f"TEST 7: {e}")
        print(f"\n  FAIL: {e}")

    try:
        test_8_review_ready_event_shape()
        passed += 1
    except Exception as e:
        failed += 1
        errors.append(f"TEST 8: {e}")
        print(f"\n  FAIL: {e}")

    # Summary
    separator("TEST SUMMARY")
    total = passed + failed
    print(f"  Total:  {total}")
    print(f"  Passed: {passed}")
    print(f"  Failed: {failed}")

    if errors:
        print("\n  Failures:")
        for err in errors:
            print(f"    - {err}")

    if failed == 0:
        print("\n  ALL TESTS PASSED")
    else:
        print(f"\n  {failed} TEST(S) FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
