"""
Test script to invoke WafrAgent v28 on AgentCore and verify
what HITL/gap/review data is actually sent to the frontend.

Uses fast_mode=True with a short transcript for speed.
"""

import boto3
import json
import time
import sys
import hashlib
import hmac
import urllib.parse
from datetime import datetime, timezone

AGENT_RUNTIME_ARN = "arn:aws:bedrock-agentcore:us-east-1:842387632939:runtime/WafrAgent-Dy2gxJCSy4"
REGION = "us-east-1"
QUALIFIER = "DEFAULT"

# Short but realistic transcript
TEST_TRANSCRIPT = """
We're building a serverless e-commerce application on AWS. We use Lambda functions for all our backend logic,
API Gateway for REST APIs, and DynamoDB for product catalog and order storage. We have around 30 Lambda functions.

For security, we use Cognito for user authentication. However, we haven't enabled encryption at rest on DynamoDB
and our S3 buckets with customer uploads are publicly accessible. We don't have any WAF rules on API Gateway.

For reliability, we don't have any retry logic in our Lambda functions. We have no dead letter queues configured.
Our DynamoDB tables use on-demand capacity but we haven't set up any alarms for throttling.

For monitoring, we only check CloudWatch logs manually when users report issues. We don't have dashboards,
alarms, or any automated incident response. Deployments are done manually via the AWS Console.

We process about 5000 orders per day and our system occasionally has 5xx errors during flash sales.
We estimate about 99% uptime but we don't actually measure it. Our RTO target is 4 hours and RPO is 1 hour
but we haven't tested disaster recovery. We use a single region deployment in us-east-1.

For cost, we haven't analyzed our Lambda costs. We're spending about $3000/month on AWS but don't know
the breakdown. We don't have any cost allocation tags.
"""

def invoke_agent():
    """Invoke agent and collect all SSE events."""
    session = boto3.Session(profile_name="cloud202", region_name=REGION)
    client = session.client("bedrock-agentcore")

    payload = {
        "transcript": TEST_TRANSCRIPT,
        "client_name": "HITL-DataTest",
        "environment": "DEVELOPMENT",
        "generate_report": False,  # Skip report for speed
        "fast_mode": True,         # Skip non-essential steps
    }

    print(f"[{datetime.now().strftime('%H:%M:%S')}] Invoking WafrAgent v28 (fast_mode=True, no report)...")
    print(f"  Transcript: {len(TEST_TRANSCRIPT)} chars")
    print(f"  Payload keys: {list(payload.keys())}")
    print()

    start = time.time()

    try:
        response = client.invoke_agent_runtime(
            agentRuntimeArn=AGENT_RUNTIME_ARN,
            qualifier=QUALIFIER,
            payload=json.dumps(payload),
        )
    except Exception as e:
        print(f"ERROR invoking agent: {e}")
        sys.exit(1)

    content_type = response.get("contentType", "")
    print(f"  Content-Type: {content_type}")
    print()

    events = []
    complete_event = None

    if "text/event-stream" in content_type:
        print("--- SSE EVENT STREAM ---")
        for line in response["response"].iter_lines(chunk_size=1):
            if not line:
                continue
            decoded = line.decode("utf-8")
            if decoded.startswith("data: "):
                raw = decoded[6:]
                try:
                    event = json.loads(raw)
                    events.append(event)
                    etype = event.get("event", "unknown")
                    data = event.get("data", {})

                    if etype == "progress":
                        step = data.get("step", "?")
                        msg = data.get("message", "")[:80]
                        pct = data.get("metadata", {}).get("progress_percentage", "?")
                        print(f"  [{pct}%] {step}: {msg}")

                    elif etype == "heartbeat":
                        print(f"  [heartbeat] elapsed={data.get('elapsed_seconds')}s")

                    elif etype == "complete":
                        complete_event = data
                        print(f"\n  [COMPLETE] Received complete event!")

                    elif etype == "error":
                        print(f"\n  [ERROR] {data.get('error')}")

                    else:
                        print(f"  [{etype}] {str(data)[:100]}")

                except json.JSONDecodeError:
                    print(f"  [raw] {raw[:120]}")
    else:
        # Non-streaming
        body = response["response"].read().decode("utf-8")
        try:
            complete_event = json.loads(body)
        except:
            print(f"Non-JSON response: {body[:500]}")
            sys.exit(1)

    elapsed = time.time() - start
    print(f"\n--- DONE in {elapsed:.1f}s | {len(events)} events ---\n")

    if not complete_event:
        print("NO COMPLETE EVENT RECEIVED!")
        print(f"Events received: {[e.get('event') for e in events]}")
        sys.exit(1)

    # =========================================================================
    # VERIFY ALL HITL/GAP/REVIEW DATA
    # =========================================================================
    print("=" * 70)
    print("HITL / GAP / REVIEW DATA VERIFICATION")
    print("=" * 70)

    checks = {
        # Top-level fields
        "session_id": None,
        "status": None,
        "progress_percentage": None,

        # Counts
        "gaps_count": None,
        "synthesized_count": None,
        "total_questions": None,
        "answered_questions": None,
        "insights_count": None,
        "total_gaps": None,
        "total_synthesized": None,

        # Scores
        "overall_score": None,
        "grade": None,
        "pillar_scores": None,
        "scores": None,

        # DETAILED DATA — the key HITL fields
        "gaps": None,
        "synthesized_answers": None,
        "review_needed": None,
        "review_queues": None,
        "all_answers": None,
        "scored_answers": None,
        "approved_answers": None,
        "clarification_needed": None,
        "confidence_summary": None,

        # Other detail
        "questions_by_pillar": None,
        "pillar_coverage": None,
        "insights": None,

        # WA Tool
        "workload_id": None,
        "console_url": None,
        "download_url": None,
    }

    print(f"\n{'Field':<30} {'Present?':<10} {'Type':<15} {'Value/Count'}")
    print("-" * 80)

    for field in checks:
        val = complete_event.get(field)
        present = val is not None
        vtype = type(val).__name__ if present else "-"

        if isinstance(val, list):
            display = f"{len(val)} items"
        elif isinstance(val, dict):
            display = f"{len(val)} keys"
        elif isinstance(val, (int, float)):
            display = str(val)
        elif isinstance(val, str):
            display = val[:40]
        elif val is None:
            display = "MISSING"
        else:
            display = str(val)[:40]

        status = "YES" if present else "NO"
        print(f"  {field:<28} {status:<10} {vtype:<15} {display}")

    # =========================================================================
    # DEEP DIVE: Gaps
    # =========================================================================
    gaps = complete_event.get("gaps", [])
    print(f"\n{'=' * 70}")
    print(f"GAPS DETAIL ({len(gaps)} items)")
    print(f"{'=' * 70}")
    if gaps:
        for i, g in enumerate(gaps[:5]):  # Show first 5
            print(f"\n  Gap #{i+1}:")
            print(f"    question_id:    {g.get('question_id', 'MISSING')}")
            print(f"    question_text:  {str(g.get('question_text', 'MISSING'))[:80]}")
            print(f"    pillar:         {g.get('pillar', 'MISSING')}")
            print(f"    criticality:    {g.get('criticality', 'MISSING')}")
            print(f"    priority_score: {g.get('priority_score', 'MISSING')}")
            print(f"    context_hint:   {str(g.get('context_hint', 'MISSING'))[:80]}")
            print(f"    status:         {g.get('status', 'MISSING')}")
        if len(gaps) > 5:
            print(f"\n  ... and {len(gaps) - 5} more gaps")
    else:
        print("  NO GAPS IN RESPONSE")

    # =========================================================================
    # DEEP DIVE: Synthesized Answers
    # =========================================================================
    synth = complete_event.get("synthesized_answers", [])
    print(f"\n{'=' * 70}")
    print(f"SYNTHESIZED ANSWERS DETAIL ({len(synth)} items)")
    print(f"{'=' * 70}")
    if synth:
        for i, s in enumerate(synth[:3]):  # Show first 3
            print(f"\n  Synthesized #{i+1}:")
            print(f"    question_id:    {s.get('question_id', 'MISSING')}")
            print(f"    question_text:  {str(s.get('question_text', 'MISSING'))[:80]}")
            print(f"    pillar:         {s.get('pillar', 'MISSING')}")
            print(f"    confidence:     {s.get('confidence', 'MISSING')}")
            print(f"    method:         {s.get('synthesis_method', s.get('method', 'MISSING'))}")
            answer = str(s.get('synthesized_answer', s.get('answer', 'MISSING')))
            print(f"    answer:         {answer[:100]}...")
            print(f"    assumptions:    {s.get('assumptions', [])[:2]}")
            print(f"    evidence:       {len(s.get('evidence_quotes', []))} quotes")
            print(f"    attention:      {s.get('requires_attention', [])[:2]}")
        if len(synth) > 3:
            print(f"\n  ... and {len(synth) - 3} more synthesized answers")
    else:
        print("  NO SYNTHESIZED ANSWERS IN RESPONSE")

    # =========================================================================
    # DEEP DIVE: Review Data
    # =========================================================================
    print(f"\n{'=' * 70}")
    print(f"REVIEW / HITL DATA")
    print(f"{'=' * 70}")

    review_needed = complete_event.get("review_needed", [])
    print(f"\n  review_needed: {len(review_needed)} items")
    for r in review_needed[:3]:
        print(f"    - {r.get('question_id', '?')}: confidence={r.get('confidence', '?')}, pillar={r.get('pillar', '?')}")

    review_queues = complete_event.get("review_queues", {})
    print(f"\n  review_queues: {list(review_queues.keys()) if review_queues else 'EMPTY'}")
    for queue_name, items in review_queues.items():
        count = len(items) if isinstance(items, list) else items
        print(f"    {queue_name}: {count}")

    approved = complete_event.get("approved_answers", [])
    print(f"\n  approved_answers: {len(approved)} items")

    clarification = complete_event.get("clarification_needed", [])
    print(f"  clarification_needed: {len(clarification)} items")

    confidence = complete_event.get("confidence_summary", {})
    print(f"\n  confidence_summary: {json.dumps(confidence, indent=4)[:300]}")

    all_answers = complete_event.get("all_answers", [])
    print(f"\n  all_answers: {len(all_answers)} total")
    if all_answers:
        sources = {}
        for a in all_answers:
            src = a.get("source", "unknown")
            sources[src] = sources.get(src, 0) + 1
        print(f"    By source: {sources}")

    # =========================================================================
    # DEEP DIVE: Scores
    # =========================================================================
    print(f"\n{'=' * 70}")
    print(f"SCORING DATA")
    print(f"{'=' * 70}")
    print(f"  overall_score: {complete_event.get('overall_score')}")
    print(f"  grade:         {complete_event.get('grade')}")
    pillar_scores = complete_event.get("pillar_scores", {})
    for pillar, score in pillar_scores.items():
        print(f"    {pillar}: {score}")

    scored = complete_event.get("scored_answers", [])
    print(f"\n  scored_answers: {len(scored)} items")

    # =========================================================================
    # SUMMARY VERDICT
    # =========================================================================
    print(f"\n{'=' * 70}")
    print(f"VERDICT: What is the frontend actually receiving?")
    print(f"{'=' * 70}")

    verdict = []
    if gaps:
        verdict.append(f"GAPS: YES ({len(gaps)} unanswered questions with details)")
    else:
        verdict.append("GAPS: NO (empty list)")

    if synth:
        verdict.append(f"SYNTHESIZED ANSWERS: YES ({len(synth)} AI-generated answers)")
    else:
        verdict.append("SYNTHESIZED ANSWERS: NO (empty list)")

    if review_needed:
        verdict.append(f"REVIEW_NEEDED: YES ({len(review_needed)} items flagged)")
    else:
        verdict.append("REVIEW_NEEDED: NO (empty list)")

    if review_queues and any(isinstance(v, list) and len(v) > 0 for v in review_queues.values()):
        verdict.append(f"REVIEW_QUEUES: YES (populated)")
    else:
        verdict.append("REVIEW_QUEUES: NO (empty)")

    if all_answers:
        verdict.append(f"ALL_ANSWERS: YES ({len(all_answers)} merged answers)")
    else:
        verdict.append("ALL_ANSWERS: NO (empty)")

    if scored:
        verdict.append(f"SCORED_ANSWERS: YES ({len(scored)} scored)")
    else:
        verdict.append("SCORED_ANSWERS: NO (empty)")

    # Check for review_ready event in SSE stream
    review_ready_events = [e for e in events if e.get("event") == "review_ready"]
    if review_ready_events:
        verdict.append(f"REVIEW_READY EVENT: YES ({len(review_ready_events)} events)")
    else:
        verdict.append("REVIEW_READY EVENT: NO")

    # Check review_session in complete event
    review_session = complete_event.get("review_session")
    if review_session:
        verdict.append(f"REVIEW_SESSION: YES (session_id={review_session.get('session_id', '?')})")
        summary = review_session.get("summary", {})
        verdict.append(f"  - Total items: {summary.get('total', 0)}")
        verdict.append(f"  - Auto-approved: {summary.get('auto_approved', 0)}")
        verdict.append(f"  - Pending review: {summary.get('pending_review', 0)}")
    else:
        verdict.append("REVIEW_SESSION: NO (not in complete event)")

    hitl_wired = any([
        review_ready_events,
        review_session is not None,
    ])
    verdict.append(f"HITL WIRED: {'YES' if hitl_wired else 'NO (review system not connected)'}")

    print()
    for v in verdict:
        print(f"  {v}")
    print()

    # Save full response for inspection
    outfile = "/mnt/c/Users/LENOVO/Desktop/WAFR_FRESH/WafrAgent_v28/code/test_hitl_response.json"
    with open(outfile, "w") as f:
        json.dump({
            "complete_event": complete_event,
            "all_events": events,
            "elapsed_seconds": elapsed,
            "event_count": len(events),
        }, f, indent=2, default=str)
    print(f"Full response saved to: {outfile}")

    return complete_event, events


def _invoke_action(action: str, payload_extra: dict = None):
    """Helper to invoke an action on the agent and return events."""
    session = boto3.Session(profile_name="cloud202", region_name=REGION)
    client = session.client("bedrock-agentcore")

    payload = {"action": action}
    if payload_extra:
        payload.update(payload_extra)

    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Invoking action: {action}")
    print(f"  Payload: {json.dumps(payload, default=str)[:200]}")

    try:
        response = client.invoke_agent_runtime(
            agentRuntimeArn=AGENT_RUNTIME_ARN,
            qualifier=QUALIFIER,
            payload=json.dumps(payload),
        )
    except Exception as e:
        print(f"  ERROR: {e}")
        return None

    content_type = response.get("contentType", "")
    events = []

    if "text/event-stream" in content_type:
        for line in response["response"].iter_lines(chunk_size=1):
            if not line:
                continue
            decoded = line.decode("utf-8")
            if decoded.startswith("data: "):
                try:
                    event = json.loads(decoded[6:])
                    events.append(event)
                    etype = event.get("event", "unknown")
                    data = event.get("data", {})
                    print(f"  [{etype}] {str(data)[:150]}")
                except json.JSONDecodeError:
                    pass
    else:
        body = response["response"].read().decode("utf-8")
        try:
            events.append(json.loads(body))
        except json.JSONDecodeError:
            print(f"  Non-JSON: {body[:200]}")

    return events


def test_get_review_items(session_id: str):
    """Test the get_review_items action."""
    print(f"\n{'=' * 70}")
    print("TEST: get_review_items")
    print(f"{'=' * 70}")

    events = _invoke_action("get_review_items", {"session_id": session_id})
    if not events:
        print("  FAIL: No response")
        return

    for event in events:
        etype = event.get("event")
        data = event.get("data", {})

        if etype == "review_items":
            print(f"\n  SUCCESS: Got review items")
            print(f"    Pending: {data.get('pending_count', 0)}")
            print(f"    Total: {data.get('total_items', 0)}")
            print(f"    Auto-approved: {data.get('auto_approved_count', 0)}")
            items = data.get("items", [])
            for i, item in enumerate(items[:3]):
                print(f"\n    Item #{i+1}:")
                print(f"      review_id:   {item.get('review_id', '?')}")
                print(f"      question_id: {item.get('question_id', '?')}")
                print(f"      pillar:      {item.get('pillar', '?')}")
                print(f"      status:      {item.get('status', '?')}")
                sa = item.get("synthesized_answer", {})
                print(f"      confidence:  {sa.get('confidence', '?')}")
            return data
        elif etype == "error":
            print(f"  ERROR: {data.get('error')}")
            return None

    return None


def test_submit_review(session_id: str, review_id: str, decision: str = "MODIFY"):
    """Test the submit_review action."""
    print(f"\n{'=' * 70}")
    print(f"TEST: submit_review (decision={decision})")
    print(f"{'=' * 70}")

    payload = {
        "session_id": session_id,
        "review_id": review_id,
        "decision": decision,
        "reviewer_id": "test_reviewer",
    }
    if decision == "MODIFY":
        payload["modified_answer"] = "This is a test-modified answer with additional context from the reviewer."
    elif decision == "REJECT":
        payload["feedback"] = "Please provide more specific AWS service details."

    events = _invoke_action("submit_review", payload)
    if not events:
        print("  FAIL: No response")
        return None

    for event in events:
        etype = event.get("event")
        data = event.get("data", {})

        if etype == "review_updated":
            print(f"\n  SUCCESS: Review submitted")
            print(f"    review_id:        {data.get('review_id')}")
            print(f"    decision:         {data.get('decision')}")
            print(f"    new_status:       {data.get('new_status')}")
            print(f"    question_id:      {data.get('question_id')}")
            print(f"    remaining_pending: {data.get('remaining_pending')}")
            return data
        elif etype == "error":
            print(f"  ERROR: {data.get('error')}")
            return None

    return None


def test_batch_approve(session_id: str, min_confidence: float = 0.0):
    """Test the batch_approve action."""
    print(f"\n{'=' * 70}")
    print(f"TEST: batch_approve (min_confidence={min_confidence})")
    print(f"{'=' * 70}")

    events = _invoke_action("batch_approve", {
        "session_id": session_id,
        "min_confidence": min_confidence,
    })
    if not events:
        print("  FAIL: No response")
        return None

    for event in events:
        etype = event.get("event")
        data = event.get("data", {})

        if etype == "batch_approve_result":
            print(f"\n  SUCCESS: Batch approve completed")
            print(f"    approved_count:    {data.get('approved_count')}")
            print(f"    remaining_pending: {data.get('remaining_pending')}")
            print(f"    total_approved:    {data.get('total_approved')}")
            print(f"    summary:           {data.get('summary')}")
            return data
        elif etype == "error":
            print(f"  ERROR: {data.get('error')}")
            return None

    return None


def test_finalize_review(session_id: str):
    """Test the finalize_review action (Phase 2)."""
    print(f"\n{'=' * 70}")
    print(f"TEST: finalize_review (Phase 2)")
    print(f"{'=' * 70}")

    events = _invoke_action("finalize_review", {
        "session_id": session_id,
        "generate_report": False,
        "environment": "DEVELOPMENT",
    })
    if not events:
        print("  FAIL: No response")
        return None

    phase2_complete = None
    for event in events:
        etype = event.get("event")
        data = event.get("data", {})

        if etype == "phase2_complete":
            phase2_complete = data
            print(f"\n  SUCCESS: Phase 2 completed")
            print(f"    status:       {data.get('status')}")
            print(f"    overall_score: {data.get('overall_score')}")
            print(f"    grade:         {data.get('grade')}")
            print(f"    validated:     {data.get('validated_answers_count')} answers")
        elif etype == "phase2_progress":
            print(f"    [progress] {data.get('step')}: {data.get('message')}")
        elif etype == "error":
            print(f"  ERROR: {data.get('error')}")

    return phase2_complete


def run_hitl_round_trip():
    """
    Full HITL round-trip test:
    1. Run assessment → get review_ready event
    2. get_review_items → see pending items
    3. submit_review (MODIFY) on first pending item
    4. batch_approve remaining items
    5. finalize_review → Phase 2 with reviewed answers
    """
    print("=" * 70)
    print("HITL ROUND-TRIP TEST")
    print("=" * 70)

    # Step 1: Run assessment
    print("\n--- Step 1: Run assessment ---")
    complete_event, events = invoke_agent()

    session_id = complete_event.get("session_id")
    if not session_id:
        print("FAIL: No session_id in complete event")
        return

    # Check for review_session in complete event
    review_session = complete_event.get("review_session")
    if not review_session:
        print("WARNING: No review_session in complete event (no synthesized answers?)")
        print("Skipping HITL round-trip test")
        return

    print(f"\n  Session: {session_id}")
    print(f"  Review session: {review_session.get('session_id')}")
    print(f"  Pending items: {review_session.get('summary', {}).get('pending_review', 0)}")

    # Step 2: Get review items
    print("\n--- Step 2: Get review items ---")
    review_data = test_get_review_items(session_id)
    if not review_data:
        print("FAIL: Could not get review items")
        return

    items = review_data.get("items", [])
    if not items:
        print("  No pending items to review (all auto-approved)")
        print("  Skipping submit_review test")
    else:
        # Step 3: Submit a MODIFY review on the first pending item
        print("\n--- Step 3: Submit MODIFY review ---")
        first_item = items[0]
        test_submit_review(session_id, first_item["review_id"], "MODIFY")

    # Step 4: Batch approve remaining
    print("\n--- Step 4: Batch approve remaining ---")
    test_batch_approve(session_id, min_confidence=0.0)

    # Step 5: Finalize review (Phase 2)
    print("\n--- Step 5: Finalize review (Phase 2) ---")
    test_finalize_review(session_id)

    print(f"\n{'=' * 70}")
    print("HITL ROUND-TRIP TEST COMPLETE")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--round-trip":
        run_hitl_round_trip()
    elif len(sys.argv) > 1 and sys.argv[1] == "--get-review":
        session_id = sys.argv[2] if len(sys.argv) > 2 else "unknown"
        test_get_review_items(session_id)
    elif len(sys.argv) > 1 and sys.argv[1] == "--batch-approve":
        session_id = sys.argv[2] if len(sys.argv) > 2 else "unknown"
        min_conf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
        test_batch_approve(session_id, min_conf)
    elif len(sys.argv) > 1 and sys.argv[1] == "--finalize":
        session_id = sys.argv[2] if len(sys.argv) > 2 else "unknown"
        test_finalize_review(session_id)
    else:
        invoke_agent()
