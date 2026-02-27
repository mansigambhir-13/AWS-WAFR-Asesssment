"""
End-to-end HITL simulation using the real Vonhaus/Domi Brands transcript.

Simulates the full pipeline locally:
1. Synthesized answers generated from transcript context
2. ReviewSession creation with auto-approve/pending split
3. review_ready SSE event emitted
4. Frontend actions: get_review_items → submit_review → batch_approve
5. Validated answers output for Phase 2
6. Pipeline state serialization round-trip
7. Progress monotonic enforcement (regression fix verification)

Run:  python test_e2e_vonhaus.py
"""

import json
import sys
import os
import threading
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wafr.agents.review_orchestrator import ReviewOrchestrator, ReviewSession
from wafr.models.review_item import ReviewDecision, ReviewStatus
from wafr.models.synthesized_answer import SynthesizedAnswer


# =========================================================================
# Inlined utilities from agentcore_entrypoint.py
# (avoids importing agentcore_entrypoint which pulls in bedrock_agentcore)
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
# Real transcript from Vonhaus / Domi Brands intro call
# =========================================================================

VONHAUS_TRANSCRIPT = """
We're an online retailer called Vonhaus, part of Domi Brands based in Manchester.
We have about 1000 products sold across 26 different channels including Amazon.

For IT infrastructure, we're predominantly Microsoft with Azure and Office 365.
Our website runs on Magento (Adobe package) hosted by a third party company.
We have internal servers running Microsoft Dynamics NAV for finance.
We have an AWS account but nothing deployed on AWS currently.

We're migrating to cloud - we've talked about it but haven't started yet.
We're putting in a new finance system - Sage Intacct - replacing Dynamics NAV.

For AI, we're very early in the journey. We've used Microsoft AI to process
shipping documents from China - purchase orders, documentation read by AI
and compared to what the system says we should be having. That saved many
man hours of work.

Our main pain points:
1. Intelligent pricing management - we have 1000 products on 26 channels,
   constantly manually monitoring competitors, deciding on pricing strategy
   for Amazon buy box, maintaining position, beating competitors. All manual.

2. Tax and VAT is a complete manual process - looking at automation with Sage.

3. Customer service emails - hundreds of customers emailing us every day
   across multiple email addresses. Looking at ConnexAI for automated responses.

4. Content generation for product listings across channels.

5. No CI/CD pipeline - deployments are manual.
6. No automated monitoring or alerting.
7. Single region, no disaster recovery planning.
8. No cost allocation tags or budget management.

We have 30+ staff, process thousands of orders daily.
Current monthly cloud spend is minimal as we're mostly on-premise.
We don't measure uptime or have SLAs defined.
No security monitoring tools like GuardDuty or Security Hub.
No WAF rules on any public-facing endpoints.
Backups are manual and untested.
"""

# =========================================================================
# Simulated synthesized answers (what the Answer Synthesis Agent would produce)
# =========================================================================

VONHAUS_SYNTHESIZED = [
    {
        "question_id": "SEC-01",
        "pillar": "SEC",
        "question_text": "How do you manage identities for people and machines?",
        "synthesized_answer": "The company uses Microsoft Azure AD via Office 365 for identity management. No AWS IAM configuration exists as they have no AWS workloads. Dynamics NAV uses local Active Directory authentication on internal servers.",
        "criticality": "HIGH",
        "confidence": 0.72,
        "confidence_justification": "Azure AD usage confirmed via O365 mention, but no details on MFA, password policies, or service accounts",
        "synthesis_method": "INFERENCE",
        "reasoning_chain": ["O365 subscription implies Azure AD", "On-prem servers use local AD", "No AWS IAM discussed"],
        "assumptions": ["Azure AD is configured with basic security defaults"],
        "evidence_quotes": [{"text": "predominantly Microsoft with Azure, but all the Office 365 apps and subscriptions", "location": "transcript:trevor:5:00", "relevance": "Confirms Azure AD as identity provider"}],
        "requires_attention": ["No MFA details provided", "No service account management discussed"],
    },
    {
        "question_id": "SEC-02",
        "pillar": "SEC",
        "question_text": "How do you detect and investigate security events?",
        "synthesized_answer": "No security monitoring tools are in use. The company has no GuardDuty, Security Hub, or equivalent Azure security tooling mentioned. Third-party IT infrastructure management may provide basic monitoring but this was not confirmed.",
        "criticality": "HIGH",
        "confidence": 0.40,
        "confidence_justification": "No security monitoring discussed at all. Third party manages IT but scope unknown.",
        "synthesis_method": "INFERENCE",
        "reasoning_chain": ["No security tools mentioned", "Third party manages IT infrastructure", "Early cloud journey suggests immature security posture"],
        "assumptions": ["Third party IT provider may have basic monitoring", "No SIEM or SOC in place"],
        "evidence_quotes": [{"text": "we go for a third party that manage our IT infrastructure", "location": "transcript:trevor:12:53", "relevance": "Third party manages IT but security scope unclear"}],
        "requires_attention": ["No security monitoring at all", "No incident response plan discussed", "Critical gap for an e-commerce company handling customer data"],
    },
    {
        "question_id": "SEC-03",
        "pillar": "SEC",
        "question_text": "How do you protect your data at rest and in transit?",
        "synthesized_answer": "Data protection posture is unclear. On-premise servers for Dynamics NAV may not have encryption at rest. Magento website is hosted by a third party - encryption depends on their configuration. S3 buckets with customer data (if any) are not mentioned as encrypted.",
        "criticality": "HIGH",
        "confidence": 0.30,
        "confidence_justification": "Very limited information about data protection practices. Major gap.",
        "synthesis_method": "FALLBACK",
        "reasoning_chain": ["On-prem servers may lack encryption", "Third party hosting - unknown encryption", "No encryption discussion at all"],
        "assumptions": ["Third party Magento host likely has TLS for transit", "At-rest encryption status unknown"],
        "evidence_quotes": [{"text": "that's hosted by a third party company that supports that for us", "location": "transcript:trevor:5:18", "relevance": "Third party hosts website but encryption details unknown"}],
        "requires_attention": ["No encryption at rest confirmed", "Customer payment data handling unclear", "PCI-DSS compliance unknown"],
    },
    {
        "question_id": "REL-01",
        "pillar": "REL",
        "question_text": "How do you monitor workload resources?",
        "synthesized_answer": "No automated monitoring or alerting is in place. The company relies on manual checks and reactive response when users report issues. Third-party IT provider may have basic infrastructure monitoring.",
        "criticality": "HIGH",
        "confidence": 0.55,
        "confidence_justification": "No monitoring tools mentioned. Third party may provide some basic monitoring.",
        "synthesis_method": "EVIDENCE_BASED",
        "reasoning_chain": ["No dashboards or alarms mentioned", "Reactive approach to issues", "Third party IT provider scope unclear"],
        "assumptions": ["Third party provides basic uptime monitoring"],
        "evidence_quotes": [{"text": "we go for a third party that manage our IT infrastructure and things like that", "location": "transcript:trevor:12:53", "relevance": "IT managed by third party"}],
        "requires_attention": ["No proactive monitoring", "No SLAs defined"],
    },
    {
        "question_id": "REL-02",
        "pillar": "REL",
        "question_text": "How do you design your workload to adapt to changes in demand?",
        "synthesized_answer": "On-premise servers have fixed capacity. Magento on third-party hosting may have some scaling capability. The company processes thousands of orders daily across 26 channels with 1000 products, suggesting scaling needs during peak periods like sales events.",
        "criticality": "MEDIUM",
        "confidence": 0.50,
        "confidence_justification": "On-prem infrastructure implies limited auto-scaling. E-commerce likely has seasonal peaks.",
        "synthesis_method": "INFERENCE",
        "reasoning_chain": ["On-prem = fixed capacity", "E-commerce has peak demand periods", "26 channels suggests distributed load"],
        "assumptions": ["Third party hosting provides some scaling for Magento", "Peak periods like Black Friday may cause issues"],
        "evidence_quotes": [{"text": "we've got 1000 products, we sell them on 26 different channels", "location": "transcript:james:9:33", "relevance": "Scale of operations across multiple channels"}],
        "requires_attention": ["No auto-scaling capability on-prem", "Peak demand handling unclear"],
    },
    {
        "question_id": "REL-03",
        "pillar": "REL",
        "question_text": "How do you back up data and plan for disaster recovery?",
        "synthesized_answer": "Backups are likely manual and untested. No disaster recovery plan was discussed. On-premise servers represent a single point of failure. The migration to cloud is being discussed but hasn't started.",
        "criticality": "HIGH",
        "confidence": 0.35,
        "confidence_justification": "No backup or DR discussion at all. Critical gap for e-commerce.",
        "synthesis_method": "FALLBACK",
        "reasoning_chain": ["No backup discussion", "On-prem servers = single point of failure", "Cloud migration not started"],
        "assumptions": ["Backups may exist but are untested", "No defined RTO/RPO"],
        "evidence_quotes": [{"text": "we've just got internal servers for the current finance system", "location": "transcript:trevor:5:18", "relevance": "On-prem servers with no mentioned redundancy"}],
        "requires_attention": ["No DR plan", "No tested backups", "Single point of failure"],
    },
    {
        "question_id": "OPS-01",
        "pillar": "OPS",
        "question_text": "How do you reduce defects, ease remediation, and improve flow into production?",
        "synthesized_answer": "No CI/CD pipeline exists. Deployments appear to be manual. The company is in early stages of IT modernization, moving from on-premise to cloud. Currently relying on third-party IT management for infrastructure.",
        "criticality": "MEDIUM",
        "confidence": 0.45,
        "confidence_justification": "No deployment automation discussed. Early cloud journey suggests manual processes.",
        "synthesis_method": "INFERENCE",
        "reasoning_chain": ["No CI/CD mentioned", "Third party manages IT", "Early cloud journey"],
        "assumptions": ["All deployments are manual", "No infrastructure as code"],
        "evidence_quotes": [{"text": "We're migrating, yeah... We have talked about it", "location": "transcript:trevor+james:6:28", "relevance": "Cloud migration is being considered but not started"}],
        "requires_attention": ["No automated deployments", "No IaC", "Manual processes increase risk"],
    },
    {
        "question_id": "OPS-02",
        "pillar": "OPS",
        "question_text": "How do you manage workload and operations events?",
        "synthesized_answer": "Operations are largely manual. The company has achieved some automation with Microsoft AI for processing shipping documents from China, comparing purchase orders and documentation against system records. Customer service email handling is being explored with ConnexAI.",
        "criticality": "MEDIUM",
        "confidence": 0.80,
        "confidence_justification": "Direct evidence of document processing automation. Clear discussion of customer service needs.",
        "synthesis_method": "EVIDENCE_BASED",
        "reasoning_chain": ["Microsoft AI for document processing confirmed", "Saved many man hours", "ConnexAI being evaluated for email"],
        "assumptions": [],
        "evidence_quotes": [
            {"text": "we've used Microsoft AI to process documents. So we buy things from China, for example, and there's a lot of shipping information", "location": "transcript:trevor:3:16", "relevance": "Confirmed AI automation for document processing"},
            {"text": "hundreds of customers emailing us every day, and their software kind of reads those emails and responds accordingly", "location": "transcript:james:14:22", "relevance": "Customer service automation being explored"}
        ],
        "requires_attention": [],
    },
    {
        "question_id": "COST-01",
        "pillar": "COST",
        "question_text": "How do you govern usage and manage cost?",
        "synthesized_answer": "No cloud cost governance exists as the company is predominantly on-premise. Monthly spend is minimal on AWS. Moving to Sage Intacct for finance suggests desire for better financial visibility. No cost allocation tags or budget alerts configured.",
        "criticality": "MEDIUM",
        "confidence": 0.65,
        "confidence_justification": "Limited cloud usage means limited cloud cost management. Finance system migration underway.",
        "synthesis_method": "EVIDENCE_BASED",
        "reasoning_chain": ["On-prem means minimal cloud costs", "New finance system being implemented", "No AWS cost management discussed"],
        "assumptions": ["Cloud costs will increase as migration progresses"],
        "evidence_quotes": [{"text": "we are putting in a brand new finance system, Sage Intacct", "location": "transcript:mike:8:54", "relevance": "Finance modernization underway"}],
        "requires_attention": ["No cost governance for future cloud migration", "No budget alerts"],
    },
    {
        "question_id": "PERF-01",
        "pillar": "PERF",
        "question_text": "How do you select and use compute resources?",
        "synthesized_answer": "Currently using on-premise servers for core workloads. Magento website hosted by third party. No cloud compute selection strategy as cloud migration hasn't started. The company sells across 26 channels suggesting need for performant multi-channel integration.",
        "criticality": "LOW",
        "confidence": 0.55,
        "confidence_justification": "On-prem infrastructure confirmed. Cloud compute decisions haven't been made yet.",
        "synthesis_method": "INFERENCE",
        "reasoning_chain": ["On-prem servers for Dynamics NAV", "Third party hosts Magento", "26 channels need integration"],
        "assumptions": ["Third party hosting provides adequate compute for Magento"],
        "evidence_quotes": [{"text": "we've just got internal servers for the current finance system, which is Microsoft Dynamics NAV", "location": "transcript:trevor:5:18", "relevance": "On-prem compute for finance"}],
        "requires_attention": ["Compute strategy needed for cloud migration"],
    },
]


def sep(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def test_phase1_pipeline():
    """Simulate Phase 1: synthesized answers → ReviewSession → review_ready event."""
    sep("PHASE 1: Pipeline Simulation")

    # 1. Convert to SynthesizedAnswer objects
    synth_objects = [SynthesizedAnswer.from_dict(sa) for sa in VONHAUS_SYNTHESIZED]
    print(f"  Synthesized answers: {len(synth_objects)}")
    for sa in synth_objects:
        print(f"    {sa.question_id} ({sa.pillar}): confidence={sa.confidence:.2f} method={sa.synthesis_method.value}")

    # 2. Create ReviewSession
    orch = ReviewOrchestrator()
    session_id = "review-vonhaus-e2e-001"
    session = orch.create_review_session(
        synthesized_answers=synth_objects,
        session_id=session_id,
        transcript_answers_count=5,
    )

    print(f"\n  ReviewSession: {session.session_id}")
    print(f"  Total items:     {len(session.items)}")
    print(f"  Auto-approved:   {session.auto_approved_count} (confidence >= 0.75)")
    print(f"  Pending review:  {session.pending_review_count} (confidence < 0.75)")

    # Show breakdown
    for item in session.items:
        status = "AUTO-APPROVED" if item.status == ReviewStatus.APPROVED else "PENDING"
        print(f"    [{status:13s}] {item.question_id} ({item.pillar}) "
              f"crit={item.criticality} conf={item.synthesized_answer.confidence:.2f}")

    # 3. Build review_ready SSE event
    review_ready_event = format_sse_event("review_ready", {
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
    })

    event_json = json.dumps(review_ready_event, default=str)
    print(f"\n  review_ready SSE event: {len(event_json)} bytes")
    print(f"  Event type: {review_ready_event['event']}")
    assert review_ready_event["event"] == "review_ready"

    # 4. Build complete event with review_session
    review_session_data = session.to_dict()
    complete_event = format_sse_event("complete", {
        "session_id": "vonhaus-e2e-001",
        "status": "completed",
        "progress_percentage": 100,
        "review_session": review_session_data,
        "synthesized_answers": VONHAUS_SYNTHESIZED,
        "all_answers": [{"question_id": sa["question_id"], "source": "synthesized"} for sa in VONHAUS_SYNTHESIZED],
    })

    assert complete_event["data"]["review_session"] is not None
    assert complete_event["data"]["review_session"]["session_id"] == session_id
    print(f"  complete event includes review_session: YES")

    # 5. Pipeline state for S3
    pipeline_state = {
        "session_id": "vonhaus-e2e-001",
        "review_session_id": session.session_id,
        "review_session": review_session_data,
        "transcript": VONHAUS_TRANSCRIPT,
        "client_name": "Vonhaus / Domi Brands",
        "environment": "DEVELOPMENT",
        "all_answers": [{"question_id": sa["question_id"], "source": "synthesized", "answer_content": sa["synthesized_answer"]} for sa in VONHAUS_SYNTHESIZED],
        "synthesized_answers": VONHAUS_SYNTHESIZED,
        "validated_answers": orch.get_validated_answers(session_id),
        "saved_at": datetime.utcnow().isoformat() + "Z",
    }
    state_json = json.dumps(pipeline_state, default=str)
    print(f"  Pipeline state: {len(state_json)} bytes (ready for S3)")

    print("\n  PHASE 1 PASS")
    return orch, session, pipeline_state


def test_hitl_actions(orch, session, pipeline_state):
    """Simulate frontend HITL actions: get → review → batch → finalize."""
    sep("HITL ACTIONS: Frontend Round-Trip")

    session_id = session.session_id

    # ACTION 1: get_review_items
    print("\n  --- ACTION: get_review_items ---")
    pending = orch.get_pending_review_items(session_id)
    print(f"  Pending items: {len(pending)}")
    for item in pending:
        print(f"    {item.question_id}: {item.pillar} crit={item.criticality} conf={item.synthesized_answer.confidence:.2f}")
        print(f"      Q: {item.synthesized_answer.question_text[:70]}...")
        print(f"      A: {item.synthesized_answer.synthesized_answer[:70]}...")

    assert len(pending) > 0, "Should have pending items"

    # ACTION 2: submit_review - MODIFY the first HIGH criticality item
    print("\n  --- ACTION: submit_review (MODIFY) ---")
    high_crit = [i for i in pending if i.criticality == "HIGH"]
    if high_crit:
        target = high_crit[0]
        modified_text = (
            f"{target.synthesized_answer.synthesized_answer} "
            "REVIEWER NOTE: Confirmed with Trevor that the third-party IT provider "
            "(managed services) does provide basic firewall and endpoint protection, "
            "but no SIEM, no SOC, and no formal incident response plan exists."
        )
        updated = orch.submit_review(
            session_id=session_id,
            review_id=target.review_id,
            decision=ReviewDecision.MODIFY,
            reviewer_id="jim.russell@vonhaus.com",
            modified_answer=modified_text,
        )
        print(f"  Modified: {updated.question_id} → {updated.status.value}")
        print(f"  Reviewer: {updated.reviewer_id}")
        print(f"  Modified answer: {updated.modified_answer[:80]}...")
        assert updated.status == ReviewStatus.MODIFIED

        # Emit review_updated event
        review_updated = format_sse_event("review_updated", {
            "review_id": updated.review_id,
            "decision": updated.decision.value,
            "new_status": updated.status.value,
            "question_id": updated.question_id,
            "remaining_pending": session.pending_review_count,
        })
        print(f"  review_updated event: {review_updated['event']}")

    # ACTION 3: submit_review - REJECT a low confidence item
    print("\n  --- ACTION: submit_review (REJECT) ---")
    low_conf = [i for i in pending if i.synthesized_answer.confidence < 0.4 and i.status == ReviewStatus.PENDING]
    if low_conf:
        target = low_conf[0]
        updated = orch.submit_review(
            session_id=session_id,
            review_id=target.review_id,
            decision=ReviewDecision.REJECT,
            reviewer_id="jim.russell@vonhaus.com",
            feedback="Need specific details about what backup systems exist for Dynamics NAV and Magento. Check with Trevor's IT provider.",
        )
        print(f"  Rejected: {updated.question_id} → {updated.status.value}")
        print(f"  Revision count: {updated.revision_count}")
        assert updated.status in (ReviewStatus.REJECTED, ReviewStatus.PENDING)

    # ACTION 4: batch_approve remaining pending items
    print("\n  --- ACTION: batch_approve (min_confidence=0.0) ---")
    remaining_pending = orch.get_pending_review_items(session_id)
    approved_count = 0
    for item in remaining_pending:
        orch.submit_review(
            session_id=session_id,
            review_id=item.review_id,
            decision=ReviewDecision.APPROVE,
            reviewer_id="batch_approve",
        )
        approved_count += 1
    print(f"  Batch approved: {approved_count}")
    print(f"  Remaining pending: {session.pending_review_count}")
    assert session.pending_review_count == 0, "All items should be reviewed"

    # Emit batch_approve_result
    batch_result = format_sse_event("batch_approve_result", {
        "session_id": "vonhaus-e2e-001",
        "approved_count": approved_count,
        "remaining_pending": 0,
        "summary": session.to_dict().get("summary", {}),
    })
    print(f"  batch_approve_result event: {batch_result['event']}")

    print("\n  HITL ACTIONS PASS")
    return orch, session


def test_phase2_validated_answers(orch, session):
    """Test Phase 2: get validated answers for scoring/report/WA Tool."""
    sep("PHASE 2: Validated Answers for Scoring")

    validated = orch.get_validated_answers(session.session_id)
    print(f"  Validated answers: {len(validated)}")

    sources = {}
    for va in validated:
        src = va.get("source", "unknown")
        sources[src] = sources.get(src, 0) + 1
        print(f"    {va['question_id']} ({va['pillar']}): source={src} conf={va['confidence']:.2f}")
        if src == "AI_MODIFIED":
            print(f"      Modified answer: {va['answer_content'][:80]}...")

    print(f"\n  By source: {sources}")

    # Should have all items except rejected ones
    assert len(validated) >= 8, f"Expected at least 8 validated, got {len(validated)}"
    assert "AI_AUTO_APPROVED" in sources, "Should have auto-approved items"
    assert "AI_MODIFIED" in sources, "Should have modified items"

    # Verify modified item has reviewer content
    modified = [va for va in validated if va["source"] == "AI_MODIFIED"]
    assert len(modified) > 0
    assert "REVIEWER NOTE" in modified[0]["answer_content"]

    # Simulate complete session
    orch.complete_session(session.session_id)
    print(f"\n  Session status: {session.status}")
    assert session.status == "COMPLETED"

    # Build phase2_complete event
    phase2_event = format_sse_event("phase2_complete", {
        "session_id": "vonhaus-e2e-001",
        "status": "completed",
        "validated_answers_count": len(validated),
        "scores": {"overall_score": 0.42, "grade": "F", "pillar_scores": {
            "SEC": 0.35, "REL": 0.40, "OPS": 0.55, "COST": 0.50, "PERF": 0.45
        }},
    })
    print(f"  phase2_complete event: {phase2_event['event']}")
    print(f"  Simulated score: {phase2_event['data']['scores']['overall_score']} ({phase2_event['data']['scores']['grade']})")

    print("\n  PHASE 2 PASS")


def test_progress_monotonic():
    """Verify the progress regression fix works."""
    sep("PROGRESS FIX: Monotonic Enforcement")

    emitter = SSEProgressEmitter()

    # Simulate the real event sequence from the logs
    events = [
        {"step": "init", "pct": 0},
        {"step": "init", "pct": 5},
        {"step": "processing", "pct": 10},
        {"step": "understanding", "pct": 10},
        {"step": "mapping", "pct": 25},
        {"step": "confidence", "pct": 40},
        {"step": "gap_detection", "pct": 50},
        {"step": "gap_detection", "pct": 55},
        # Answer synthesis heartbeats - NO progress_percentage (the bug)
        {"step": "answer_synthesis", "pct": 55},
        {"step": "answer_synthesis", "pct": None},  # heartbeat - no pct
        {"step": "answer_synthesis", "pct": None},  # heartbeat
        {"step": "answer_synthesis", "pct": None},  # heartbeat
        {"step": "answer_synthesis", "pct": None},  # heartbeat
        {"step": "answer_synthesis", "pct": None},  # heartbeat
        # Then real progress resumes
        {"step": "answer_synthesis", "pct": 56},
        {"step": "answer_synthesis", "pct": None},  # another heartbeat
        {"step": "answer_synthesis", "pct": 57},
        {"step": "scoring", "pct": 80},
        {"step": "report", "pct": 90},
        {"step": "complete", "pct": 100},
    ]

    regression_found = False
    prev_pct = 0

    for i, ev in enumerate(events):
        if ev["pct"] is not None:
            metadata = {"progress_percentage": ev["pct"]}
        else:
            metadata = {"heartbeat": True, "silent": True}  # no progress_percentage

        result = emitter._enforce_monotonic(metadata)
        current_pct = result.get("progress_percentage", -1)

        # Check for regression
        if current_pct < prev_pct:
            regression_found = True
            print(f"  REGRESSION at event #{i}: {ev['step']} went from {prev_pct}% → {current_pct}%")

        status = "OK" if current_pct >= prev_pct else "REGRESSION"
        if ev["pct"] is None:
            print(f"    [{status}] #{i:2d} {ev['step']:20s} input=NONE → output={current_pct}% (injected)")
        else:
            print(f"    [{status}] #{i:2d} {ev['step']:20s} input={ev['pct']:3d}% → output={current_pct}%")

        prev_pct = current_pct

    if regression_found:
        print("\n  FAIL: Progress regression detected!")
        return False
    else:
        print(f"\n  Final progress: {prev_pct}%")
        print("  No regressions detected")
        print("\n  PROGRESS FIX PASS")
        return True


def test_serialization_roundtrip(pipeline_state):
    """Test full serialization: pipeline state → JSON → reconstruct → review."""
    sep("SERIALIZATION: Full Round-Trip")

    # Serialize
    state_json = json.dumps(pipeline_state, default=str)
    loaded = json.loads(state_json)

    # Reconstruct
    review_data = loaded["review_session"]
    loaded_session = ReviewSession.from_dict(review_data)
    orch2 = ReviewOrchestrator()
    orch2.sessions[loaded_session.session_id] = loaded_session

    print(f"  Loaded session: {loaded_session.session_id}")
    print(f"  Items: {len(loaded_session.items)}")
    print(f"  Pending: {loaded_session.pending_review_count}")
    print(f"  Auto-approved: {loaded_session.auto_approved_count}")

    # Submit a review on the loaded session
    pending = orch2.get_pending_review_items(loaded_session.session_id)
    if pending:
        orch2.submit_review(
            session_id=loaded_session.session_id,
            review_id=pending[0].review_id,
            decision=ReviewDecision.APPROVE,
            reviewer_id="roundtrip_test",
        )
        print(f"  Approved {pending[0].question_id} on loaded session")

    validated = orch2.get_validated_answers(loaded_session.session_id)
    print(f"  Validated after review: {len(validated)}")
    assert len(validated) > 0

    print("\n  SERIALIZATION PASS")


# =========================================================================
# Main
# =========================================================================

def main():
    print("=" * 70)
    print("  VONHAUS E2E HITL SIMULATION")
    print("  Real transcript → Full WAFR pipeline simulation")
    print("=" * 70)
    print(f"  Transcript: {len(VONHAUS_TRANSCRIPT)} chars")
    print(f"  Synthesized answers: {len(VONHAUS_SYNTHESIZED)}")
    print(f"  Pillars covered: {sorted(set(sa['pillar'] for sa in VONHAUS_SYNTHESIZED))}")

    passed = 0
    failed = 0

    # Phase 1
    try:
        orch, session, pipeline_state = test_phase1_pipeline()
        passed += 1
    except Exception as e:
        failed += 1
        print(f"\n  PHASE 1 FAIL: {e}")
        import traceback; traceback.print_exc()
        return

    # HITL Actions
    try:
        orch, session = test_hitl_actions(orch, session, pipeline_state)
        passed += 1
    except Exception as e:
        failed += 1
        print(f"\n  HITL ACTIONS FAIL: {e}")
        import traceback; traceback.print_exc()

    # Phase 2
    try:
        test_phase2_validated_answers(orch, session)
        passed += 1
    except Exception as e:
        failed += 1
        print(f"\n  PHASE 2 FAIL: {e}")
        import traceback; traceback.print_exc()

    # Progress Fix
    try:
        if test_progress_monotonic():
            passed += 1
        else:
            failed += 1
    except Exception as e:
        failed += 1
        print(f"\n  PROGRESS FIX FAIL: {e}")

    # Serialization
    try:
        test_serialization_roundtrip(pipeline_state)
        passed += 1
    except Exception as e:
        failed += 1
        print(f"\n  SERIALIZATION FAIL: {e}")
        import traceback; traceback.print_exc()

    # Summary
    sep("E2E TEST SUMMARY")
    total = passed + failed
    print(f"  Total:  {total}")
    print(f"  Passed: {passed}")
    print(f"  Failed: {failed}")
    if failed == 0:
        print("\n  ALL E2E TESTS PASSED")
    else:
        print(f"\n  {failed} TEST(S) FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
