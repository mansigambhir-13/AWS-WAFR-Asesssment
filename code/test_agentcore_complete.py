"""
Comprehensive tests for agentcore_entrypoint.py

Validates every field in the complete event, edge cases, JSON serialization,
and all data extraction functions.
"""

import json
import sys
import os

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agentcore_entrypoint import (
    _extract_questions_data,
    _extract_assessment_summary,
    _extract_pillar_scores,
    _safe_json_serializable,
    _sanitize_text,
    format_sse_event,
)

# ============================================================================
# Test data fixtures
# ============================================================================

FULL_ORCHESTRATOR_RESULTS = {
    "session_id": "test-session-001",
    "status": "completed",
    "fast_mode": False,
    "summary": {
        "total_insights": 25,
        "total_mappings": 30,
        "total_answers": 45,
        "total_gaps": 15,
        "confidence_score": 0.78,
    },
    "processing_time": {
        "understanding": 5.2,
        "mapping": 3.1,
        "confidence": 2.8,
        "gap_detection": 1.5,
        "answer_synthesis": 12.3,
        "auto_populate": 0.1,
        "scoring": 4.2,
        "report": 8.7,
        "total": 42.1,
    },
    "errors": [],
    "steps": {
        # Step 1: Understanding
        "understanding": {
            "session_id": "test-session-001",
            "total_insights": 3,
            "insights": [
                {
                    "insight_type": "decision",
                    "content": "Using multi-AZ deployment for high availability",
                    "speaker": "CTO",
                    "timestamp": "00:05:30",
                    "transcript_quote": "We decided to go multi-AZ for all production workloads",
                    "confidence": 0.95,
                    "segment_index": 2,
                    "lens_relevance": ["wellarchitected", "reliability"],
                },
                {
                    "insight_type": "service",
                    "content": "Using Amazon RDS with automated backups",
                    "speaker": "DBA",
                    "timestamp": "00:12:00",
                    "transcript_quote": "RDS handles our backups automatically every 24h",
                    "confidence": 0.88,
                    "segment_index": 5,
                    "lens_relevance": ["wellarchitected"],
                },
                {
                    "insight_type": "risk",
                    "content": "No disaster recovery plan documented",
                    "speaker": "Architect",
                    "timestamp": "00:20:15",
                    "transcript_quote": "We haven't formalized our DR strategy yet",
                    "confidence": 0.92,
                    "segment_index": 8,
                    "lens_relevance": [],
                },
            ],
            "agent": "understanding",
        },
        # Step 2: Mapping
        "mapping": {
            "session_id": "test-session-001",
            "total_mappings": 2,
            "total_questions": 30,
            "mappings": [
                {
                    "pillar": "REL",
                    "question_id": "rel_q1",
                    "question_text": "How do you design for high availability?",
                    "relevance_score": 0.92,
                    "answer_coverage": "complete",
                    "answer_content": "Multi-AZ deployment across all production workloads",
                    "evidence_quote": "We decided to go multi-AZ for all production workloads",
                    "source_insight": "Using multi-AZ deployment for high availability",
                    "source_insight_id": "ins_001",
                    "lens_alias": "wellarchitected",
                },
                {
                    "pillar": "OPS",
                    "question_id": "ops_q3",
                    "question_text": "How do you manage database backups?",
                    "relevance_score": 0.85,
                    "answer_coverage": "partial",
                    "answer_content": "Using Amazon RDS with automated daily backups",
                    "evidence_quote": "RDS handles our backups automatically every 24h",
                    "source_insight": "Using Amazon RDS with automated backups",
                    "source_insight_id": "ins_002",
                    "lens_alias": "wellarchitected",
                },
            ],
            "pillar_coverage": {
                "REL": {"total_mappings": 1, "questions_addressed": ["rel_q1"], "coverage_pct": 15.0},
                "OPS": {"total_mappings": 1, "questions_addressed": ["ops_q3"], "coverage_pct": 10.0},
                "SEC": {"total_mappings": 0, "questions_addressed": [], "coverage_pct": 0.0},
            },
            "agent": "mapping",
        },
        # Step 3: Confidence
        "confidence": {
            "session_id": "test-session-001",
            "summary": {
                "total_answers": 2,
                "high_confidence": 1,
                "medium_confidence": 1,
                "low_confidence": 0,
                "average_score": 0.78,
                "auto_approved": 1,
                "needs_review": 1,
                "needs_clarification": 0,
                "overall_readiness": "review_required",
            },
            "approved_answers": [
                {
                    "question_id": "rel_q1",
                    "pillar": "REL",
                    "confidence_score": 0.92,
                    "confidence_level": "high",
                    "evidence_verified": True,
                    "validation_passed": True,
                    "issues": [],
                    "requires_clarification": False,
                },
            ],
            "review_needed": [
                {
                    "question_id": "ops_q3",
                    "pillar": "OPS",
                    "confidence_score": 0.65,
                    "confidence_level": "medium",
                    "evidence_verified": True,
                    "validation_passed": True,
                    "issues": ["Answer only covers backup frequency, not retention"],
                    "requires_clarification": False,
                },
            ],
            "clarification_needed": [],
            "all_validations": [
                {
                    "question_id": "rel_q1",
                    "pillar": "REL",
                    "confidence_score": 0.92,
                    "confidence_level": "high",
                    "evidence_verified": True,
                    "validation_passed": True,
                    "issues": [],
                    "requires_clarification": False,
                },
                {
                    "question_id": "ops_q3",
                    "pillar": "OPS",
                    "confidence_score": 0.65,
                    "confidence_level": "medium",
                    "evidence_verified": True,
                    "validation_passed": True,
                    "issues": ["Answer only covers backup frequency, not retention"],
                    "requires_clarification": False,
                },
            ],
            "agent": "confidence",
        },
        # Step 4: Gap Detection
        "gap_detection": {
            "session_id": "test-session-001",
            "total_gaps": 2,
            "gaps": [
                {
                    "question_id": "sec_q1",
                    "question_text": "How do you manage IAM credentials?",
                    "pillar": "SEC",
                    "criticality": "critical",
                    "priority_score": 95,
                    "context_hint": "No mention of IAM strategy in transcript",
                    "status": "pending",
                    "relevance_method": "claude",
                    "question_data": {"keywords": ["IAM", "credentials"], "best_practices": ["Rotate keys"]},
                },
                {
                    "question_id": "rel_q5",
                    "question_text": "How do you test disaster recovery?",
                    "pillar": "REL",
                    "criticality": "high",
                    "priority_score": 80,
                    "context_hint": "DR mentioned but no testing strategy",
                    "status": "pending",
                    "relevance_method": "claude",
                    "question_data": {"keywords": ["DR", "disaster recovery"], "best_practices": ["Regular DR drills"]},
                },
            ],
            "filtered_count": 5,
            "transcript_summary_used": True,
            "agent": "gap_detection",
        },
        # Step 5: Answer Synthesis
        "answer_synthesis": {
            "session_id": "test-session-001",
            "total_synthesized": 2,
            "synthesized_answers": [
                {
                    "question_id": "sec_q1",
                    "pillar": "SEC",
                    "question_text": "How do you manage IAM credentials?",
                    "synthesized_answer": "Based on the discussion, the team should implement IAM best practices...",
                    "confidence": 0.45,
                    "confidence_justification": "Low confidence - no direct evidence in transcript",
                    "synthesis_method": "INFERENCE",
                    "reasoning_chain": [
                        "No IAM discussion found in transcript",
                        "Inferred from general security practices mentioned",
                        "Combined with AWS best practices",
                        "Final synthesized answer with recommendations",
                    ],
                    "assumptions": ["Team follows basic AWS security guidelines"],
                    "evidence_quotes": [
                        {"text": "We use AWS for everything", "location": "segment 3", "relevance": "indirect"},
                    ],
                    "related_insights": [{"insight_type": "service", "content": "Uses AWS services"}],
                    "requires_attention": ["IAM strategy needs explicit discussion"],
                },
                {
                    "question_id": "rel_q5",
                    "pillar": "REL",
                    "question_text": "How do you test disaster recovery?",
                    "synthesized_answer": "The team acknowledges the need for DR testing...",
                    "confidence": 0.60,
                    "confidence_justification": "Medium confidence - partial evidence available",
                    "synthesis_method": "EVIDENCE_BASED",
                    "reasoning_chain": [
                        "DR was mentioned but no formal testing",
                        "Evidence of multi-AZ suggests some resilience thinking",
                        "Combined evidence with best practices",
                        "Synthesized answer recommending DR testing cadence",
                    ],
                    "assumptions": [],
                    "evidence_quotes": [
                        {"text": "We haven't formalized our DR strategy yet", "location": "segment 8", "relevance": "direct"},
                    ],
                    "related_insights": [],
                    "requires_attention": ["DR testing plan needed"],
                },
            ],
            "agent": "answer_synthesis",
        },
        # Step 6: Auto-populate
        "auto_populate": {
            "session_id": "test-session-001",
            "validated_count": 2,
            "synthesized_count": 2,
            "total_count": 4,
            "merged": True,
            "all_answers": [
                {
                    "question_id": "rel_q1",
                    "question_text": "How do you design for high availability?",
                    "pillar": "REL",
                    "answer_content": "Multi-AZ deployment across all production workloads",
                    "source": "transcript",
                    "confidence": 0.92,
                },
                {
                    "question_id": "ops_q3",
                    "question_text": "How do you manage database backups?",
                    "pillar": "OPS",
                    "answer_content": "Using Amazon RDS with automated daily backups",
                    "source": "transcript",
                    "confidence": 0.65,
                },
                {
                    "question_id": "sec_q1",
                    "question_text": "How do you manage IAM credentials?",
                    "pillar": "SEC",
                    "answer_content": "Based on the discussion, the team should implement IAM best practices...",
                    "source": "AI_SYNTHESIZED",
                    "confidence": 0.45,
                    "synthesis_method": "INFERENCE",
                    "reasoning_chain": ["Step 1", "Step 2"],
                    "evidence_quotes": [{"text": "quote", "location": "loc", "relevance": "rel"}],
                },
                {
                    "question_id": "rel_q5",
                    "question_text": "How do you test disaster recovery?",
                    "pillar": "REL",
                    "answer_content": "The team acknowledges the need for DR testing...",
                    "source": "AI_SYNTHESIZED",
                    "confidence": 0.60,
                    "synthesis_method": "EVIDENCE_BASED",
                    "reasoning_chain": ["Step 1", "Step 2"],
                    "evidence_quotes": [],
                },
            ],
        },
        # Step 7: Scoring
        "scoring": {
            "session_id": "test-session-001",
            "total_answers": 4,
            "scored_answers": [
                {
                    "question_id": "rel_q1",
                    "question_text": "How do you design for high availability?",
                    "pillar": "REL",
                    "answer_content": "Multi-AZ deployment",
                    "source": "transcript",
                    "criticality": "high",
                    "confidence_score": 0.92,
                    "completeness_score": 0.85,
                    "compliance_score": 0.90,
                    "composite_score": 88,
                    "grade": "B",
                    "best_practices_met": ["Multi-AZ deployment", "Automated failover"],
                    "best_practices_missing": ["Chaos engineering testing"],
                    "hri_indicators": [],
                    "rank_priority": 20,
                },
                {
                    "question_id": "ops_q3",
                    "question_text": "How do you manage database backups?",
                    "pillar": "OPS",
                    "answer_content": "RDS automated backups",
                    "source": "transcript",
                    "criticality": "medium",
                    "confidence_score": 0.65,
                    "completeness_score": 0.60,
                    "compliance_score": 0.70,
                    "composite_score": 65,
                    "grade": "C",
                    "best_practices_met": ["Automated backups"],
                    "best_practices_missing": ["Cross-region backup", "Backup testing"],
                    "hri_indicators": [],
                    "rank_priority": 40,
                },
                {
                    "question_id": "sec_q1",
                    "question_text": "How do you manage IAM credentials?",
                    "pillar": "SEC",
                    "answer_content": "Synthesized answer...",
                    "source": "AI_SYNTHESIZED",
                    "criticality": "critical",
                    "confidence_score": 0.45,
                    "completeness_score": 0.30,
                    "compliance_score": 0.40,
                    "composite_score": 38,
                    "grade": "F",
                    "best_practices_met": [],
                    "best_practices_missing": ["IAM rotation", "MFA", "Least privilege"],
                    "hri_indicators": ["No IAM strategy documented"],
                    "rank_priority": 1,
                },
                {
                    "question_id": "rel_q5",
                    "question_text": "How do you test disaster recovery?",
                    "pillar": "REL",
                    "answer_content": "DR testing needed...",
                    "source": "AI_SYNTHESIZED",
                    "criticality": "high",
                    "confidence_score": 0.60,
                    "completeness_score": 0.40,
                    "compliance_score": 0.50,
                    "composite_score": 50,
                    "grade": "D",
                    "best_practices_met": [],
                    "best_practices_missing": ["Regular DR drills", "RTO/RPO targets"],
                    "hri_indicators": [],
                    "rank_priority": 10,
                },
            ],
            "review_queues": {
                "critical_review": [{"question_id": "sec_q1", "grade": "F"}],
                "needs_improvement": [{"question_id": "rel_q5", "grade": "D"}],
                "suggested_review": [{"question_id": "ops_q3", "grade": "C"}],
                "auto_approved": [{"question_id": "rel_q1", "grade": "B"}],
                "summary": {"total": 4, "critical": 1, "with_hri": 1, "auto_approved_pct": 25.0},
            },
            "scores": {
                "overall_score": 0.60,
                "grade": "C",
                "pillar_scores": {
                    "REL": {"score": 0.69, "num_answers": 2, "avg_composite": 69.0},
                    "OPS": {"score": 0.65, "num_answers": 1, "avg_composite": 65.0},
                    "SEC": {"score": 0.38, "num_answers": 1, "avg_composite": 38.0},
                },
                "pillar_coverage": {
                    "REL": {"answered": 2, "coverage_percentage": 30.0},
                    "OPS": {"answered": 1, "coverage_percentage": 10.0},
                    "SEC": {"answered": 1, "coverage_percentage": 10.0},
                },
                "grade_distribution": {"A": 0, "B": 1, "C": 1, "D": 1, "F": 1},
                "total_scored": 4,
            },
            "agent": "scoring",
        },
        # Step 8: Report
        "report": {
            "session_id": "test-session-001",
            "report": {
                "executive_summary": {
                    "workload_summary": {
                        "total_questions": 30,
                        "answered_questions": 4,
                        "unanswered_questions": 26,
                    },
                    "risk_summary": {"HIGH": 2, "MEDIUM": 1, "LOW": 1},
                    "pillar_coverage": {"REL": 30.0, "OPS": 10.0, "SEC": 10.0},
                },
                "pillar_analysis": [
                    {
                        "pillar_id": "REL",
                        "pillar_name": "Reliability",
                        "questions_answered": 2,
                        "risk_counts": {"HIGH": 1, "MEDIUM": 0, "LOW": 1},
                        "questions": [
                            {
                                "question_id": "rel_q1",
                                "question_text": "How do you design for HA?",
                                "risk_level": "LOW",
                                "answer": "Multi-AZ deployment",
                            },
                        ],
                    },
                ],
                "high_risk_issues": [
                    {
                        "question_id": "sec_q1",
                        "question_text": "How do you manage IAM credentials?",
                        "pillar_id": "SEC",
                        "risk_level": "HIGH",
                        "issue": "No IAM strategy documented",
                        "improvement_plan": ["Implement IAM rotation", "Enable MFA"],
                    },
                ],
                "remediation_roadmap": {
                    "improvement_plan": {
                        "high_priority": [
                            {
                                "question_id": "sec_q1",
                                "pillar_id": "SEC",
                                "risk_level": "HIGH",
                                "recommendation": "Implement IAM best practices immediately",
                            },
                        ],
                        "medium_priority": [],
                        "low_priority": [],
                    },
                },
            },
            "metadata": {
                "generated_at": "2026-02-18T12:00:00Z",
                "version": "1.0",
                "agent": "report",
            },
            "file_path": "/tmp/reports/test_report.json",
            "download_url": "https://s3.amazonaws.com/bucket/report.json",
            "s3_key": "reports/test_report.json",
        },
        # Step 9: WA Workload
        "wa_workload": {
            "workload_id": "wl-abc123",
            "workload_name": "Test-Assessment",
            "status": "created",
            "console_url": "https://console.aws.amazon.com/wellarchitected/workload/wl-abc123",
            "download_url": "https://s3.amazonaws.com/bucket/wa_report.pdf",
            "download_url_expires_in": 86400,
            "s3_bucket": "wafr-bucket",
            "s3_key": "reports/wa_report.pdf",
            "report_file": "/tmp/wa_report.pdf",
        },
    },
}


# ============================================================================
# Test counters
# ============================================================================

_pass_count = 0
_fail_count = 0
_test_names = []


def _assert(condition, test_name, detail=""):
    global _pass_count, _fail_count
    _test_names.append(test_name)
    if condition:
        _pass_count += 1
        print(f"  PASS: {test_name}")
    else:
        _fail_count += 1
        print(f"  FAIL: {test_name} {f'-- {detail}' if detail else ''}")


# ============================================================================
# TEST SUITE 1: _extract_questions_data - Complete field coverage
# ============================================================================

def test_extract_full_data():
    """Test that _extract_questions_data returns ALL expected fields from full results."""
    print("\n=== TEST SUITE 1: _extract_questions_data - Full Field Coverage ===")

    data = _extract_questions_data(FULL_ORCHESTRATOR_RESULTS)

    # --- Top-level keys ---
    expected_keys = [
        "questions_by_pillar", "total_mappings",
        "insights", "total_insights",
        "gaps", "total_gaps",
        "synthesized_answers", "total_synthesized",
        "pillar_coverage",
        "confidence_summary", "approved_answers", "review_needed",
        "clarification_needed", "all_validations",
        "scored_answers", "review_queues", "scores",
        "report",
        "all_answers",
        "processing_time", "errors",
    ]
    for key in expected_keys:
        _assert(key in data, f"Top-level key '{key}' present", f"Missing from result")

    # --- Counts ---
    _assert(data["total_mappings"] == 2, "total_mappings == 2", f"Got {data['total_mappings']}")
    _assert(data["total_insights"] == 3, "total_insights == 3", f"Got {data['total_insights']}")
    _assert(data["total_gaps"] == 2, "total_gaps == 2", f"Got {data['total_gaps']}")
    _assert(data["total_synthesized"] == 2, "total_synthesized == 2", f"Got {data['total_synthesized']}")

    # --- Questions by pillar ---
    qbp = data["questions_by_pillar"]
    _assert("REL" in qbp, "REL pillar present in questions_by_pillar")
    _assert("OPS" in qbp, "OPS pillar present in questions_by_pillar")
    _assert("SEC" in qbp, "SEC pillar (from synthesized) present in questions_by_pillar")
    # REL should have: 1 mapping + 1 synthesized = 2
    _assert(len(qbp.get("REL", [])) == 2, "REL has 2 entries (1 mapped + 1 synthesized)", f"Got {len(qbp.get('REL', []))}")

    # Mapping entry fields
    rel_mapped = [q for q in qbp["REL"] if q.get("source") == "transcript"]
    _assert(len(rel_mapped) == 1, "1 transcript-sourced entry in REL")
    if rel_mapped:
        m = rel_mapped[0]
        _assert(m.get("question_id") == "rel_q1", "question_id correct")
        _assert(m.get("answer_coverage") == "complete", "answer_coverage present")
        _assert(m.get("source_insight") != "", "source_insight present")
        _assert(m.get("lens_alias") == "wellarchitected", "lens_alias present")

    # --- Insights ---
    _assert(len(data["insights"]) == 3, "3 insights extracted")
    ins0 = data["insights"][0]
    _assert(ins0.get("insight_type") == "decision", "First insight type is 'decision'")
    _assert(ins0.get("confidence") == 0.95, "Insight confidence preserved", f"Got {ins0.get('confidence')}")
    _assert(ins0.get("segment_index") == 2, "Insight segment_index preserved")
    _assert(isinstance(ins0.get("lens_relevance"), list), "Insight lens_relevance is a list")
    _assert(len(ins0.get("lens_relevance", [])) == 2, "Insight lens_relevance has 2 items")

    # --- Gaps ---
    _assert(len(data["gaps"]) == 2, "2 gaps extracted")
    gap0 = data["gaps"][0]
    _assert(gap0.get("criticality") == "critical", "Gap criticality correct")
    _assert(gap0.get("context_hint") != "", "Gap context_hint present")
    _assert(gap0.get("relevance_method") == "claude", "Gap relevance_method present")

    # --- Synthesized answers ---
    _assert(len(data["synthesized_answers"]) == 2, "2 synthesized answers")
    sa0 = data["synthesized_answers"][0]
    _assert(sa0.get("confidence_justification") != "", "confidence_justification present")
    _assert(sa0.get("synthesis_method") == "INFERENCE", "synthesis_method correct")
    _assert(isinstance(sa0.get("reasoning_chain"), list), "reasoning_chain is a list")
    _assert(len(sa0.get("reasoning_chain", [])) == 4, "reasoning_chain has 4 steps")
    _assert(isinstance(sa0.get("assumptions"), list), "assumptions is a list")
    _assert(isinstance(sa0.get("evidence_quotes"), list), "evidence_quotes is a list")
    _assert(isinstance(sa0.get("requires_attention"), list), "requires_attention is a list")
    _assert(len(sa0.get("requires_attention", [])) == 1, "requires_attention has 1 item")

    # --- Confidence ---
    cs = data["confidence_summary"]
    _assert(cs.get("total_answers") == 2, "confidence_summary.total_answers == 2")
    _assert(cs.get("high_confidence") == 1, "confidence_summary.high_confidence == 1")
    _assert(cs.get("average_score") == 0.78, "confidence_summary.average_score == 0.78")
    _assert(cs.get("overall_readiness") == "review_required", "confidence_summary.overall_readiness correct")
    _assert(len(data["approved_answers"]) == 1, "1 approved answer")
    _assert(len(data["review_needed"]) == 1, "1 review_needed answer")
    _assert(len(data["clarification_needed"]) == 0, "0 clarification_needed")
    _assert(len(data["all_validations"]) == 2, "2 all_validations")

    # Validation entry fields
    val0 = data["approved_answers"][0]
    _assert(val0.get("confidence_score") == 0.92, "approved answer confidence_score")
    _assert(val0.get("evidence_verified") is True, "approved answer evidence_verified")
    _assert(isinstance(val0.get("issues"), list), "approved answer issues is a list")

    # --- Scoring ---
    _assert(len(data["scored_answers"]) == 4, "4 scored answers")
    sc0 = data["scored_answers"][0]
    _assert(sc0.get("composite_score") == 88, "First scored answer composite_score == 88")
    _assert(sc0.get("grade") == "B", "First scored answer grade == B")
    _assert(isinstance(sc0.get("best_practices_met"), list), "best_practices_met is a list")
    _assert(isinstance(sc0.get("best_practices_missing"), list), "best_practices_missing is a list")
    _assert(isinstance(sc0.get("hri_indicators"), list), "hri_indicators is a list")
    _assert(sc0.get("rank_priority") == 20, "rank_priority present")

    # Scored answer with HRI
    sc_sec = [s for s in data["scored_answers"] if s.get("question_id") == "sec_q1"]
    _assert(len(sc_sec) == 1 and len(sc_sec[0].get("hri_indicators", [])) == 1, "SEC answer has HRI indicator")

    # Review queues
    rq = data["review_queues"]
    _assert(isinstance(rq.get("critical_review"), list), "review_queues.critical_review is a list")
    _assert(len(rq.get("critical_review", [])) == 1, "1 critical review item")
    _assert(isinstance(rq.get("summary"), dict), "review_queues.summary is a dict")

    # Scores
    sc = data["scores"]
    _assert(sc.get("overall_score") == 0.60, "scores.overall_score == 0.60", f"Got {sc.get('overall_score')}")
    _assert(sc.get("grade") == "C", "scores.grade == C")
    _assert("REL" in sc.get("pillar_scores", {}), "REL in pillar_scores")
    _assert(sc.get("grade_distribution", {}).get("F") == 1, "grade_distribution.F == 1")
    _assert(sc.get("total_scored") == 4, "scores.total_scored == 4")

    # --- Report ---
    rpt = data["report"]
    _assert(isinstance(rpt.get("executive_summary"), dict), "report.executive_summary is a dict")
    _assert(isinstance(rpt.get("pillar_analysis"), list), "report.pillar_analysis is a list")
    _assert(len(rpt.get("pillar_analysis", [])) == 1, "1 pillar analysis entry")
    _assert(isinstance(rpt.get("high_risk_issues"), list), "report.high_risk_issues is a list")
    _assert(len(rpt.get("high_risk_issues", [])) == 1, "1 high risk issue")
    _assert(isinstance(rpt.get("remediation_roadmap"), dict), "report.remediation_roadmap is a dict")
    _assert(rpt.get("download_url") != "", "report.download_url present")
    _assert(rpt.get("s3_key") != "", "report.s3_key present")

    # HRI detail
    hri = rpt["high_risk_issues"][0]
    _assert(hri.get("pillar_id") == "SEC", "HRI pillar_id correct")
    _assert(isinstance(hri.get("improvement_plan"), list), "HRI improvement_plan is a list")

    # --- All Answers (merged) ---
    _assert(len(data["all_answers"]) == 4, "4 total merged answers", f"Got {len(data['all_answers'])}")
    synth_answers = [a for a in data["all_answers"] if a.get("source") == "AI_SYNTHESIZED"]
    _assert(len(synth_answers) == 2, "2 AI_SYNTHESIZED answers in all_answers")

    # --- Processing time ---
    pt = data["processing_time"]
    _assert(pt.get("total") == 42.1, "processing_time.total preserved")
    _assert("understanding" in pt, "processing_time.understanding present")

    # --- Errors ---
    _assert(isinstance(data["errors"], list), "errors is a list")
    _assert(len(data["errors"]) == 0, "0 errors for successful run")


# ============================================================================
# TEST SUITE 2: Edge cases
# ============================================================================

def test_edge_cases():
    """Test _extract_questions_data with various malformed inputs."""
    print("\n=== TEST SUITE 2: Edge Cases ===")

    # Empty dict
    data = _extract_questions_data({})
    _assert(data["questions_by_pillar"] == {}, "Empty dict → empty questions_by_pillar")
    _assert(data["total_mappings"] == 0, "Empty dict → total_mappings == 0")

    # None input
    data = _extract_questions_data(None)
    _assert(data["questions_by_pillar"] == {}, "None → empty questions_by_pillar")

    # String input
    data = _extract_questions_data("not a dict")
    _assert(data["total_insights"] == 0, "String → total_insights == 0")

    # steps = None
    data = _extract_questions_data({"steps": None})
    _assert(data["gaps"] == [], "steps=None → empty gaps")

    # steps with non-dict values
    data = _extract_questions_data({"steps": {"mapping": "not a dict", "understanding": 42}})
    _assert(data["insights"] == [], "Non-dict step → empty insights")

    # Mappings with non-dict entries
    data = _extract_questions_data({"steps": {"mapping": {"mappings": [None, "bad", 123, {"pillar": "X"}]}}})
    _assert(len(data["questions_by_pillar"].get("X", [])) == 1, "Filters out non-dict mapping entries")

    # Confidence with missing sub-fields
    data = _extract_questions_data({"steps": {"confidence": {"summary": None, "approved_answers": None}}})
    _assert(data["confidence_summary"] == {}, "None summary → empty confidence_summary")
    _assert(data["approved_answers"] == [], "None approved_answers → empty list")

    # Scoring with missing scores
    data = _extract_questions_data({"steps": {"scoring": {"scores": None, "scored_answers": None, "review_queues": None}}})
    _assert(data["scores"]["overall_score"] == 0.0, "None scores → default scores")
    _assert(data["scored_answers"] == [], "None scored_answers → empty list")

    # Report with missing report
    data = _extract_questions_data({"steps": {"report": {"report": None}}})
    _assert(data["report"] == {"download_url": "", "s3_key": "", "file_path": ""}, "None report → minimal report dict")

    # Auto-populate with non-list all_answers
    data = _extract_questions_data({"steps": {"auto_populate": {"all_answers": "not a list"}}})
    _assert(data["all_answers"] == [], "Non-list all_answers → empty list")


# ============================================================================
# TEST SUITE 3: JSON serializability
# ============================================================================

def test_json_serializability():
    """Test that the full extracted data is JSON-serializable."""
    print("\n=== TEST SUITE 3: JSON Serializability ===")

    data = _extract_questions_data(FULL_ORCHESTRATOR_RESULTS)

    try:
        serialized = json.dumps(data, default=str)
        _assert(True, "Full data is JSON-serializable")
        parsed = json.loads(serialized)
        _assert(isinstance(parsed, dict), "Parsed JSON is a dict")
        _assert(len(parsed["scored_answers"]) == 4, "scored_answers survives JSON round-trip")
    except Exception as e:
        _assert(False, f"JSON serialization failed: {e}")

    # Test with datetime objects (shouldn't exist but safety check)
    from datetime import datetime
    weird_results = {
        "steps": {
            "understanding": {"insights": [{"insight_type": "test", "content": "test", "timestamp": datetime.now()}]},
        },
        "processing_time": {"total": datetime.now()},
    }
    data = _extract_questions_data(weird_results)
    try:
        json.dumps(data, default=str)
        _assert(True, "Data with datetime objects is JSON-serializable via default=str")
    except Exception as e:
        _assert(False, f"JSON serialization with datetime failed: {e}")


# ============================================================================
# TEST SUITE 4: _extract_pillar_scores
# ============================================================================

def test_pillar_scores():
    """Test _extract_pillar_scores with various inputs."""
    print("\n=== TEST SUITE 4: _extract_pillar_scores ===")

    scores = _extract_pillar_scores(FULL_ORCHESTRATOR_RESULTS)
    _assert(scores["overall_score"] == 0.60, "overall_score == 0.60")
    _assert(scores["grade"] == "C", "grade == C")
    _assert("REL" in scores["pillar_scores"], "REL in pillar_scores")

    # Empty results
    scores = _extract_pillar_scores({})
    _assert(scores["overall_score"] == 0.0, "Empty results → 0.0")
    _assert(scores["grade"] == "N/A", "Empty results → N/A")

    # Missing scoring step
    scores = _extract_pillar_scores({"steps": {}})
    _assert(scores["overall_score"] == 0.0, "No scoring step → 0.0")


# ============================================================================
# TEST SUITE 5: _extract_assessment_summary
# ============================================================================

def test_assessment_summary():
    """Test _extract_assessment_summary with full results."""
    print("\n=== TEST SUITE 5: _extract_assessment_summary ===")

    summary = _extract_assessment_summary(
        FULL_ORCHESTRATOR_RESULTS,
        session_id="test-001",
        client_name="Test Corp",
        environment="PRODUCTION",
    )

    _assert(summary["session_id"] == "test-001", "session_id correct")
    _assert(summary["client_name"] == "Test Corp", "client_name correct")
    _assert(summary["total_questions"] == 30, "total_questions == 30", f"Got {summary.get('total_questions')}")
    _assert(summary["answered_questions"] == 2, "answered_questions == 2 (from mapping)", f"Got {summary.get('answered_questions')}")
    _assert(summary["insights_count"] == 3, "insights_count == 3")
    _assert(summary["gaps_count"] == 2, "gaps_count == 2")
    _assert(summary.get("workload_id") == "wl-abc123", "workload_id from wa_workload")
    _assert(summary.get("download_url") is not None, "download_url present")


# ============================================================================
# TEST SUITE 6: format_sse_event
# ============================================================================

def test_sse_event_format():
    """Test SSE event formatting."""
    print("\n=== TEST SUITE 6: format_sse_event ===")

    event = format_sse_event("test_event", {"key": "value"})
    _assert(event["event"] == "test_event", "event type correct")
    _assert(event["data"]["key"] == "value", "data preserved")
    _assert("timestamp" in event, "timestamp present")
    _assert(event["timestamp"].endswith("Z"), "timestamp ends with Z")

    # JSON-serializable
    try:
        json.dumps(event)
        _assert(True, "SSE event is JSON-serializable")
    except Exception:
        _assert(False, "SSE event is NOT JSON-serializable")


# ============================================================================
# TEST SUITE 7: _sanitize_text
# ============================================================================

def test_sanitize_text():
    """Test XSS sanitization."""
    print("\n=== TEST SUITE 7: _sanitize_text ===")

    _assert(_sanitize_text("<script>alert('xss')</script>Hello") == "Hello", "Script tags removed")
    _assert(_sanitize_text("<b>Bold</b>") == "Bold", "HTML tags removed, content kept")
    _assert(_sanitize_text("Normal text") == "Normal text", "Normal text unchanged")
    _assert(_sanitize_text(None) == "", "None → empty string")
    _assert(_sanitize_text(123) == "123", "Number → string")


# ============================================================================
# TEST SUITE 8: _safe_json_serializable
# ============================================================================

def test_safe_json_serializable():
    """Test safe JSON serialization fallback."""
    print("\n=== TEST SUITE 8: _safe_json_serializable ===")

    _assert(_safe_json_serializable(None) is None, "None preserved")
    _assert(_safe_json_serializable(42) == 42, "Int preserved")
    _assert(_safe_json_serializable("hello") == "hello", "String preserved")
    _assert(_safe_json_serializable({"a": 1}) == {"a": 1}, "Dict preserved")
    _assert(_safe_json_serializable([1, 2]) == [1, 2], "List preserved")

    # Long string truncation
    long_str = "x" * 60000
    result = _safe_json_serializable(long_str)
    _assert(len(result) == 50000, "Long string truncated to 50000")

    # Depth limit
    deep = {"a": {"b": {"c": {"d": {"e": "deep"}}}}}
    result = _safe_json_serializable(deep, max_depth=2)
    _assert(isinstance(result["a"]["b"], str), "Deep nesting truncated to string at depth limit")

    # Custom objects
    class CustomObj:
        pass
    result = _safe_json_serializable(CustomObj())
    _assert(isinstance(result, str), "Custom object → string")


# ============================================================================
# TEST SUITE 9: Complete event payload simulation
# ============================================================================

def test_complete_event_payload():
    """Simulate what the complete event would contain and verify all fields."""
    print("\n=== TEST SUITE 9: Complete Event Payload Simulation ===")

    questions_data = _extract_questions_data(FULL_ORCHESTRATOR_RESULTS)
    assessment_summary = _extract_assessment_summary(
        FULL_ORCHESTRATOR_RESULTS, "test-001", "Test Corp", "PRODUCTION"
    )
    wa_workload_data = FULL_ORCHESTRATOR_RESULTS["steps"].get("wa_workload", {})

    scores = questions_data.get("scores") or assessment_summary.get("scores") or {}

    # Build the same payload the entrypoint would
    complete_payload = {
        "session_id": "test-001",
        "status": FULL_ORCHESTRATOR_RESULTS.get("status"),
        "summary": FULL_ORCHESTRATOR_RESULTS.get("summary", {}),
        "processing_time": questions_data.get("processing_time", {}),
        "errors": questions_data.get("errors", []),
        "progress_percentage": 100,
        "workload_id": wa_workload_data.get("workload_id"),
        "console_url": wa_workload_data.get("console_url"),
        "download_url": wa_workload_data.get("download_url"),
        "scores": scores,
        "overall_score": scores.get("overall_score", 0.0),
        "grade": scores.get("grade", "N/A"),
        "pillar_scores": scores.get("pillar_scores", {}),
        "grade_distribution": scores.get("grade_distribution", {}),
        "questions_by_pillar": questions_data.get("questions_by_pillar", {}),
        "insights": questions_data.get("insights", []),
        "gaps": questions_data.get("gaps", []),
        "synthesized_answers": questions_data.get("synthesized_answers", []),
        "confidence_summary": questions_data.get("confidence_summary", {}),
        "approved_answers": questions_data.get("approved_answers", []),
        "review_needed": questions_data.get("review_needed", []),
        "scored_answers": questions_data.get("scored_answers", []),
        "review_queues": questions_data.get("review_queues", {}),
        "report": questions_data.get("report", {}),
        "all_answers": questions_data.get("all_answers", []),
    }

    # Verify JSON serializability
    try:
        serialized = json.dumps(complete_payload, default=str)
        size_kb = len(serialized) / 1024
        _assert(True, f"Complete payload JSON-serializable ({size_kb:.1f} KB)")
    except Exception as e:
        _assert(False, f"Complete payload NOT JSON-serializable: {e}")

    # Verify all critical fields exist and are non-empty
    _assert(complete_payload["status"] == "completed", "status is completed")
    _assert(complete_payload["workload_id"] == "wl-abc123", "workload_id present")
    _assert(complete_payload["overall_score"] == 0.60, "overall_score present")
    _assert(complete_payload["grade"] == "C", "grade present")
    _assert(len(complete_payload["questions_by_pillar"]) > 0, "questions_by_pillar non-empty")
    _assert(len(complete_payload["insights"]) > 0, "insights non-empty")
    _assert(len(complete_payload["gaps"]) > 0, "gaps non-empty")
    _assert(len(complete_payload["synthesized_answers"]) > 0, "synthesized_answers non-empty")
    _assert(len(complete_payload["scored_answers"]) > 0, "scored_answers non-empty")
    _assert(len(complete_payload["all_answers"]) > 0, "all_answers non-empty")
    _assert(isinstance(complete_payload["report"], dict), "report is a dict")
    _assert(len(complete_payload["report"].get("high_risk_issues", [])) > 0, "report has HRI data")
    _assert(isinstance(complete_payload["confidence_summary"], dict), "confidence_summary present")
    _assert(complete_payload["confidence_summary"].get("average_score") == 0.78, "confidence avg_score present")


# ============================================================================
# RUN ALL TESTS
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("COMPREHENSIVE AGENTCORE ENTRYPOINT TESTS")
    print("=" * 70)

    test_extract_full_data()
    test_edge_cases()
    test_json_serializability()
    test_pillar_scores()
    test_assessment_summary()
    test_sse_event_format()
    test_sanitize_text()
    test_safe_json_serializable()
    test_complete_event_payload()

    print("\n" + "=" * 70)
    print(f"RESULTS: {_pass_count} passed, {_fail_count} failed out of {_pass_count + _fail_count} tests")
    print("=" * 70)

    if _fail_count > 0:
        print("\nFAILED TESTS:")
        for i, name in enumerate(_test_names):
            # We'd need to track failures separately for a clean list
            pass
        sys.exit(1)
    else:
        print("\nALL TESTS PASSED!")
        sys.exit(0)
