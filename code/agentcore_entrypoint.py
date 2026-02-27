"""
AgentCore Entrypoint for WAFR Orchestrator.

Deploys WAFR multi-agent pipeline to AWS Bedrock AgentCore with SSE streaming
for real-time progress updates during assessment processing.
"""

import asyncio
import html
import json
import logging
import os
import re
import sys
import time
import traceback
from datetime import datetime
from typing import Any, AsyncGenerator, Dict, List, Optional

from bedrock_agentcore.runtime import BedrockAgentCoreApp

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Initialize AgentCore app
app = BedrockAgentCoreApp()


# =============================================================================
# Input Sanitization
# =============================================================================

def _sanitize_text(text: str) -> str:
    """Strip dangerous HTML/script tags from user-supplied text."""
    if not isinstance(text, str):
        return str(text) if text is not None else ""
    # Remove <script> tags and their content
    text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.IGNORECASE | re.DOTALL)
    # Remove remaining HTML tags (but keep content)
    text = re.sub(r"<[^>]+>", "", text)
    return text


def _safe_json_serializable(obj: Any, max_depth: int = 4) -> Any:
    """Convert an object to a JSON-serializable structure, truncating large values."""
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


# =============================================================================
# S3 Session Persistence
# =============================================================================

def _get_s3_client():
    """Lazy-initialize S3 client."""
    try:
        import boto3
        return boto3.client("s3", region_name="us-east-1")
    except Exception as e:
        logger.warning(f"Failed to create S3 client: {e}")
        return None


def _get_s3_bucket() -> str:
    """Get S3 bucket name from env or default."""
    return os.environ.get(
        "S3_BUCKET",
        "wafr-agent-production-artifacts-842387632939",
    )


# =============================================================================
# S3-backed Review Storage for HITL persistence across invocations
# =============================================================================

class S3ReviewStorage:
    """
    S3-backed storage for ReviewOrchestrator sessions.

    Persists review sessions to S3 so they survive across Lambda/AgentCore
    invocations.  Path: sessions/{session_id}/review_session.json
    """

    def __init__(self):
        self._s3 = None
        self._bucket = None

    @property
    def s3(self):
        if self._s3 is None:
            self._s3 = _get_s3_client()
        return self._s3

    @property
    def bucket(self):
        if self._bucket is None:
            self._bucket = _get_s3_bucket()
        return self._bucket

    def save_session(self, data: Dict[str, Any]) -> bool:
        """Save review session to S3."""
        if not self.s3:
            logger.warning("[S3ReviewStorage] S3 client unavailable")
            return False
        session_id = data.get("session_id", "unknown")
        # Strip the 'review-' prefix to align with the assessment session folder
        folder_id = session_id.replace("review-", "") if session_id.startswith("review-") else session_id
        key = f"sessions/{folder_id}/review_session.json"
        try:
            self.s3.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=json.dumps(data, default=str),
                ContentType="application/json",
                Metadata={"session_id": session_id, "type": "review_session"},
            )
            logger.info(f"[S3ReviewStorage] Saved review session to s3://{self.bucket}/{key}")
            return True
        except Exception as e:
            logger.error(f"[S3ReviewStorage] Failed to save session {session_id}: {e}", exc_info=True)
            return False

    def load_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Load review session from S3."""
        if not self.s3:
            return None
        folder_id = session_id.replace("review-", "") if session_id.startswith("review-") else session_id
        key = f"sessions/{folder_id}/review_session.json"
        try:
            resp = self.s3.get_object(Bucket=self.bucket, Key=key)
            data = json.loads(resp["Body"].read().decode("utf-8"))
            logger.info(f"[S3ReviewStorage] Loaded review session from s3://{self.bucket}/{key}")
            return data
        except Exception as e:
            logger.debug(f"[S3ReviewStorage] No review session at {key}: {e}")
            return None

    def update_item(self, session_id: str, review_id: str, item_data: Dict[str, Any]) -> bool:
        """Update a single item within a review session (reload, patch, save)."""
        data = self.load_session(session_id)
        if not data:
            return False
        items = data.get("items", [])
        for i, item in enumerate(items):
            if item.get("review_id") == review_id:
                items[i] = item_data
                break
        data["items"] = items
        return self.save_session(data)


def _get_review_storage() -> Optional[S3ReviewStorage]:
    """Create S3ReviewStorage if S3 is available."""
    try:
        storage = S3ReviewStorage()
        if storage.s3:
            return storage
    except Exception as e:
        logger.warning(f"Failed to create S3ReviewStorage: {e}")
    return None


def _extract_pillar_scores(results: Dict[str, Any]) -> Dict[str, Any]:
    """Extract pillar-level scores from orchestrator results."""
    pillar_scores = {}
    overall_score = 0.0
    grade = "N/A"

    steps = results.get("steps", {})
    scoring = steps.get("scoring", {})
    if isinstance(scoring, dict):
        scores = scoring.get("scores", {})
        if isinstance(scores, dict):
            overall_score = scores.get("overall_score", 0.0)
            try:
                overall_score = float(overall_score)
            except (TypeError, ValueError):
                overall_score = 0.0

            grade = scores.get("grade")
            if not grade or grade == "None":
                # Derive from overall_score
                if overall_score >= 0.9:
                    grade = "A"
                elif overall_score >= 0.8:
                    grade = "B"
                elif overall_score >= 0.7:
                    grade = "C"
                elif overall_score >= 0.5:
                    grade = "D"
                elif overall_score > 0:
                    grade = "F"
                else:
                    grade = "N/A"

            # Extract per-pillar scores
            pillar_data = scores.get("pillar_scores", {})
            if isinstance(pillar_data, dict):
                pillar_scores = pillar_data
            else:
                # Try alternate format
                for key, val in scores.items():
                    if key not in ("overall_score", "grade", "total_answers", "authenticity_score"):
                        if isinstance(val, (int, float)):
                            pillar_scores[key] = val
                        elif isinstance(val, dict) and "score" in val:
                            pillar_scores[key] = val["score"]

    return {
        "overall_score": overall_score,
        "grade": grade,
        "pillar_scores": pillar_scores,
    }


def _extract_questions_data(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract ALL detailed data from orchestrator results for the frontend.

    Returns every field the frontend could ever need so there is zero scope
    for "missing data" issues.  Guaranteed to return a valid dict even if
    the results are malformed.
    """
    _empty: Dict[str, Any] = {
        # Mappings / questions
        "questions_by_pillar": {},
        "total_mappings": 0,
        # Insights
        "insights": [],
        "total_insights": 0,
        # Gaps
        "gaps": [],
        "total_gaps": 0,
        # Synthesized answers
        "synthesized_answers": [],
        "total_synthesized": 0,
        # Pillar coverage
        "pillar_coverage": {},
        # Confidence validation
        "confidence_summary": {},
        "approved_answers": [],
        "review_needed": [],
        "clarification_needed": [],
        "all_validations": [],
        # Scoring
        "scored_answers": [],
        "review_queues": {},
        "scores": {"overall_score": 0.0, "grade": "N/A", "pillar_scores": {}, "grade_distribution": {}},
        # Report
        "report": {},
        # Auto-populate (merged answers)
        "all_answers": [],
        # Processing metadata
        "processing_time": {},
        "errors": [],
    }

    try:
        if not isinstance(results, dict):
            logger.warning("[_extract_questions_data] results is not a dict")
            return _empty

        steps = results.get("steps") or {}
        if not isinstance(steps, dict):
            logger.warning("[_extract_questions_data] steps is not a dict")
            return _empty

        # ================================================================
        # 1. MAPPINGS  (answered questions grouped by pillar)
        # ================================================================
        questions_by_pillar: Dict[str, List[Dict[str, Any]]] = {}
        raw_mappings: list = []
        mapping_step = steps.get("mapping")
        if isinstance(mapping_step, dict):
            raw_mappings = mapping_step.get("mappings") or []
        if not isinstance(raw_mappings, list):
            raw_mappings = []

        for m in raw_mappings:
            if not isinstance(m, dict):
                continue
            pillar = str(m.get("pillar", "UNKNOWN"))
            entry = {
                "question_id": str(m.get("question_id", "")),
                "question_text": str(m.get("question_text", "")),
                "pillar": pillar,
                "answer_content": str(m.get("answer_content", "")),
                "answer_coverage": str(m.get("answer_coverage", "partial")),
                "evidence_quote": str(m.get("evidence_quote", "")),
                "relevance_score": m.get("relevance_score", 0),
                "source_insight": str(m.get("source_insight", "")),
                "lens_alias": str(m.get("lens_alias", "wellarchitected")),
                "source": "transcript",
            }
            questions_by_pillar.setdefault(pillar, []).append(entry)

        # ================================================================
        # 2. SYNTHESIZED ANSWERS  (AI-generated for gap questions)
        # ================================================================
        synth_list: list = []
        synth_step = steps.get("answer_synthesis")
        if isinstance(synth_step, dict):
            raw_synth = synth_step.get("synthesized_answers") or []
            if not isinstance(raw_synth, list):
                raw_synth = []
            for sa in raw_synth:
                if not isinstance(sa, dict):
                    continue
                pillar = str(sa.get("pillar", "UNKNOWN"))
                entry = {
                    "question_id": str(sa.get("question_id", "")),
                    "question_text": str(sa.get("question_text", "")),
                    "pillar": pillar,
                    "answer_content": str(sa.get("synthesized_answer", "")),
                    "confidence": sa.get("confidence", 0),
                    "confidence_justification": str(sa.get("confidence_justification", "")),
                    "synthesis_method": str(sa.get("synthesis_method", "")),
                    "reasoning_chain": sa.get("reasoning_chain", []) if isinstance(sa.get("reasoning_chain"), list) else [],
                    "assumptions": sa.get("assumptions", []) if isinstance(sa.get("assumptions"), list) else [],
                    "evidence_quotes": sa.get("evidence_quotes", []) if isinstance(sa.get("evidence_quotes"), list) else [],
                    "related_insights": sa.get("related_insights", []) if isinstance(sa.get("related_insights"), list) else [],
                    "requires_attention": sa.get("requires_attention", []) if isinstance(sa.get("requires_attention"), list) else [],
                    "source": "synthesized",
                }
                synth_list.append(entry)
                # Also add to questions_by_pillar so the frontend shows them
                questions_by_pillar.setdefault(pillar, []).append(entry)

        # ================================================================
        # 3. GAPS  (unanswered / coverage-gap questions)
        # ================================================================
        gaps_list: list = []
        gap_step = steps.get("gap_detection")
        if isinstance(gap_step, dict):
            raw_gaps = gap_step.get("gaps") or []
            if not isinstance(raw_gaps, list):
                raw_gaps = []
            for g in raw_gaps:
                if not isinstance(g, dict):
                    continue
                gaps_list.append({
                    "question_id": str(g.get("question_id", "")),
                    "question_text": str(g.get("question_text", "")),
                    "pillar": str(g.get("pillar", "UNKNOWN")),
                    "criticality": str(g.get("criticality", "medium")),
                    "priority_score": g.get("priority_score", 0),
                    "context_hint": str(g.get("context_hint", "")),
                    "status": str(g.get("status", "pending")),
                    "relevance_method": str(g.get("relevance_method", "")),
                })

        # ================================================================
        # 4. INSIGHTS  (extracted from transcript)
        # ================================================================
        insights_list: list = []
        understanding_step = steps.get("understanding")
        if isinstance(understanding_step, dict):
            raw_insights = understanding_step.get("insights") or []
            if not isinstance(raw_insights, list):
                raw_insights = []
            for ins in raw_insights:
                if not isinstance(ins, dict):
                    continue
                insights_list.append({
                    "insight_type": str(ins.get("insight_type", "")),
                    "content": str(ins.get("content", "")),
                    "speaker": str(ins.get("speaker", "")),
                    "timestamp": str(ins.get("timestamp", "")),
                    "transcript_quote": str(ins.get("transcript_quote", "")),
                    "confidence": ins.get("confidence", 0),
                    "segment_index": ins.get("segment_index", 0),
                    "lens_relevance": ins.get("lens_relevance", []) if isinstance(ins.get("lens_relevance"), list) else [],
                })

        # ================================================================
        # 5. PILLAR COVERAGE  (from mapping step)
        # ================================================================
        pillar_coverage: dict = {}
        if isinstance(mapping_step, dict):
            raw_coverage = mapping_step.get("pillar_coverage")
            if isinstance(raw_coverage, dict):
                pillar_coverage = raw_coverage

        # ================================================================
        # 6. CONFIDENCE VALIDATION  (approved, review-needed, clarification)
        # ================================================================
        confidence_summary: dict = {}
        approved_answers: list = []
        review_needed: list = []
        clarification_needed: list = []
        all_validations: list = []

        conf_step = steps.get("confidence")
        if isinstance(conf_step, dict):
            raw_summary = conf_step.get("summary")
            if isinstance(raw_summary, dict):
                confidence_summary = {
                    "total_answers": raw_summary.get("total_answers", 0),
                    "high_confidence": raw_summary.get("high_confidence", 0),
                    "medium_confidence": raw_summary.get("medium_confidence", 0),
                    "low_confidence": raw_summary.get("low_confidence", 0),
                    "average_score": raw_summary.get("average_score", 0),
                    "auto_approved": raw_summary.get("auto_approved", 0),
                    "needs_review": raw_summary.get("needs_review", 0),
                    "needs_clarification": raw_summary.get("needs_clarification", 0),
                    "overall_readiness": str(raw_summary.get("overall_readiness", "")),
                }

            def _extract_validation_list(key: str) -> list:
                raw = conf_step.get(key) or []
                if not isinstance(raw, list):
                    return []
                out = []
                for v in raw:
                    if not isinstance(v, dict):
                        continue
                    out.append({
                        "question_id": str(v.get("question_id", "")),
                        "pillar": str(v.get("pillar", "")),
                        "confidence_score": v.get("confidence_score", 0),
                        "confidence_level": str(v.get("confidence_level", "")),
                        "evidence_verified": bool(v.get("evidence_verified", False)),
                        "validation_passed": bool(v.get("validation_passed", False)),
                        "issues": v.get("issues", []) if isinstance(v.get("issues"), list) else [],
                        "requires_clarification": bool(v.get("requires_clarification", False)),
                    })
                return out

            approved_answers = _extract_validation_list("approved_answers")
            review_needed = _extract_validation_list("review_needed")
            clarification_needed = _extract_validation_list("clarification_needed")
            all_validations = _extract_validation_list("all_validations")

        # ================================================================
        # 7. SCORING  (scored answers, review queues, grade distribution)
        # ================================================================
        scored_answers: list = []
        review_queues: dict = {}
        scores_data: dict = {"overall_score": 0.0, "grade": "N/A", "pillar_scores": {}, "grade_distribution": {}}

        scoring_step = steps.get("scoring")
        if isinstance(scoring_step, dict):
            raw_scored = scoring_step.get("scored_answers") or []
            if isinstance(raw_scored, list):
                for sa in raw_scored:
                    if not isinstance(sa, dict):
                        continue
                    scored_answers.append({
                        "question_id": str(sa.get("question_id", "")),
                        "question_text": str(sa.get("question_text", "")),
                        "pillar": str(sa.get("pillar", "")),
                        "answer_content": str(sa.get("answer_content", "")),
                        "source": str(sa.get("source", "")),
                        "criticality": str(sa.get("criticality", "")),
                        "confidence_score": sa.get("confidence_score", 0),
                        "completeness_score": sa.get("completeness_score", 0),
                        "compliance_score": sa.get("compliance_score", 0),
                        "composite_score": sa.get("composite_score", 0),
                        "grade": str(sa.get("grade", "")),
                        "best_practices_met": sa.get("best_practices_met", []) if isinstance(sa.get("best_practices_met"), list) else [],
                        "best_practices_missing": sa.get("best_practices_missing", []) if isinstance(sa.get("best_practices_missing"), list) else [],
                        "hri_indicators": sa.get("hri_indicators", []) if isinstance(sa.get("hri_indicators"), list) else [],
                        "rank_priority": sa.get("rank_priority", 100),
                    })

            # Review queues
            raw_queues = scoring_step.get("review_queues")
            if isinstance(raw_queues, dict):
                review_queues = {
                    "critical_review": raw_queues.get("critical_review", []) if isinstance(raw_queues.get("critical_review"), list) else [],
                    "needs_improvement": raw_queues.get("needs_improvement", []) if isinstance(raw_queues.get("needs_improvement"), list) else [],
                    "suggested_review": raw_queues.get("suggested_review", []) if isinstance(raw_queues.get("suggested_review"), list) else [],
                    "auto_approved": raw_queues.get("auto_approved", []) if isinstance(raw_queues.get("auto_approved"), list) else [],
                    "summary": raw_queues.get("summary", {}) if isinstance(raw_queues.get("summary"), dict) else {},
                }

            # Aggregate scores
            raw_scores = scoring_step.get("scores")
            if isinstance(raw_scores, dict):
                overall_score = raw_scores.get("overall_score", 0.0)
                try:
                    overall_score = float(overall_score)
                except (TypeError, ValueError):
                    overall_score = 0.0

                # Derive grade from overall_score if not provided by agent
                grade = raw_scores.get("grade")
                if not grade or grade == "None":
                    if overall_score >= 0.9:
                        grade = "A"
                    elif overall_score >= 0.8:
                        grade = "B"
                    elif overall_score >= 0.7:
                        grade = "C"
                    elif overall_score >= 0.5:
                        grade = "D"
                    elif overall_score > 0:
                        grade = "F"
                    else:
                        grade = "N/A"

                scores_data = {
                    "overall_score": overall_score,
                    "grade": grade,
                    "pillar_scores": raw_scores.get("pillar_scores", {}) if isinstance(raw_scores.get("pillar_scores"), dict) else {},
                    "pillar_coverage": raw_scores.get("pillar_coverage", {}) if isinstance(raw_scores.get("pillar_coverage"), dict) else {},
                    "grade_distribution": raw_scores.get("grade_distribution", {}) if isinstance(raw_scores.get("grade_distribution"), dict) else {},
                    "total_scored": raw_scores.get("total_scored", 0),
                }

        # ================================================================
        # 8. REPORT  (executive summary, pillar analysis, HRIs, roadmap)
        # ================================================================
        report_data: dict = {}
        report_step = steps.get("report")
        if isinstance(report_step, dict):
            raw_report = report_step.get("report")
            if isinstance(raw_report, dict):
                report_data = {
                    "executive_summary": raw_report.get("executive_summary", {}) if isinstance(raw_report.get("executive_summary"), dict) else {},
                    "pillar_analysis": raw_report.get("pillar_analysis", []) if isinstance(raw_report.get("pillar_analysis"), list) else [],
                    "high_risk_issues": raw_report.get("high_risk_issues", []) if isinstance(raw_report.get("high_risk_issues"), list) else [],
                    "remediation_roadmap": raw_report.get("remediation_roadmap", {}) if isinstance(raw_report.get("remediation_roadmap"), dict) else {},
                }
            # Also capture report metadata & download URL
            report_data["download_url"] = report_step.get("download_url", "")
            report_data["s3_key"] = report_step.get("s3_key", "")
            report_data["file_path"] = report_step.get("file_path", "")

        # ================================================================
        # 9. AUTO-POPULATE  (merged validated + synthesized answers)
        # ================================================================
        all_answers: list = []
        auto_pop = steps.get("auto_populate")
        if isinstance(auto_pop, dict):
            raw_all = auto_pop.get("all_answers") or []
            if isinstance(raw_all, list):
                for a in raw_all:
                    if not isinstance(a, dict):
                        continue
                    all_answers.append({
                        "question_id": str(a.get("question_id", "")),
                        "question_text": str(a.get("question_text", "")),
                        "pillar": str(a.get("pillar", "")),
                        "answer_content": str(a.get("answer_content", "")),
                        "source": str(a.get("source", "")),
                        "confidence": a.get("confidence", a.get("confidence_score", 0)),
                        "synthesis_method": str(a.get("synthesis_method", "")),
                        "reasoning_chain": a.get("reasoning_chain", []) if isinstance(a.get("reasoning_chain"), list) else [],
                        "evidence_quotes": a.get("evidence_quotes", []) if isinstance(a.get("evidence_quotes"), list) else [],
                    })

        # ================================================================
        # 10. PROCESSING METADATA
        # ================================================================
        processing_time = results.get("processing_time", {}) if isinstance(results.get("processing_time"), dict) else {}
        errors = results.get("errors", []) if isinstance(results.get("errors"), list) else []

        return {
            # Mappings / questions
            "questions_by_pillar": questions_by_pillar,
            "total_mappings": len(raw_mappings),
            # Insights
            "insights": insights_list,
            "total_insights": len(insights_list),
            # Gaps
            "gaps": gaps_list,
            "total_gaps": len(gaps_list),
            # Synthesized answers
            "synthesized_answers": synth_list,
            "total_synthesized": len(synth_list),
            # Pillar coverage
            "pillar_coverage": pillar_coverage,
            # Confidence
            "confidence_summary": confidence_summary,
            "approved_answers": approved_answers,
            "review_needed": review_needed,
            "clarification_needed": clarification_needed,
            "all_validations": all_validations,
            # Scoring
            "scored_answers": scored_answers,
            "review_queues": review_queues,
            "scores": scores_data,
            # Report
            "report": report_data,
            # All answers (merged)
            "all_answers": all_answers,
            # Processing metadata
            "processing_time": processing_time,
            "errors": errors,
        }

    except Exception as e:
        logger.error(f"[_extract_questions_data] Unexpected error: {e}", exc_info=True)
        return _empty


def _extract_assessment_summary(
    results: Dict[str, Any],
    session_id: str,
    client_name: str,
    environment: str,
) -> Dict[str, Any]:
    """Build a complete assessment summary from orchestrator results."""
    steps = results.get("steps", {})
    scores = _extract_pillar_scores(results)

    # Insights
    insights_count = 0
    if "understanding" in steps:
        insights_count = len(steps["understanding"].get("insights", []))

    # Gaps
    gaps_count = 0
    if "gap_detection" in steps:
        gaps_count = len(steps["gap_detection"].get("gaps", []))

    # Synthesized answers
    synthesized_count = 0
    if "answer_synthesis" in steps:
        synthesized_count = steps["answer_synthesis"].get("total_synthesized", 0)

    # Confidence
    avg_confidence = 0.0
    if "confidence" in steps:
        avg_confidence = (
            steps["confidence"].get("summary", {}).get("average_score", 0.0)
        )

    # Questions — total_questions = mapped + gaps (unique question IDs)
    answered_questions = 0
    if "mapping" in steps:
        answered_questions = steps["mapping"].get("total_mappings", 0)

    gap_count = 0
    if "gap_detection" in steps:
        gap_count = len(steps["gap_detection"].get("gaps", []))

    # total_questions from the mapping step if available, else derive from mapped + gaps
    total_questions = 0
    if "mapping" in steps:
        total_questions = steps["mapping"].get("total_questions") or 0
    if total_questions == 0:
        total_questions = answered_questions + gap_count

    # WA Tool
    wa = steps.get("wa_workload", {}) or {}
    workload_id = wa.get("workload_id")
    console_url = wa.get("console_url")
    download_url = wa.get("download_url")
    report_file = wa.get("report_file")

    return {
        "session_id": session_id,
        "client_name": client_name,
        "environment": environment,
        "status": results.get("status", "unknown"),
        "created_at": datetime.utcnow().isoformat() + "Z",
        "scores": scores,
        "insights_count": insights_count,
        "gaps_count": gaps_count,
        "synthesized_count": synthesized_count,
        "avg_confidence": avg_confidence,
        "total_questions": total_questions,
        "answered_questions": answered_questions,
        "workload_id": workload_id,
        "console_url": console_url,
        "download_url": download_url,
        "report_file": report_file,
        "processing_time": results.get("processing_time", {}),
    }


def save_session_to_s3(session_summary: Dict[str, Any]) -> bool:
    """
    Persist session summary to S3 so the frontend can retrieve it later.
    Saves to: sessions/{session_id}/summary.json
    Also updates a global sessions manifest at: sessions/manifest.json
    """
    s3 = _get_s3_client()
    bucket = _get_s3_bucket()
    if not s3:
        logger.warning("S3 client unavailable, skipping session save")
        return False

    session_id = session_summary.get("session_id", "unknown")

    try:
        # 1. Save individual session summary
        session_key = f"sessions/{session_id}/summary.json"
        s3.put_object(
            Bucket=bucket,
            Key=session_key,
            Body=json.dumps(session_summary, default=str),
            ContentType="application/json",
            Metadata={"session_id": session_id},
        )
        logger.info(f"Session saved to S3: s3://{bucket}/{session_key}")

        # 2. Update sessions manifest (list of all sessions)
        manifest_key = "sessions/manifest.json"
        manifest: List[Dict[str, Any]] = []

        try:
            resp = s3.get_object(Bucket=bucket, Key=manifest_key)
            manifest = json.loads(resp["Body"].read().decode("utf-8"))
        except s3.exceptions.NoSuchKey:
            manifest = []
        except Exception:
            manifest = []

        # Remove existing entry for this session (upsert)
        manifest = [m for m in manifest if m.get("session_id") != session_id]

        # Add new entry at top
        manifest.insert(0, {
            "session_id": session_id,
            "client_name": session_summary.get("client_name", ""),
            "status": session_summary.get("status", "unknown"),
            "overall_score": session_summary.get("scores", {}).get("overall_score", 0.0),
            "grade": session_summary.get("scores", {}).get("grade", "N/A"),
            "created_at": session_summary.get("created_at", ""),
            "insights_count": session_summary.get("insights_count", 0),
            "gaps_count": session_summary.get("gaps_count", 0),
            "workload_id": session_summary.get("workload_id"),
            "download_url": session_summary.get("download_url"),
        })

        # Keep last 100 sessions
        manifest = manifest[:100]

        s3.put_object(
            Bucket=bucket,
            Key=manifest_key,
            Body=json.dumps(manifest, default=str),
            ContentType="application/json",
        )
        logger.info(f"Sessions manifest updated with {len(manifest)} entries")

        return True

    except Exception as e:
        logger.error(f"Failed to save session to S3: {e}", exc_info=True)
        return False


def load_sessions_from_s3() -> List[Dict[str, Any]]:
    """Load sessions manifest from S3 for session history display."""
    s3 = _get_s3_client()
    bucket = _get_s3_bucket()
    if not s3:
        return []

    try:
        resp = s3.get_object(Bucket=bucket, Key="sessions/manifest.json")
        return json.loads(resp["Body"].read().decode("utf-8"))
    except Exception as e:
        logger.warning(f"Failed to load sessions manifest: {e}")
        return []


def load_session_detail_from_s3(session_id: str) -> Optional[Dict[str, Any]]:
    """Load full session detail from S3."""
    s3 = _get_s3_client()
    bucket = _get_s3_bucket()
    if not s3:
        return None

    try:
        resp = s3.get_object(
            Bucket=bucket, Key=f"sessions/{session_id}/summary.json"
        )
        return json.loads(resp["Body"].read().decode("utf-8"))
    except Exception as e:
        logger.warning(f"Failed to load session {session_id}: {e}")
        return None


def save_pipeline_state_to_s3(session_id: str, pipeline_state: Dict[str, Any]) -> bool:
    """
    Save partial pipeline state to S3 so Phase 2 can resume after HITL review.
    Saves to: sessions/{session_id}/pipeline_state.json
    """
    s3 = _get_s3_client()
    bucket = _get_s3_bucket()
    if not s3:
        logger.warning("S3 client unavailable, skipping pipeline state save")
        return False

    try:
        key = f"sessions/{session_id}/pipeline_state.json"
        s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=json.dumps(pipeline_state, default=str),
            ContentType="application/json",
            Metadata={"session_id": session_id, "type": "pipeline_state"},
        )
        logger.info(f"Pipeline state saved to S3: s3://{bucket}/{key}")
        return True
    except Exception as e:
        logger.error(f"Failed to save pipeline state to S3: {e}", exc_info=True)
        return False


def load_pipeline_state_from_s3(session_id: str) -> Optional[Dict[str, Any]]:
    """Load pipeline state from S3 for Phase 2 continuation."""
    s3 = _get_s3_client()
    bucket = _get_s3_bucket()
    if not s3:
        return None

    try:
        resp = s3.get_object(
            Bucket=bucket, Key=f"sessions/{session_id}/pipeline_state.json"
        )
        return json.loads(resp["Body"].read().decode("utf-8"))
    except Exception as e:
        logger.warning(f"Failed to load pipeline state for {session_id}: {e}")
        return None


# =============================================================================
# SSE Event Formatting
# =============================================================================

def format_sse_event(event_type: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Format event for SSE streaming.

    Pre-serializes the data through json.dumps/loads to guarantee the returned
    dict contains only JSON-native types (str, int, float, bool, None, list, dict).
    This prevents the AgentCore framework from falling back to Python str()
    serialization which produces single-quoted dicts the frontend cannot parse.

    Args:
        event_type: Type of event (e.g., "progress", "step_complete", "error")
        data: Event data dictionary

    Returns:
        Formatted SSE event with guaranteed JSON-serializable values
    """
    # Pre-clean data to ensure it only contains JSON-native types
    try:
        clean_data = json.loads(json.dumps(data, default=str))
    except (TypeError, ValueError, OverflowError):
        clean_data = _safe_json_serializable(data)

    return {
        "event": event_type,
        "data": clean_data,
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }


# =============================================================================
# Progress Callback for SSE Streaming
# =============================================================================

class SSEProgressEmitter:
    """Emits progress events as SSE-compatible dictionaries."""

    def __init__(self):
        import threading
        self.max_progress = 0  # high-water-mark for monotonic progress
        self._lock = threading.Lock()  # thread-safe access to max_progress

    def _enforce_monotonic(self, metadata: dict) -> dict:
        """Thread-safe monotonic progress enforcement.

        Always ensures ``progress_percentage`` is present and never decreases.
        If the incoming metadata lacks the key, the current high-water mark is
        injected so the frontend never sees a regression.
        """
        with self._lock:
            if "progress_percentage" in metadata:
                metadata["progress_percentage"] = max(metadata["progress_percentage"], self.max_progress)
                self.max_progress = metadata["progress_percentage"]
            else:
                # Inject current high-water mark so frontend never regresses
                metadata["progress_percentage"] = self.max_progress
        return metadata

    async def emit(self, step: str, message: str, metadata: Optional[Dict] = None):
        """
        Emit a progress event.

        Args:
            step: Current pipeline step
            message: Progress message
            metadata: Optional metadata (e.g., progress_percentage)
        """
        metadata = self._enforce_monotonic(metadata or {})

        event_data = {
            "step": step,
            "message": message,
            "metadata": metadata,
        }

        event = format_sse_event("progress", event_data)
        logger.info(f"[SSE] {step}: {message}")

        # Yield event for streaming
        return event


# =============================================================================
# WAFR Orchestrator Wrapper with SSE Streaming
# =============================================================================

async def process_wafr_with_streaming(
    transcript: str,
    session_id: str,
    client_name: Optional[str] = None,
    environment: str = "PRODUCTION",
    generate_report: bool = True,
    fast_mode: bool = False,
    existing_workload_id: Optional[str] = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Process WAFR transcript with SSE streaming for all pipeline steps.
    
    Args:
        transcript: Workshop transcript text
        session_id: Session identifier
        client_name: Client/company name
        environment: Environment type (PRODUCTION, PREPRODUCTION, DEVELOPMENT)
        generate_report: Whether to generate AWS WA Tool report
        fast_mode: Skip non-essential steps for faster processing
        existing_workload_id: Existing workload ID to reuse
        
    Yields:
        SSE events for each pipeline step
    """
    emitter = SSEProgressEmitter()
    
    try:
        # Emit start event
        yield format_sse_event("start", {
            "session_id": session_id,
            "client_name": client_name,
            "environment": environment,
            "fast_mode": fast_mode,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        })
        
        # Import orchestrator (lazy import to avoid startup delays)
        yield await emitter.emit("init", "Initializing WAFR orchestrator...", {"progress_percentage": 0})
        
        from wafr.agents.orchestrator import create_orchestrator
        orchestrator = create_orchestrator()
        
        yield await emitter.emit("init", "Orchestrator initialized", {"progress_percentage": 5})
        
        # Create a queue to pass events from sync callback to async generator
        import queue
        import threading
        
        event_queue = queue.Queue()
        processing_complete = threading.Event()

        def progress_callback(step: str, message: str, metadata: Optional[Dict] = None):
            """Sync callback that queues SSE events during processing."""
            metadata = emitter._enforce_monotonic(metadata or {})
            event_data = {
                "step": step,
                "message": message,
                "metadata": metadata,
            }
            event = format_sse_event("progress", event_data)
            event_queue.put(event)
            logger.info(f"[SSE] {step}: {message}")
        
        # Emit processing start
        yield await emitter.emit("processing", "Starting WAFR assessment pipeline...", {"progress_percentage": 10})
        
        # Start orchestrator in background thread
        def run_orchestrator():
            try:
                result = orchestrator.process_transcript(
                    transcript=transcript,
                    session_id=session_id,
                    generate_report=generate_report,
                    client_name=client_name,
                    environment=environment,
                    existing_workload_id=existing_workload_id,
                    progress_callback=progress_callback,
                    fast_mode=fast_mode,
                )
                event_queue.put(("RESULT", result))
            except Exception as e:
                event_queue.put(("ERROR", e))
            finally:
                processing_complete.set()
        
        # Start processing in background
        processing_thread = threading.Thread(target=run_orchestrator, daemon=True)
        processing_thread.start()
        
        # Stream events as they come in, with heartbeat during long gaps
        results = None
        error = None
        last_event_time = time.time()
        HEARTBEAT_INTERVAL = 15  # seconds - send heartbeat if no event for 15s

        # Keep processing until thread completes AND queue is empty
        while True:
            try:
                # Get event with timeout to allow checking completion
                item = event_queue.get(timeout=0.5)

                if isinstance(item, tuple):
                    # Special control messages
                    msg_type, data = item
                    if msg_type == "RESULT":
                        results = data
                        logger.info(f"[SSE] Received RESULT from orchestrator")
                    elif msg_type == "ERROR":
                        error = data
                        logger.error(f"[SSE] Received ERROR from orchestrator: {error}")
                else:
                    # Regular SSE event
                    yield item
                    last_event_time = time.time()

            except queue.Empty:
                # No events right now
                # Check if processing is complete AND queue is truly empty
                if processing_complete.is_set() and event_queue.empty():
                    logger.info(f"[SSE] Processing complete and queue empty, breaking loop")
                    break

                # Send heartbeat if too long since last event (prevents connection drop)
                elapsed = time.time() - last_event_time
                if elapsed >= HEARTBEAT_INTERVAL:
                    yield format_sse_event("heartbeat", {
                        "session_id": session_id,
                        "elapsed_seconds": round(elapsed, 1),
                        "status": "processing",
                    })
                    last_event_time = time.time()

                await asyncio.sleep(0.1)
                continue
        
        # Check for errors
        if error:
            raise error
        
        if not results:
            raise RuntimeError("Processing completed but no results returned")
        
        logger.info(f"[SSE] Orchestrator completed, preparing summary events...")
        logger.info(f"[SSE] Results status: {results.get('status')}")
        
        try:
            # Emit step completion events
            steps = results.get("steps", {})
            
            # Step 1: Understanding
            if "understanding" in steps:
                insights_count = len(steps["understanding"].get("insights", []))
                yield await emitter.emit(
                    "understanding_complete",
                    f"Extracted {insights_count} insights from transcript",
                    {"progress_percentage": 20, "insights_count": insights_count}
                )
            
            # Step 2: Mapping
            if "mapping" in steps:
                mappings_count = steps["mapping"].get("total_mappings", 0)
                yield await emitter.emit(
                    "mapping_complete",
                    f"Mapped {mappings_count} insights to WAFR questions",
                    {"progress_percentage": 35, "mappings_count": mappings_count}
                )
            
            # Step 3: Confidence
            if "confidence" in steps:
                conf_summary = steps["confidence"].get("summary") or {}
                avg_confidence = conf_summary.get("average_score", 0) if isinstance(conf_summary, dict) else 0
                try:
                    avg_confidence = float(avg_confidence)
                except (TypeError, ValueError):
                    avg_confidence = 0.0
                yield await emitter.emit(
                    "confidence_complete",
                    f"Validated evidence (avg confidence: {avg_confidence:.2f})",
                    {"progress_percentage": 50, "average_confidence": avg_confidence}
                )
            
            # Step 4: Gap Detection
            if "gap_detection" in steps:
                gaps_count = len(steps["gap_detection"].get("gaps", []))
                yield await emitter.emit(
                    "gap_detection_complete",
                    f"Detected {gaps_count} gaps in coverage",
                    {"progress_percentage": 60, "gaps_count": gaps_count}
                )
            
            # Step 5: Answer Synthesis
            if "answer_synthesis" in steps:
                synthesized_count = steps["answer_synthesis"].get("total_synthesized", 0)
                yield await emitter.emit(
                    "answer_synthesis_complete",
                    f"Synthesized {synthesized_count} AI answers for gaps",
                    {"progress_percentage": 70, "synthesized_count": synthesized_count}
                )
            
            # Step 6: Scoring
            if "scoring" in steps:
                total_answers = steps["scoring"].get("total_answers", 0)
                yield await emitter.emit(
                    "scoring_complete",
                    f"Scored {total_answers} answers",
                    {"progress_percentage": 80, "total_answers": total_answers}
                )
            
            # Step 7: Report Generation
            if "report" in steps and steps["report"]:
                report_status = "generated" if not steps["report"].get("error") else "failed"
                yield await emitter.emit(
                    "report_complete",
                    f"Report {report_status}",
                    {"progress_percentage": 90, "report_status": report_status}
                )
            
            # Step 8: WA Tool Integration
            if "wa_workload" in steps:
                workload_id = steps["wa_workload"].get("workload_id")
                wa_status = steps["wa_workload"].get("status", "unknown")
                
                if workload_id:
                    yield await emitter.emit(
                        "wa_tool_complete",
                        f"AWS workload {wa_status}: {workload_id}",
                        {
                            "progress_percentage": 95,
                            "workload_id": workload_id,
                            "status": wa_status,
                            "console_url": steps["wa_workload"].get("console_url")
                        }
                    )
        except Exception as summary_error:
            logger.error(f"[SSE] Error sending summary events: {summary_error}", exc_info=True)
            # Continue to send complete event anyway
        
        # Build comprehensive assessment summary
        logger.info(f"[SSE] Preparing complete event...")
        logger.info(f"[SSE] Results keys: {list(results.keys())}")
        logger.info(f"[SSE] Steps keys: {list(results.get('steps', {}).keys())}")

        # -- Extract all data, wrapped in try/except so a partial failure
        #    never prevents the complete event from being sent. --
        assessment_summary = None
        questions_data = None
        wa_workload_data = {}

        try:
            assessment_summary = _extract_assessment_summary(
                results=results,
                session_id=session_id,
                client_name=client_name or "AgentCore Client",
                environment=environment,
            )
        except Exception as exc:
            logger.error(f"[SSE] _extract_assessment_summary failed: {exc}", exc_info=True)

        try:
            wa_workload_data = results.get("steps", {}).get("wa_workload", {}) or {}
            if not isinstance(wa_workload_data, dict):
                wa_workload_data = {}
        except Exception:
            wa_workload_data = {}

        try:
            questions_data = _extract_questions_data(results)
        except Exception as exc:
            logger.error(f"[SSE] _extract_questions_data failed: {exc}", exc_info=True)

        # Safe defaults so the complete event always has a valid shape
        if assessment_summary is None:
            assessment_summary = {
                "scores": {"overall_score": 0.0, "grade": "N/A", "pillar_scores": {}},
                "insights_count": 0, "gaps_count": 0, "synthesized_count": 0,
                "avg_confidence": 0.0, "total_questions": 0, "answered_questions": 0,
            }
        if questions_data is None:
            questions_data = _extract_questions_data({})

        logger.info(f"[SSE] Download URL: {wa_workload_data.get('download_url', 'NOT FOUND')}")
        logger.info(
            f"[SSE] Extracted questions data: "
            f"{sum(len(v) for v in questions_data.get('questions_by_pillar', {}).values())} questions across "
            f"{len(questions_data.get('questions_by_pillar', {}))} pillars, "
            f"{len(questions_data.get('gaps', []))} gaps, "
            f"{len(questions_data.get('synthesized_answers', []))} synthesized answers, "
            f"{len(questions_data.get('insights', []))} insights, "
            f"{len(questions_data.get('scored_answers', []))} scored answers, "
            f"{len(questions_data.get('all_answers', []))} total answers"
        )

        # =============================================================
        # HITL: Create review session from synthesized answers
        # =============================================================
        review_session_data = None
        try:
            synth_answers = questions_data.get("synthesized_answers", [])
            if synth_answers:
                from wafr.agents.review_orchestrator import ReviewOrchestrator
                from wafr.models.synthesized_answer import SynthesizedAnswer

                review_orch = ReviewOrchestrator(storage=_get_review_storage())

                # Convert raw dicts to SynthesizedAnswer objects
                # Note: _extract_questions_data renames "synthesized_answer" → "answer_content",
                # so we normalize back before calling from_dict().
                synth_objects = []
                for sa in synth_answers:
                    try:
                        sa_copy = dict(sa)
                        if "synthesized_answer" not in sa_copy and "answer_content" in sa_copy:
                            sa_copy["synthesized_answer"] = sa_copy["answer_content"]
                        synth_objects.append(SynthesizedAnswer.from_dict(sa_copy))
                    except Exception as conv_err:
                        logger.warning(f"[HITL] Failed to convert synthesized answer: {conv_err}")

                if synth_objects:
                    transcript_answer_count = len(questions_data.get("all_answers", [])) - len(synth_objects)
                    review_session = review_orch.create_review_session(
                        synthesized_answers=synth_objects,
                        session_id=f"review-{session_id}",
                        transcript_answers_count=max(transcript_answer_count, 0),
                    )
                    review_session_data = review_session.to_dict()

                    # Emit review_ready SSE event
                    yield format_sse_event("review_ready", {
                        "review_session_id": review_session.session_id,
                        "pending_count": review_session.pending_review_count,
                        "auto_approved_count": review_session.auto_approved_count,
                        "total_items": len(review_session.items),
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
                            for item in review_session.items
                        ],
                    })
                    logger.info(
                        f"[HITL] Review session created: {review_session.session_id} "
                        f"({review_session.auto_approved_count} auto-approved, "
                        f"{review_session.pending_review_count} pending)"
                    )

                    # Save pipeline state to S3 for Phase 2 resumption
                    pipeline_state = {
                        "session_id": session_id,
                        "review_session_id": review_session.session_id,
                        "review_session": review_session_data,
                        "transcript": transcript,
                        "client_name": client_name,
                        "environment": environment,
                        "generate_report": generate_report,
                        "fast_mode": fast_mode,
                        "existing_workload_id": existing_workload_id,
                        "results": _safe_json_serializable(results, max_depth=6),
                        "all_answers": questions_data.get("all_answers", []),
                        "synthesized_answers": synth_answers,
                        "validated_answers": review_orch.get_validated_answers(review_session.session_id),
                        "saved_at": datetime.utcnow().isoformat() + "Z",
                    }
                    save_pipeline_state_to_s3(session_id, pipeline_state)
                else:
                    logger.info("[HITL] No valid synthesized answers to create review session")
            else:
                logger.info("[HITL] No synthesized answers in results, skipping review session")
        except Exception as hitl_err:
            logger.error(f"[HITL] Failed to create review session: {hitl_err}", exc_info=True)
            # Non-fatal — pipeline continues without HITL

        # Use scores from the scoring agent (more detailed) falling back to assessment_summary
        scores = questions_data.get("scores") or assessment_summary.get("scores") or {"overall_score": 0.0, "grade": "N/A", "pillar_scores": {}}

        # Assemble the complete event payload with ALL data the frontend needs
        complete_payload = {
            "session_id": session_id,
            "status": results.get("status"),
            "summary": results.get("summary", {}),
            "processing_time": questions_data.get("processing_time", {}),
            "errors": questions_data.get("errors", []),
            "progress_percentage": 100,

            # === WA Tool data ===
            "workload_id": wa_workload_data.get("workload_id"),
            "console_url": wa_workload_data.get("console_url"),
            "download_url": wa_workload_data.get("download_url"),
            "download_url_expires_in": wa_workload_data.get("download_url_expires_in"),
            "s3_bucket": wa_workload_data.get("s3_bucket"),
            "s3_key": wa_workload_data.get("s3_key"),

            # === Scores (aggregate) ===
            "scores": scores,
            "overall_score": scores.get("overall_score", 0.0),
            "grade": scores.get("grade", "N/A"),
            "pillar_scores": scores.get("pillar_scores", {}),
            "grade_distribution": scores.get("grade_distribution", {}),

            # === Counts (quick summary metrics) ===
            "insights_count": assessment_summary.get("insights_count", 0),
            "gaps_count": assessment_summary.get("gaps_count", 0),
            "synthesized_count": assessment_summary.get("synthesized_count", 0),
            "avg_confidence": assessment_summary.get("avg_confidence", 0.0),
            "total_questions": assessment_summary.get("total_questions", 0),
            "answered_questions": assessment_summary.get("answered_questions", 0),
            "total_mappings": questions_data.get("total_mappings", 0),
            "total_insights": questions_data.get("total_insights", 0),
            "total_gaps": questions_data.get("total_gaps", 0),
            "total_synthesized": questions_data.get("total_synthesized", 0),

            # === DETAILED DATA: Questions Tab ===
            "questions_by_pillar": questions_data.get("questions_by_pillar", {}),
            "pillar_coverage": questions_data.get("pillar_coverage", {}),

            # === DETAILED DATA: Insights Tab ===
            "insights": questions_data.get("insights", []),

            # === DETAILED DATA: Gaps Tab ===
            "gaps": questions_data.get("gaps", []),

            # === DETAILED DATA: Synthesized Answers ===
            "synthesized_answers": questions_data.get("synthesized_answers", []),

            # === DETAILED DATA: Confidence Validation ===
            "confidence_summary": questions_data.get("confidence_summary", {}),
            "approved_answers": questions_data.get("approved_answers", []),
            "review_needed": questions_data.get("review_needed", []),
            "clarification_needed": questions_data.get("clarification_needed", []),
            "all_validations": questions_data.get("all_validations", []),

            # === DETAILED DATA: Scoring & Review Queues ===
            "scored_answers": questions_data.get("scored_answers", []),
            "review_queues": questions_data.get("review_queues", {}),

            # === DETAILED DATA: Report ===
            "report": questions_data.get("report", {}),

            # === DETAILED DATA: All Answers (merged validated + synthesized) ===
            "all_answers": questions_data.get("all_answers", []),

            # === HITL Review Session ===
            "review_session": review_session_data,
        }

        # Ensure the payload is fully JSON-serializable (handles datetimes, sets, custom objects)
        try:
            complete_payload = json.loads(json.dumps(complete_payload, default=str))
        except Exception as json_err:
            logger.error(f"[SSE] Complete event JSON sanitization failed: {json_err}", exc_info=True)
            # Fall back to safe serialization
            complete_payload = _safe_json_serializable(complete_payload)

        complete_event = format_sse_event("complete", complete_payload)

        logger.info(f"[SSE] Sending enriched complete event: score={scores.get('overall_score', 0)}, grade={scores.get('grade', 'N/A')}")
        yield complete_event

        # Emit final results as separate events per step to avoid
        # AgentCore framework serializing large dicts as Python str().
        logger.info(f"[SSE] Sending final results events...")
        try:
            for step_name, step_data in results.get("steps", {}).items():
                try:
                    safe_step = json.loads(json.dumps(step_data, default=str))
                    yield format_sse_event("results_step", {
                        "step": step_name,
                        "data": safe_step,
                    })
                except Exception as step_err:
                    logger.warning(f"[SSE] Could not serialize step {step_name}: {step_err}")
        except Exception as ser_err:
            logger.warning(f"[SSE] Results serialization error: {ser_err}")

        # Persist session to S3 for session history (include ALL data)
        logger.info(f"[SSE] Saving session to S3...")
        try:
            session_to_save = dict(assessment_summary)
            # Merge ALL questions_data fields into the session save
            for key, value in questions_data.items():
                session_to_save[key] = value
            save_session_to_s3(session_to_save)
        except Exception as s3_err:
            logger.error(f"[SSE] Failed to save session to S3: {s3_err}", exc_info=True)
            # Non-fatal — try saving the minimal summary at least
            try:
                save_session_to_s3(assessment_summary)
            except Exception:
                pass

        logger.info(f"[SSE] All events sent successfully!")
        
    except Exception as e:
        logger.error(f"Error in WAFR processing: {e}", exc_info=True)
        logger.error(f"Traceback: {traceback.format_exc()}")

        # Emit error event (no traceback to client — logged server-side only)
        yield format_sse_event("error", {
            "error": str(e),
            "error_type": type(e).__name__,
            "session_id": session_id
        })


# =============================================================================
# Phase 2: Continue Pipeline with Reviewed Answers
# =============================================================================

async def continue_with_reviewed_answers(
    session_id: str,
    generate_report: bool = True,
    environment: str = "PRODUCTION",
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Phase 2: Re-run scoring → report → WA Tool with HITL-reviewed answers.

    Loads the saved pipeline state from S3, retrieves validated answers from
    the ReviewOrchestrator, then runs the downstream pipeline steps with
    the human-reviewed answer set.

    Args:
        session_id: Original assessment session ID
        generate_report: Whether to generate the WA Tool report
        environment: Environment type

    Yields:
        SSE events for Phase 2 progress
    """
    emitter = SSEProgressEmitter()

    try:
        yield format_sse_event("phase2_progress", {
            "session_id": session_id,
            "step": "init",
            "message": "Loading pipeline state for Phase 2...",
            "progress_percentage": 0,
        })

        # Load saved pipeline state
        pipeline_state = load_pipeline_state_from_s3(session_id)
        if not pipeline_state:
            yield format_sse_event("error", {
                "error": f"No pipeline state found for session {session_id}. Run the assessment first.",
                "error_type": "NotFoundError",
                "session_id": session_id,
            })
            return

        review_session_id = pipeline_state.get("review_session_id")
        review_session_data = pipeline_state.get("review_session")
        original_results = pipeline_state.get("results", {})
        client_name = pipeline_state.get("client_name", "AgentCore Client")
        fast_mode = pipeline_state.get("fast_mode", False)
        existing_workload_id = pipeline_state.get("existing_workload_id")

        # Reconstruct ReviewOrchestrator and load the review session
        from wafr.agents.review_orchestrator import ReviewOrchestrator, ReviewSession

        review_orch = ReviewOrchestrator(storage=_get_review_storage())

        # Try S3 storage first (has latest reviewed state), then pipeline_state fallback
        review_session = review_orch.get_session(review_session_id) if review_session_id else None
        if not review_session and review_session_data:
            review_session = ReviewSession.from_dict(review_session_data)
            review_orch.sessions[review_session.session_id] = review_session
        if not review_session:
            yield format_sse_event("error", {
                "error": f"Review session {review_session_id} not found",
                "error_type": "NotFoundError",
                "session_id": session_id,
            })
            return

        # Get validated (reviewed) answers
        validated_answers = review_orch.get_validated_answers(review_session_id)

        yield format_sse_event("phase2_progress", {
            "session_id": session_id,
            "step": "review_loaded",
            "message": f"Loaded {len(validated_answers)} validated answers",
            "progress_percentage": 10,
        })

        if not validated_answers:
            yield format_sse_event("error", {
                "error": "No validated answers available. Submit reviews first.",
                "error_type": "ValidationError",
                "session_id": session_id,
            })
            return

        # Build the merged answer set: transcript answers + reviewed answers
        # Start with original transcript-based answers
        original_all_answers = pipeline_state.get("all_answers", [])
        transcript_answers = [a for a in original_all_answers if a.get("source") == "transcript"]

        # Merge reviewed answers in
        reviewed_answer_set = list(transcript_answers)
        reviewed_question_ids = set()
        for va in validated_answers:
            reviewed_question_ids.add(va["question_id"])
            reviewed_answer_set.append({
                "question_id": va["question_id"],
                "question_text": va.get("question_text", ""),
                "pillar": va.get("pillar", ""),
                "answer_content": va.get("answer_content", ""),
                "source": va.get("source", "AI_VALIDATED"),
                "confidence": va.get("confidence", 0.5),
                "synthesis_method": va.get("synthesis_method", ""),
                "reasoning_chain": va.get("reasoning_chain", []),
                "evidence_quotes": va.get("evidence_quotes", []),
            })

        yield format_sse_event("phase2_progress", {
            "session_id": session_id,
            "step": "answers_merged",
            "message": f"Merged {len(transcript_answers)} transcript + {len(validated_answers)} reviewed answers",
            "progress_percentage": 20,
        })

        # Phase 2: Run scoring → report → WA Tool
        from wafr.agents.orchestrator import create_orchestrator
        orchestrator = create_orchestrator()

        import queue
        import threading

        event_queue = queue.Queue()
        processing_complete = threading.Event()

        def progress_callback(step: str, message: str, metadata: Optional[Dict] = None):
            metadata = emitter._enforce_monotonic(metadata or {})
            event = format_sse_event("phase2_progress", {
                "session_id": session_id,
                "step": step,
                "message": message,
                "metadata": metadata,
            })
            event_queue.put(event)

        def run_phase2():
            try:
                result = orchestrator.run_phase2(
                    answers=reviewed_answer_set,
                    session_id=session_id,
                    generate_report=generate_report,
                    client_name=client_name,
                    environment=environment,
                    existing_workload_id=existing_workload_id,
                    progress_callback=progress_callback,
                    original_results=original_results,
                )
                event_queue.put(("RESULT", result))
            except AttributeError:
                # Fallback: if orchestrator doesn't have run_phase2,
                # re-run scoring with reviewed answers directly
                logger.warning("[Phase2] orchestrator.run_phase2 not available, using scoring agent directly")
                try:
                    from wafr.agents.scoring_agent import create_scoring_agent
                    scoring_agent = create_scoring_agent()
                    scoring_result = scoring_agent.process(
                        answers=reviewed_answer_set,
                        wafr_schema=scoring_agent.wafr_schema or {},
                        session_id=session_id,
                    )
                    event_queue.put(("RESULT", {
                        "status": "completed",
                        "steps": {
                            "scoring": scoring_result,
                        },
                        "phase": "phase2",
                    }))
                except Exception as score_err:
                    event_queue.put(("ERROR", score_err))
            except Exception as e:
                event_queue.put(("ERROR", e))
            finally:
                processing_complete.set()

        processing_thread = threading.Thread(target=run_phase2, daemon=True)
        processing_thread.start()

        # Stream Phase 2 events
        phase2_results = None
        phase2_error = None
        last_event_time = time.time()

        while True:
            try:
                item = event_queue.get(timeout=0.5)
                if isinstance(item, tuple):
                    msg_type, data = item
                    if msg_type == "RESULT":
                        phase2_results = data
                    elif msg_type == "ERROR":
                        phase2_error = data
                else:
                    yield item
                    last_event_time = time.time()
            except queue.Empty:
                if processing_complete.is_set() and event_queue.empty():
                    break
                elapsed = time.time() - last_event_time
                if elapsed >= 15:
                    yield format_sse_event("heartbeat", {
                        "session_id": session_id,
                        "phase": "phase2",
                        "elapsed_seconds": round(elapsed, 1),
                    })
                    last_event_time = time.time()
                await asyncio.sleep(0.1)
                continue

        if phase2_error:
            yield format_sse_event("error", {
                "error": str(phase2_error),
                "error_type": type(phase2_error).__name__,
                "session_id": session_id,
                "phase": "phase2",
            })
            return

        if not phase2_results:
            yield format_sse_event("error", {
                "error": "Phase 2 completed but no results returned",
                "error_type": "RuntimeError",
                "session_id": session_id,
            })
            return

        # Mark review session as completed
        review_orch.complete_session(review_session_id)

        # Extract Phase 2 results
        phase2_scores = _extract_pillar_scores(phase2_results)
        phase2_questions = _extract_questions_data(phase2_results)
        phase2_wa = phase2_results.get("steps", {}).get("wa_workload", {}) or {}

        # Emit phase2_complete event
        yield format_sse_event("phase2_complete", {
            "session_id": session_id,
            "status": phase2_results.get("status", "completed"),
            "scores": phase2_scores,
            "overall_score": phase2_scores.get("overall_score", 0.0),
            "grade": phase2_scores.get("grade", "N/A"),
            "pillar_scores": phase2_scores.get("pillar_scores", {}),
            "scored_answers": phase2_questions.get("scored_answers", []),
            "review_queues": phase2_questions.get("review_queues", {}),
            "report": phase2_questions.get("report", {}),
            "all_answers": reviewed_answer_set,
            "validated_answers_count": len(validated_answers),
            "workload_id": phase2_wa.get("workload_id"),
            "console_url": phase2_wa.get("console_url"),
            "download_url": phase2_wa.get("download_url"),
        })

        # Update the session summary in S3 with Phase 2 results
        try:
            updated_summary = _extract_assessment_summary(
                results=phase2_results,
                session_id=session_id,
                client_name=client_name,
                environment=environment,
            )
            updated_summary["phase2_completed"] = True
            updated_summary["validated_answers_count"] = len(validated_answers)
            save_session_to_s3(updated_summary)
        except Exception as s3_err:
            logger.error(f"[Phase2] Failed to update session in S3: {s3_err}", exc_info=True)

        logger.info(f"[Phase2] Completed for session {session_id}")

    except Exception as e:
        logger.error(f"[Phase2] Error: {e}", exc_info=True)
        yield format_sse_event("error", {
            "error": str(e),
            "error_type": type(e).__name__,
            "session_id": session_id,
            "phase": "phase2",
        })


# =============================================================================
# AgentCore Entrypoint
# =============================================================================

@app.entrypoint
async def invoke(payload: Dict[str, Any], context: Any) -> AsyncGenerator[Dict[str, Any], None]:
    """
    AgentCore entrypoint for WAFR orchestrator with SSE streaming.
    
    Payload format:
    {
        "transcript": "Workshop transcript text...",
        "session_id": "optional-session-id",
        "client_name": "Company Name",
        "environment": "PRODUCTION",
        "generate_report": true,
        "fast_mode": false,
        "existing_workload_id": "optional-workload-id"
    }
    
    Args:
        payload: Request payload
        context: AgentCore context
        
    Yields:
        SSE events for streaming progress
    """
    logger.info(f"WAFR AgentCore invocation started")
    logger.info(f"Payload keys: {list(payload.keys())}")

    # Pre-assign so the outer except block always has a valid session_id
    session_id = payload.get("session_id", f"agentcore-{int(time.time())}")

    try:
        # Check for non-assessment commands (session listing, detail retrieval)
        action = payload.get("action")

        if action == "list_sessions":
            sessions = load_sessions_from_s3()
            yield format_sse_event("sessions", {
                "sessions": sessions,
                "count": len(sessions),
            })
            return

        if action == "get_session":
            target_session_id = payload.get("session_id", "")
            detail = load_session_detail_from_s3(target_session_id)
            if detail:
                yield format_sse_event("session_detail", detail)
            else:
                yield format_sse_event("error", {
                    "error": f"Session {target_session_id} not found",
                    "error_type": "NotFoundError",
                    "session_id": target_session_id,
                })
            return

        # =============================================================
        # HITL Action: get_review_items
        # =============================================================
        if action == "get_review_items":
            target_session_id = payload.get("session_id", "")
            review_session_id = f"review-{target_session_id}"

            from wafr.agents.review_orchestrator import ReviewOrchestrator, ReviewSession

            review_orch = ReviewOrchestrator(storage=_get_review_storage())

            # Try loading from S3 storage first, then fall back to pipeline_state
            review_session = review_orch.get_session(review_session_id)
            if not review_session:
                pipeline_state = load_pipeline_state_from_s3(target_session_id)
                if pipeline_state and pipeline_state.get("review_session"):
                    review_session = ReviewSession.from_dict(pipeline_state["review_session"])
                    review_orch.sessions[review_session.session_id] = review_session
                    # Migrate to S3ReviewStorage for future direct access
                    if review_orch.storage:
                        review_orch.storage.save_session(review_session.to_dict())

            if not review_session:
                yield format_sse_event("error", {
                    "error": f"No review session found for {target_session_id}",
                    "error_type": "NotFoundError",
                    "session_id": target_session_id,
                })
                return

            pending_items = review_orch.get_pending_review_items(review_session_id)
            yield format_sse_event("review_items", {
                "session_id": target_session_id,
                "review_session_id": review_session_id,
                "pending_count": len(pending_items),
                "total_items": len(review_session.items),
                "auto_approved_count": review_session.auto_approved_count,
                "items": [item.to_dict() for item in pending_items],
                "summary": review_session.to_dict().get("summary", {}),
            })
            return

        # =============================================================
        # HITL Action: submit_review
        # =============================================================
        if action == "submit_review":
            target_session_id = payload.get("session_id", "")
            review_id = payload.get("review_id", "")
            decision_str = payload.get("decision", "").upper()
            modified_answer = payload.get("modified_answer")
            feedback = payload.get("feedback")
            reviewer_id = payload.get("reviewer_id", "frontend_user")

            if not review_id or not decision_str:
                yield format_sse_event("error", {
                    "error": "Missing required fields: review_id and decision",
                    "error_type": "ValidationError",
                    "session_id": target_session_id,
                })
                return

            review_session_id = f"review-{target_session_id}"

            from wafr.agents.review_orchestrator import ReviewOrchestrator, ReviewSession
            from wafr.models.review_item import ReviewDecision

            review_orch = ReviewOrchestrator(storage=_get_review_storage())

            # Try S3 storage first, then pipeline_state fallback
            review_session = review_orch.get_session(review_session_id)
            if not review_session:
                pipeline_state = load_pipeline_state_from_s3(target_session_id)
                if pipeline_state and pipeline_state.get("review_session"):
                    review_session = ReviewSession.from_dict(pipeline_state["review_session"])
                    review_orch.sessions[review_session.session_id] = review_session
                    # Migrate to S3ReviewStorage for future direct access
                    if review_orch.storage:
                        review_orch.storage.save_session(review_session.to_dict())
                else:
                    yield format_sse_event("error", {
                        "error": f"No review session found for {target_session_id}",
                        "error_type": "NotFoundError",
                        "session_id": target_session_id,
                    })
                    return

            try:
                decision = ReviewDecision(decision_str)
            except ValueError:
                yield format_sse_event("error", {
                    "error": f"Invalid decision: {decision_str}. Must be APPROVE, MODIFY, or REJECT.",
                    "error_type": "ValidationError",
                    "session_id": target_session_id,
                })
                return

            try:
                updated_item = review_orch.submit_review(
                    session_id=review_session_id,
                    review_id=review_id,
                    decision=decision,
                    reviewer_id=reviewer_id,
                    modified_answer=modified_answer,
                    feedback=feedback,
                )

                # Persist updated review session back to pipeline state too
                pipeline_state = load_pipeline_state_from_s3(target_session_id)
                if pipeline_state:
                    pipeline_state["review_session"] = review_session.to_dict()
                    pipeline_state["validated_answers"] = review_orch.get_validated_answers(review_session_id)
                    save_pipeline_state_to_s3(target_session_id, pipeline_state)

                yield format_sse_event("review_updated", {
                    "session_id": target_session_id,
                    "review_id": review_id,
                    "decision": decision.value,
                    "new_status": updated_item.status.value,
                    "question_id": updated_item.question_id,
                    "pillar": updated_item.pillar,
                    "remaining_pending": review_session.pending_review_count,
                    "item": updated_item.to_dict(),
                })
            except ValueError as ve:
                yield format_sse_event("error", {
                    "error": str(ve),
                    "error_type": "NotFoundError",
                    "session_id": target_session_id,
                })
            return

        # =============================================================
        # HITL Action: batch_approve
        # =============================================================
        if action == "batch_approve":
            target_session_id = payload.get("session_id", "")
            min_confidence = payload.get("min_confidence", 0.0)
            reviewer_id = payload.get("reviewer_id", "batch_approve")

            review_session_id = f"review-{target_session_id}"

            from wafr.agents.review_orchestrator import ReviewOrchestrator, ReviewSession
            from wafr.models.review_item import ReviewDecision, ReviewStatus

            review_orch = ReviewOrchestrator(storage=_get_review_storage())

            # Try S3 storage first, then pipeline_state fallback
            review_session = review_orch.get_session(review_session_id)
            if not review_session:
                pipeline_state = load_pipeline_state_from_s3(target_session_id)
                if pipeline_state and pipeline_state.get("review_session"):
                    review_session = ReviewSession.from_dict(pipeline_state["review_session"])
                    review_orch.sessions[review_session.session_id] = review_session
                    # Migrate to S3ReviewStorage for future direct access
                    if review_orch.storage:
                        review_orch.storage.save_session(review_session.to_dict())
                else:
                    yield format_sse_event("error", {
                        "error": f"No review session found for {target_session_id}",
                        "error_type": "NotFoundError",
                        "session_id": target_session_id,
                    })
                    return

            approved_count = 0
            for item in review_session.items:
                if item.status == ReviewStatus.PENDING and item.synthesized_answer.confidence >= min_confidence:
                    try:
                        review_orch.submit_review(
                            session_id=review_session_id,
                            review_id=item.review_id,
                            decision=ReviewDecision.APPROVE,
                            reviewer_id=reviewer_id,
                        )
                        approved_count += 1
                    except Exception as e:
                        logger.warning(f"[batch_approve] Failed to approve {item.review_id}: {e}")

            # Persist updated state to pipeline_state too
            pipeline_state = load_pipeline_state_from_s3(target_session_id)
            if pipeline_state:
                pipeline_state["review_session"] = review_session.to_dict()
                pipeline_state["validated_answers"] = review_orch.get_validated_answers(review_session_id)
                save_pipeline_state_to_s3(target_session_id, pipeline_state)

            yield format_sse_event("batch_approve_result", {
                "session_id": target_session_id,
                "approved_count": approved_count,
                "min_confidence": min_confidence,
                "remaining_pending": review_session.pending_review_count,
                "total_approved": review_session.auto_approved_count + approved_count,
                "summary": review_session.to_dict().get("summary", {}),
            })
            return

        # =============================================================
        # HITL Action: finalize_review (triggers Phase 2)
        # =============================================================
        if action == "finalize_review":
            target_session_id = payload.get("session_id", "")
            gen_report = payload.get("generate_report", True)
            env = payload.get("environment", "PRODUCTION")

            async for event in continue_with_reviewed_answers(
                session_id=target_session_id,
                generate_report=gen_report,
                environment=env,
            ):
                yield event
            return

        # Extract parameters
        transcript = payload.get("transcript")
        session_id = payload.get("session_id", f"agentcore-{int(time.time())}")
        if not transcript or (isinstance(transcript, str) and not transcript.strip()):
            yield format_sse_event("error", {
                "error": "Missing required field: transcript",
                "error_type": "ValidationError",
                "session_id": session_id
            })
            return

        MAX_TRANSCRIPT_SIZE = 500_000  # 500KB guard
        if len(transcript) > MAX_TRANSCRIPT_SIZE:
            yield format_sse_event("error", {
                "error": f"Transcript too large ({len(transcript)} chars). Maximum is {MAX_TRANSCRIPT_SIZE} chars.",
                "error_type": "ValidationError",
                "session_id": session_id
            })
            return

        client_name = _sanitize_text(payload.get("client_name", "AgentCore Client"))
        environment = payload.get("environment", "PRODUCTION")
        generate_report = payload.get("generate_report", True)
        fast_mode = payload.get("fast_mode", False)
        existing_workload_id = payload.get("existing_workload_id")
        
        logger.info(f"Processing session: {session_id}")
        logger.info(f"Client: {client_name}, Environment: {environment}")
        logger.info(f"Generate report: {generate_report}, Fast mode: {fast_mode}")
        
        # Stream processing events
        async for event in process_wafr_with_streaming(
            transcript=transcript,
            session_id=session_id,
            client_name=client_name,
            environment=environment,
            generate_report=generate_report,
            fast_mode=fast_mode,
            existing_workload_id=existing_workload_id,
        ):
            yield event
            
    except Exception as e:
        logger.error(f"Entrypoint error: {e}", exc_info=True)
        logger.error(f"Traceback: {traceback.format_exc()}")
        yield format_sse_event("error", {
            "error": str(e),
            "error_type": type(e).__name__,
            "session_id": session_id
        })


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    app.run()
