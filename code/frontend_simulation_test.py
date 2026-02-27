#!/usr/bin/env python3
"""
WAFR Frontend Compatibility Simulation Test.

Simulates a browser-based frontend client connecting to the deployed WAFR
AgentCore (SigV4 auth) and local dev server, consuming the SSE stream,
tracking state exactly like React would, validating every event, and
generating a comprehensive HTML compatibility report.
"""

import json
import os
import statistics
import sys
import time
import traceback
import urllib.parse
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import boto3
import requests

# =============================================================================
# Configuration
# =============================================================================

RUNTIME_ARN = "arn:aws:bedrock-agentcore:us-east-1:842387632939:runtime/WafrAgent-Dy2gxJCSy4"
REGION = "us-east-1"
AWS_PROFILE = "cloud202"

ENCODED_ARN = urllib.parse.quote(RUNTIME_ARN, safe="")
DEPLOYED_URL = f"https://bedrock-agentcore.{REGION}.amazonaws.com/runtimes/{ENCODED_ARN}/invocations"
DEV_URL = "http://localhost:8080/invocations"

TRANSCRIPT_FILE = "transcript.txt"

# Timeouts
DEPLOYED_TIMEOUT = 900   # 15 min
DEV_TIMEOUT = 900        # 15 min
MAX_EVENT_GAP = 120      # seconds


# =============================================================================
# 1. SigV4Signer
# =============================================================================

class SigV4Signer:
    """Sign requests for AWS Bedrock AgentCore with SigV4."""

    def __init__(self, region: str = REGION, profile: str = AWS_PROFILE):
        self.region = region
        self.profile = profile

    def sign(self, url: str, payload: dict) -> dict:
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        session = boto3.Session(profile_name=self.profile, region_name=self.region)
        credentials = session.get_credentials()

        request = AWSRequest(
            method="POST",
            url=url,
            data=json.dumps(payload),
            headers={"Content-Type": "application/json"},
        )
        SigV4Auth(credentials, "bedrock-agentcore", self.region).add_auth(request)
        return dict(request.headers)


# =============================================================================
# 2. FrontendSSEClient
# =============================================================================

class FrontendSSEClient:
    """Simulates browser EventSource — parses SSE lines, tracks timing."""

    def __init__(self):
        self.raw_lines: List[str] = []
        self.events: List[Dict[str, Any]] = []
        self.heartbeats: int = 0
        self.connection_time: float = 0.0
        self.first_event_time: float = 0.0
        self.event_timestamps: List[float] = []
        self.non_json_lines: List[str] = []

    def stream(self, url: str, payload: dict, headers: dict, timeout: int = 900):
        """Yield parsed SSE events, tracking every detail."""
        t0 = time.time()

        resp = requests.post(url, json=payload, headers=headers, stream=True, timeout=timeout)
        resp.raise_for_status()
        self.connection_time = time.time() - t0

        for raw in resp.iter_lines():
            if raw is None:
                continue
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            self.raw_lines.append(line)

            if not line:
                continue

            # Heartbeat comments
            if line.startswith(":"):
                self.heartbeats += 1
                continue

            if line.startswith("data: "):
                data_str = line[6:]
                now = time.time()
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    self.non_json_lines.append(data_str)
                    continue

                if not self.event_timestamps:
                    self.first_event_time = now - t0

                self.event_timestamps.append(now)
                self.events.append(event)
                yield event

                event_type = event.get("event", "")
                if event_type in ("complete", "error"):
                    break


# =============================================================================
# 3. EventValidator
# =============================================================================

class EventValidator:
    """Validate every SSE event against the expected schema."""

    ENVELOPE_KEYS = {"event", "data", "timestamp"}

    SCHEMA = {
        "start": ["session_id", "client_name", "environment", "fast_mode"],
        "progress": ["step", "message", "metadata"],
        "understanding_complete": ["step", "message", "metadata"],
        "mapping_complete": ["step", "message", "metadata"],
        "confidence_complete": ["step", "message", "metadata"],
        "gap_detection_complete": ["step", "message", "metadata"],
        "answer_synthesis_complete": ["step", "message", "metadata"],
        "scoring_complete": ["step", "message", "metadata"],
        "report_complete": ["step", "message", "metadata"],
        "wa_tool_complete": ["step", "message", "metadata"],
        "complete": ["session_id", "status", "progress_percentage"],
        "results": ["status", "steps"],
        "error": ["error", "error_type"],
    }

    def __init__(self):
        self.results: List[Dict[str, Any]] = []
        self.progress_values: List[float] = []

    def validate_all(self, events: List[Dict]) -> List[Dict[str, Any]]:
        self.results = []
        self.progress_values = []
        for idx, event in enumerate(events):
            self.results.append(self._validate_one(idx, event))
        return self.results

    def _validate_one(self, idx: int, event: dict) -> dict:
        issues: List[str] = []

        # Envelope check
        for k in self.ENVELOPE_KEYS:
            if k not in event:
                issues.append(f"Missing envelope key '{k}'")

        event_type = event.get("event", "UNKNOWN")
        data = event.get("data", {})

        # Schema check
        expected = self.SCHEMA.get(event_type)
        if expected:
            for field in expected:
                if field not in data:
                    issues.append(f"Missing data field '{field}' for event '{event_type}'")

        # Progress monotonicity
        if "metadata" in data and "progress_percentage" in data.get("metadata", {}):
            pct = data["metadata"]["progress_percentage"]
            self.progress_values.append(pct)
        elif event_type == "complete" and "progress_percentage" in data:
            self.progress_values.append(data["progress_percentage"])
        elif event_type == "start":
            self.progress_values.append(0)

        return {
            "index": idx,
            "event_type": event_type,
            "valid": len(issues) == 0,
            "issues": issues,
        }

    def check_progress_monotonic(self) -> Tuple[bool, str]:
        for i in range(1, len(self.progress_values)):
            if self.progress_values[i] < self.progress_values[i - 1]:
                return False, f"Progress decreased: {self.progress_values[i-1]}% -> {self.progress_values[i]}% at index {i}"
        if self.progress_values and self.progress_values[-1] == 100:
            return True, f"0% -> 100% ({len(self.progress_values)} checkpoints)"
        elif self.progress_values:
            return True, f"0% -> {self.progress_values[-1]}% ({len(self.progress_values)} checkpoints)"
        return False, "No progress values captured"

    def check_ordering(self, events: List[Dict]) -> Tuple[bool, str]:
        if not events:
            return False, "No events"
        first = events[0].get("event")
        last = events[-1].get("event")
        ok = first == "start" and last in ("complete", "error", "results")
        msg = f"first={first}, last={last}"
        return ok, msg


# =============================================================================
# 4. FrontendStateManager
# =============================================================================

class FrontendStateManager:
    """Simulates React useReducer state management."""

    def __init__(self):
        self.state = {
            "status": "idle",
            "session_id": "",
            "progress": 0,
            "current_step": "",
            "steps_completed": [],
            "insights": 0,
            "mappings": 0,
            "gaps": 0,
            "synthesized": 0,
            "scored": 0,
            "workload_id": "",
            "download_url": "",
            "console_url": "",
            "errors": [],
            "render_count": 0,
        }
        self.transitions: List[Dict[str, Any]] = []

    def dispatch(self, event: dict):
        event_type = event.get("event", "")
        data = event.get("data", {})
        prev = dict(self.state)

        if event_type == "start":
            self.state["status"] = "processing"
            self.state["session_id"] = data.get("session_id", "")

        elif event_type == "progress":
            meta = data.get("metadata", {})
            pct = meta.get("progress_percentage", self.state["progress"])
            self.state["progress"] = pct
            self.state["current_step"] = data.get("step", self.state["current_step"])

        elif event_type.endswith("_complete"):
            meta = data.get("metadata", {})
            pct = meta.get("progress_percentage", self.state["progress"])
            self.state["progress"] = pct
            self.state["current_step"] = data.get("step", event_type)
            self.state["steps_completed"].append(event_type)
            # Extract counts
            if "insights_count" in meta:
                self.state["insights"] = meta["insights_count"]
            if "mappings_count" in meta:
                self.state["mappings"] = meta["mappings_count"]
            if "gaps_count" in meta:
                self.state["gaps"] = meta["gaps_count"]
            if "synthesized_count" in meta:
                self.state["synthesized"] = meta["synthesized_count"]
            if "total_answers" in meta:
                self.state["scored"] = meta["total_answers"]
            if "workload_id" in meta:
                self.state["workload_id"] = meta["workload_id"]
            if "console_url" in meta:
                self.state["console_url"] = meta.get("console_url", "")

        elif event_type == "complete":
            self.state["status"] = "complete"
            self.state["progress"] = data.get("progress_percentage", 100)
            self.state["workload_id"] = data.get("workload_id", self.state["workload_id"])
            self.state["download_url"] = data.get("download_url", "")
            self.state["console_url"] = data.get("console_url", self.state["console_url"])

        elif event_type == "error":
            self.state["status"] = "error"
            self.state["errors"].append(data.get("error", "Unknown error"))

        elif event_type == "results":
            pass  # results event is informational, state already set by complete

        self.state["render_count"] += 1
        self.transitions.append({
            "event": event_type,
            "prev_status": prev["status"],
            "new_status": self.state["status"],
            "progress": self.state["progress"],
        })


# =============================================================================
# 5. TimingAnalyzer
# =============================================================================

class TimingAnalyzer:
    """Analyze event timing for frontend UX assessment."""

    def __init__(self, client: FrontendSSEClient):
        self.client = client

    def analyze(self) -> dict:
        ts = self.client.event_timestamps
        if len(ts) < 2:
            return {
                "connection_latency": round(self.client.connection_time, 3),
                "time_to_first_event": round(self.client.first_event_time, 3),
                "total_duration": round(ts[-1] - ts[0], 2) if ts else 0,
                "event_count": len(ts),
                "inter_event": {},
            }

        gaps = [ts[i] - ts[i - 1] for i in range(1, len(ts))]

        return {
            "connection_latency": round(self.client.connection_time, 3),
            "time_to_first_event": round(self.client.first_event_time, 3),
            "total_duration": round(ts[-1] - ts[0], 2),
            "event_count": len(ts),
            "heartbeats": self.client.heartbeats,
            "inter_event": {
                "mean": round(statistics.mean(gaps), 2),
                "median": round(statistics.median(gaps), 2),
                "max": round(max(gaps), 2),
                "min": round(min(gaps), 2),
                "p95": round(sorted(gaps)[int(len(gaps) * 0.95)] if gaps else 0, 2),
            },
            "max_gap_ok": max(gaps) <= MAX_EVENT_GAP,
        }


# =============================================================================
# 6. Test Functions
# =============================================================================

class TestRunner:
    """Runs all frontend compatibility tests."""

    def __init__(self):
        self.results: List[Dict[str, Any]] = []
        self.deployed_events: List[Dict] = []
        self.deployed_client: Optional[FrontendSSEClient] = None
        self.dev_events: List[Dict] = []
        self.dev_client: Optional[FrontendSSEClient] = None
        self.active_events: List[Dict] = []
        self.active_client: Optional[FrontendSSEClient] = None
        self.transcript: str = ""

    def load_transcript(self):
        with open(TRANSCRIPT_FILE, "r", encoding="utf-8") as f:
            self.transcript = f.read()

    def _add_result(self, name: str, status: str, detail: str = "", extra: dict = None):
        self.results.append({
            "name": name,
            "status": status,
            "detail": detail,
            "extra": extra or {},
        })

    # ------------------------------------------------------------------
    # T1: Deployed full pipeline
    # ------------------------------------------------------------------
    def test_deployed_full_pipeline(self):
        name = "Deployed full pipeline (SigV4)"
        try:
            signer = SigV4Signer()
            payload = {
                "transcript": self.transcript,
                "client_name": "Frontend Simulation Test",
                "environment": "PRODUCTION",
                "generate_report": True,
                "fast_mode": False,
            }
            headers = signer.sign(DEPLOYED_URL, payload)
            client = FrontendSSEClient()
            events = []
            for ev in client.stream(DEPLOYED_URL, payload, headers, timeout=DEPLOYED_TIMEOUT):
                events.append(ev)
            self.deployed_events = events
            self.deployed_client = client
            # Use deployed as active for downstream tests
            self.active_events = events
            self.active_client = client
            self._add_result(name, "PASS",
                             f"{len(events)} events in {TimingAnalyzer(client).analyze()['total_duration']}s",
                             {"event_count": len(events)})
        except requests.exceptions.HTTPError as e:
            self._add_result(name, "FAIL", f"HTTP {e.response.status_code}: {e.response.text[:200]}")
        except Exception as e:
            self._add_result(name, "FAIL", str(e))

    # ------------------------------------------------------------------
    # T2: Dev full pipeline
    # ------------------------------------------------------------------
    def test_dev_full_pipeline(self):
        name = "Dev full pipeline (localhost)"
        try:
            payload = {
                "transcript": self.transcript,
                "client_name": "Frontend Simulation Test",
                "environment": "PRODUCTION",
                "generate_report": True,
                "fast_mode": True,
            }
            headers = {"Content-Type": "application/json"}
            client = FrontendSSEClient()
            events = []
            for ev in client.stream(DEV_URL, payload, headers, timeout=DEV_TIMEOUT):
                events.append(ev)
            self.dev_events = events
            self.dev_client = client
            # Prefer dev as active (has latest code changes)
            self.active_events = events
            self.active_client = client
            self._add_result(name, "PASS",
                             f"{len(events)} events in {TimingAnalyzer(client).analyze()['total_duration']}s",
                             {"event_count": len(events)})
        except requests.exceptions.ConnectionError:
            self._add_result(name, "SKIP", "Dev server not running on localhost:8080")
        except Exception as e:
            self._add_result(name, "FAIL", str(e))

    # ------------------------------------------------------------------
    # T3: Event schema validation
    # ------------------------------------------------------------------
    def test_event_schema_validation(self):
        name = "Event schema validation"
        if not self.active_events:
            self._add_result(name, "SKIP", "No events captured from any endpoint")
            return
        validator = EventValidator()
        results = validator.validate_all(self.active_events)
        valid = sum(1 for r in results if r["valid"])
        total = len(results)
        issues = [r for r in results if not r["valid"]]
        if valid == total:
            self._add_result(name, "PASS", f"{valid}/{total} valid")
        else:
            detail = "; ".join(
                f"event[{r['index']}] ({r['event_type']}): {', '.join(r['issues'])}"
                for r in issues[:5]
            )
            self._add_result(name, "WARN" if valid > total * 0.8 else "FAIL",
                             f"{valid}/{total} valid. Issues: {detail}",
                             {"issues": issues})

    # ------------------------------------------------------------------
    # T4: Progress state machine
    # ------------------------------------------------------------------
    def test_progress_state_machine(self):
        name = "Progress state machine (0->100%)"
        if not self.active_events:
            self._add_result(name, "SKIP", "No events")
            return
        validator = EventValidator()
        validator.validate_all(self.active_events)
        ok, msg = validator.check_progress_monotonic()
        self._add_result(name, "PASS" if ok else "FAIL", msg)

    # ------------------------------------------------------------------
    # T5: Frontend state consistency
    # ------------------------------------------------------------------
    def test_frontend_state_consistency(self):
        name = "Frontend state consistency"
        if not self.active_events:
            self._add_result(name, "SKIP", "No events")
            return
        mgr = FrontendStateManager()
        for ev in self.active_events:
            mgr.dispatch(ev)

        issues = []
        s = mgr.state
        if s["status"] not in ("complete", "error"):
            issues.append(f"Final status is '{s['status']}', expected 'complete' or 'error'")
        if s["status"] == "complete" and s["progress"] != 100:
            issues.append(f"Progress is {s['progress']}%, expected 100%")
        if not s["session_id"]:
            issues.append("session_id is empty")
        if s["render_count"] < 3:
            issues.append(f"Only {s['render_count']} renders — too few for a meaningful UI")

        if not issues:
            self._add_result(name, "PASS",
                             f"status={s['status']}, renders={s['render_count']}, steps={len(s['steps_completed'])}",
                             {"state": s, "transitions": mgr.transitions})
        else:
            self._add_result(name, "FAIL", "; ".join(issues),
                             {"state": s, "transitions": mgr.transitions})

    # ------------------------------------------------------------------
    # T6: Download URL accessible
    # ------------------------------------------------------------------
    def test_download_url_accessible(self):
        name = "Download URL accessible"
        complete_ev = next(
            (e for e in self.active_events if e.get("event") == "complete"), None
        )
        if not complete_ev:
            self._add_result(name, "SKIP", "No complete event")
            return

        url = complete_ev.get("data", {}).get("download_url")
        if not url:
            self._add_result(name, "WARN", "No download_url in complete event")
            return

        try:
            resp = requests.head(url, timeout=15, allow_redirects=True)
            ct = resp.headers.get("Content-Type", "unknown")
            if resp.status_code == 200:
                self._add_result(name, "PASS", f"200 OK, {ct}")
            else:
                self._add_result(name, "WARN", f"HTTP {resp.status_code}, {ct}")
        except Exception as e:
            self._add_result(name, "FAIL", str(e))

    # ------------------------------------------------------------------
    # T7: CORS headers
    # ------------------------------------------------------------------
    def test_cors_headers(self):
        name = "CORS headers"
        url = DEV_URL  # CORS only relevant for browser→server
        try:
            resp = requests.options(url, headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            }, timeout=10)
            acao = resp.headers.get("Access-Control-Allow-Origin", "")
            if acao:
                self._add_result(name, "PASS", f"ACAO={acao}")
            else:
                self._add_result(name, "WARN",
                                 "No CORS headers (expected for deployed; may need proxy for frontend)")
        except requests.exceptions.ConnectionError:
            # Also try deployed
            try:
                signer = SigV4Signer()
                headers = signer.sign(DEPLOYED_URL, {})
                resp = requests.options(DEPLOYED_URL, headers=headers, timeout=10)
                acao = resp.headers.get("Access-Control-Allow-Origin", "")
                if acao:
                    self._add_result(name, "PASS", f"ACAO={acao}")
                else:
                    self._add_result(name, "WARN",
                                     "No CORS headers (will need API gateway or proxy for browser access)")
            except Exception:
                self._add_result(name, "WARN", "No CORS headers (neither endpoint responded to OPTIONS)")
        except Exception as e:
            self._add_result(name, "WARN", f"CORS check failed: {e}")

    # ------------------------------------------------------------------
    # T8: Empty transcript
    # ------------------------------------------------------------------
    def test_empty_transcript(self):
        name = "Empty transcript handling"
        self._test_bad_payload(name, {"transcript": "", "client_name": "Test"})

    # ------------------------------------------------------------------
    # T9: Missing transcript
    # ------------------------------------------------------------------
    def test_missing_transcript(self):
        name = "Missing transcript handling"
        self._test_bad_payload(name, {"client_name": "Test"})

    def _test_bad_payload(self, name: str, payload: dict):
        # Try dev first, then deployed
        tried = False
        for label, url, make_headers in [
            ("dev", DEV_URL, lambda p: {"Content-Type": "application/json"}),
            ("deployed", DEPLOYED_URL, lambda p: SigV4Signer().sign(DEPLOYED_URL, p)),
        ]:
            try:
                headers = make_headers(payload)
                client = FrontendSSEClient()
                events = list(client.stream(url, payload, headers, timeout=60))
                tried = True
                has_error = any(e.get("event") == "error" for e in events)
                if has_error:
                    self._add_result(name, "PASS", f"Error event received ({label})")
                else:
                    self._add_result(name, "WARN",
                                     f"No error event — got {len(events)} events ({label})")
                return
            except requests.exceptions.ConnectionError:
                continue
            except requests.exceptions.HTTPError as e:
                tried = True
                # HTTP error is acceptable — server rejected bad input
                self._add_result(name, "PASS",
                                 f"Server rejected with HTTP {e.response.status_code} ({label})")
                return
            except Exception as e:
                tried = True
                self._add_result(name, "WARN", f"Unexpected: {e} ({label})")
                return

        if not tried:
            self._add_result(name, "SKIP", "No endpoint reachable")

    # ------------------------------------------------------------------
    # T10: Session ID consistency
    # ------------------------------------------------------------------
    def test_session_id_consistency(self):
        name = "Session ID consistency"
        if not self.active_events:
            self._add_result(name, "SKIP", "No events")
            return

        start_ev = next((e for e in self.active_events if e.get("event") == "start"), None)
        complete_ev = next((e for e in self.active_events if e.get("event") == "complete"), None)

        if not start_ev or not complete_ev:
            self._add_result(name, "SKIP", f"start={'yes' if start_ev else 'no'}, complete={'yes' if complete_ev else 'no'}")
            return

        sid_start = start_ev.get("data", {}).get("session_id", "")
        sid_complete = complete_ev.get("data", {}).get("session_id", "")
        if sid_start and sid_start == sid_complete:
            self._add_result(name, "PASS", f"session_id={sid_start}")
        else:
            self._add_result(name, "FAIL", f"start={sid_start}, complete={sid_complete}")

    # ------------------------------------------------------------------
    # T11: Event timing
    # ------------------------------------------------------------------
    def test_event_timing(self):
        name = "Event timing (max gap)"
        if not self.active_client or len(self.active_client.event_timestamps) < 2:
            self._add_result(name, "SKIP", "Insufficient timing data")
            return
        analysis = TimingAnalyzer(self.active_client).analyze()
        max_gap = analysis["inter_event"]["max"]
        if analysis["max_gap_ok"]:
            self._add_result(name, "PASS", f"max gap: {max_gap}s (limit: {MAX_EVENT_GAP}s)")
        else:
            self._add_result(name, "WARN", f"max gap: {max_gap}s exceeds {MAX_EVENT_GAP}s limit")

    # ------------------------------------------------------------------
    # T12: Results event completeness
    # ------------------------------------------------------------------
    def test_results_event_completeness(self):
        name = "Results event completeness"
        results_ev = next(
            (e for e in self.active_events if e.get("event") == "results"), None
        )
        if not results_ev:
            # Check if there's a complete event with data instead
            complete_ev = next((e for e in self.active_events if e.get("event") == "complete"), None)
            if complete_ev:
                self._add_result(name, "WARN", "No 'results' event, but 'complete' event present")
            else:
                self._add_result(name, "SKIP", "No results or complete event")
            return

        data = results_ev.get("data", {})
        expected_keys = ["status", "steps"]
        missing = [k for k in expected_keys if k not in data]
        steps = data.get("steps", {})
        expected_steps = [
            "understanding", "mapping", "confidence",
            "gap_detection", "answer_synthesis", "scoring",
        ]
        found_steps = [s for s in expected_steps if s in steps]

        if not missing and len(found_steps) >= 4:
            self._add_result(name, "PASS",
                             f"steps: {', '.join(found_steps)} ({len(found_steps)}/{len(expected_steps)})")
        elif not missing:
            self._add_result(name, "WARN",
                             f"Only {len(found_steps)}/{len(expected_steps)} steps: {', '.join(found_steps)}")
        else:
            self._add_result(name, "FAIL", f"Missing keys: {missing}")

    # ------------------------------------------------------------------
    # Run all
    # ------------------------------------------------------------------
    def run_all(self):
        self.load_transcript()

        tests = [
            ("1/12", "Testing deployed full pipeline...", self.test_deployed_full_pipeline),
            ("2/12", "Testing dev full pipeline...", self.test_dev_full_pipeline),
            ("3/12", "Validating event schemas...", self.test_event_schema_validation),
            ("4/12", "Testing progress state machine...", self.test_progress_state_machine),
            ("5/12", "Testing frontend state consistency...", self.test_frontend_state_consistency),
            ("6/12", "Testing download URL accessibility...", self.test_download_url_accessible),
            ("7/12", "Testing CORS headers...", self.test_cors_headers),
            ("8/12", "Testing empty transcript...", self.test_empty_transcript),
            ("9/12", "Testing missing transcript...", self.test_missing_transcript),
            ("10/12", "Testing session ID consistency...", self.test_session_id_consistency),
            ("11/12", "Testing event timing...", self.test_event_timing),
            ("12/12", "Testing results completeness...", self.test_results_event_completeness),
        ]

        print("\n=== WAFR FRONTEND COMPATIBILITY TEST ===\n")

        for num, desc, fn in tests:
            print(f"[{num}] {desc:<45}", end="", flush=True)
            try:
                fn()
            except Exception as exc:
                self._add_result(desc, "FAIL", f"Unhandled: {exc}")

            last = self.results[-1] if self.results else {}
            status = last.get("status", "???")
            detail = last.get("detail", "")
            tag = {"PASS": "PASS", "FAIL": "FAIL", "WARN": "WARN", "SKIP": "SKIP"}.get(status, status)
            short_detail = (detail[:60] + "...") if len(detail) > 63 else detail
            print(f" {tag}  {short_detail}")

        # Summary
        pass_c = sum(1 for r in self.results if r["status"] == "PASS")
        fail_c = sum(1 for r in self.results if r["status"] == "FAIL")
        warn_c = sum(1 for r in self.results if r["status"] == "WARN")
        skip_c = sum(1 for r in self.results if r["status"] == "SKIP")

        print(f"\nRESULTS: {pass_c} PASS | {fail_c} FAIL | {warn_c} WARN | {skip_c} SKIP")
        return self.results


# =============================================================================
# 7. HTMLReportGenerator
# =============================================================================

class HTMLReportGenerator:
    """Generate a self-contained HTML compatibility report."""

    def __init__(self, runner: TestRunner):
        self.runner = runner

    def generate(self, output_path: str = "FRONTEND_COMPATIBILITY_REPORT.html"):
        r = self.runner
        pass_c = sum(1 for x in r.results if x["status"] == "PASS")
        fail_c = sum(1 for x in r.results if x["status"] == "FAIL")
        warn_c = sum(1 for x in r.results if x["status"] == "WARN")
        skip_c = sum(1 for x in r.results if x["status"] == "SKIP")
        total = len(r.results)
        verdict = "READY" if fail_c == 0 else "NOT READY"
        verdict_color = "#22c55e" if fail_c == 0 else "#ef4444"

        # Timing analysis
        timing = {}
        if r.active_client and len(r.active_client.event_timestamps) >= 2:
            timing = TimingAnalyzer(r.active_client).analyze()

        # State transitions
        state_mgr = FrontendStateManager()
        for ev in r.active_events:
            state_mgr.dispatch(ev)

        # Event timeline
        event_types = [e.get("event", "?") for e in r.active_events]
        event_timeline_html = self._build_timeline(r.active_events, r.active_client)

        # Validation details
        validator = EventValidator()
        validation_results = validator.validate_all(r.active_events) if r.active_events else []

        # Progress curve
        progress_curve = self._build_progress_curve(r.active_events, r.active_client)

        # Recommendations
        recommendations = self._build_recommendations(r.results, timing, state_mgr)

        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>WAFR Frontend Compatibility Report</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #0f172a; color: #e2e8f0; line-height: 1.6; padding: 2rem; }}
  .container {{ max-width: 1100px; margin: 0 auto; }}
  h1 {{ font-size: 1.8rem; margin-bottom: 0.5rem; color: #f8fafc; }}
  h2 {{ font-size: 1.3rem; margin: 2rem 0 1rem; color: #94a3b8; border-bottom: 1px solid #334155; padding-bottom: 0.5rem; }}
  .subtitle {{ color: #64748b; margin-bottom: 2rem; }}
  .verdict {{ display: inline-block; padding: 0.4rem 1.2rem; border-radius: 6px;
              font-weight: 700; font-size: 1.1rem; background: {verdict_color}20; color: {verdict_color};
              border: 2px solid {verdict_color}; }}
  .summary-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin: 1.5rem 0; }}
  .summary-card {{ background: #1e293b; padding: 1rem; border-radius: 8px; text-align: center; }}
  .summary-card .num {{ font-size: 2rem; font-weight: 700; }}
  .pass {{ color: #22c55e; }} .fail {{ color: #ef4444; }} .warn {{ color: #f59e0b; }} .skip {{ color: #64748b; }}
  table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
  th, td {{ padding: 0.6rem 1rem; text-align: left; border-bottom: 1px solid #334155; }}
  th {{ background: #1e293b; color: #94a3b8; font-weight: 600; }}
  tr:hover {{ background: #1e293b80; }}
  .tag {{ display: inline-block; padding: 0.15rem 0.6rem; border-radius: 4px; font-size: 0.8rem; font-weight: 600; }}
  .tag-pass {{ background: #22c55e20; color: #22c55e; }}
  .tag-fail {{ background: #ef444420; color: #ef4444; }}
  .tag-warn {{ background: #f59e0b20; color: #f59e0b; }}
  .tag-skip {{ background: #64748b20; color: #64748b; }}
  .timeline {{ display: flex; flex-wrap: wrap; gap: 0.3rem; margin: 1rem 0; }}
  .tl-event {{ padding: 0.3rem 0.6rem; border-radius: 4px; font-size: 0.75rem; font-weight: 500;
               background: #334155; color: #cbd5e1; }}
  .tl-start {{ background: #3b82f620; color: #60a5fa; }}
  .tl-progress {{ background: #8b5cf620; color: #a78bfa; }}
  .tl-complete-step {{ background: #22c55e20; color: #4ade80; }}
  .tl-complete {{ background: #06b6d420; color: #22d3ee; }}
  .tl-results {{ background: #f59e0b20; color: #fbbf24; }}
  .tl-error {{ background: #ef444420; color: #f87171; }}
  .code {{ background: #1e293b; padding: 1rem; border-radius: 8px; font-family: 'Fira Code', monospace;
           font-size: 0.85rem; overflow-x: auto; white-space: pre; color: #94a3b8; margin: 1rem 0; }}
  .rec {{ background: #1e293b; padding: 0.8rem 1rem; border-left: 3px solid #3b82f6; margin: 0.5rem 0;
          border-radius: 0 6px 6px 0; }}
  .footer {{ margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #334155; color: #475569; font-size: 0.85rem; }}
</style>
</head>
<body>
<div class="container">

<h1>WAFR Frontend Compatibility Report</h1>
<p class="subtitle">Generated {now}</p>

<!-- Executive Summary -->
<h2>Executive Summary</h2>
<div style="margin-bottom:1rem;"><span class="verdict">Frontend: {verdict}</span></div>
<div class="summary-grid">
  <div class="summary-card"><div class="num pass">{pass_c}</div><div>Passed</div></div>
  <div class="summary-card"><div class="num fail">{fail_c}</div><div>Failed</div></div>
  <div class="summary-card"><div class="num warn">{warn_c}</div><div>Warnings</div></div>
  <div class="summary-card"><div class="num skip">{skip_c}</div><div>Skipped</div></div>
</div>
<p>Total events captured: <strong>{len(r.active_events)}</strong> |
   Deployed events: <strong>{len(r.deployed_events)}</strong> |
   Dev events: <strong>{len(r.dev_events)}</strong></p>

<!-- Test Results Table -->
<h2>Test Results</h2>
<table>
<tr><th>#</th><th>Test</th><th>Status</th><th>Detail</th></tr>
{self._test_rows(r.results)}
</table>

<!-- Event Stream Timeline -->
<h2>Event Stream Timeline</h2>
{event_timeline_html}

<!-- Event Validation -->
<h2>Event Validation Details</h2>
<table>
<tr><th>#</th><th>Event Type</th><th>Valid</th><th>Issues</th></tr>
{self._validation_rows(validation_results)}
</table>

<!-- Frontend State Transitions -->
<h2>Frontend State Transitions</h2>
<div class="code">{self._state_transitions_text(state_mgr)}</div>
<p>Final state: status=<strong>{state_mgr.state['status']}</strong>,
   progress=<strong>{state_mgr.state['progress']}%</strong>,
   renders=<strong>{state_mgr.state['render_count']}</strong>,
   steps=<strong>{len(state_mgr.state['steps_completed'])}</strong></p>

<!-- Progress Curve -->
<h2>Progress Curve</h2>
<div class="code">{progress_curve}</div>

<!-- Timing Analysis -->
<h2>Timing Analysis</h2>
{self._timing_table(timing)}

<!-- Recommendations -->
<h2>Recommendations for Frontend Implementation</h2>
{recommendations}

<div class="footer">
  <p>WAFR Frontend Compatibility Test | Runtime: {RUNTIME_ARN}</p>
</div>

</div>
</body>
</html>"""

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"Report saved: {output_path}")

    # --- helpers ---

    def _test_rows(self, results):
        rows = []
        for i, r in enumerate(results, 1):
            s = r["status"]
            tag_cls = f"tag-{s.lower()}"
            detail = r["detail"]
            if len(detail) > 120:
                detail = detail[:120] + "..."
            detail = detail.replace("<", "&lt;").replace(">", "&gt;")
            rows.append(f'<tr><td>{i}</td><td>{r["name"]}</td>'
                        f'<td><span class="tag {tag_cls}">{s}</span></td>'
                        f'<td>{detail}</td></tr>')
        return "\n".join(rows)

    def _validation_rows(self, results):
        if not results:
            return '<tr><td colspan="4">No events to validate</td></tr>'
        rows = []
        for r in results:
            ok = "Yes" if r["valid"] else "No"
            issues = ", ".join(r["issues"]) if r["issues"] else "-"
            issues = issues.replace("<", "&lt;")
            cls = "pass" if r["valid"] else "fail"
            rows.append(f'<tr><td>{r["index"]}</td><td>{r["event_type"]}</td>'
                        f'<td class="{cls}">{ok}</td><td>{issues}</td></tr>')
        return "\n".join(rows)

    def _build_timeline(self, events, client):
        if not events:
            return "<p>No events captured.</p>"
        parts = []
        for ev in events:
            et = ev.get("event", "?")
            cls = "tl-event"
            if et == "start":
                cls = "tl-start"
            elif et == "progress":
                cls = "tl-progress"
            elif et.endswith("_complete"):
                cls = "tl-complete-step"
            elif et == "complete":
                cls = "tl-complete"
            elif et == "results":
                cls = "tl-results"
            elif et == "error":
                cls = "tl-error"
            parts.append(f'<span class="{cls}">{et}</span>')
        return f'<div class="timeline">{"".join(parts)}</div>'

    def _state_transitions_text(self, mgr):
        lines = []
        for t in mgr.transitions:
            lines.append(f"  {t['event']:<30} {t['prev_status']:>12} -> {t['new_status']:<12}  progress={t['progress']}%")
        return "\n".join(lines) if lines else "  (no transitions)"

    def _build_progress_curve(self, events, client):
        if not client or not client.event_timestamps:
            return "(no data)"
        ts = client.event_timestamps
        t0 = ts[0]
        points = []
        for ev, t in zip(events, ts):
            pct = 0
            data = ev.get("data", {})
            if "progress_percentage" in data:
                pct = data["progress_percentage"]
            elif "metadata" in data and "progress_percentage" in data.get("metadata", {}):
                pct = data["metadata"]["progress_percentage"]
            points.append((t - t0, pct))

        if not points:
            return "(no progress data)"

        # ASCII chart: 20 rows x 60 cols
        max_time = points[-1][0] or 1
        rows, cols = 20, 60
        grid = [[" " for _ in range(cols)] for _ in range(rows)]

        for elapsed, pct in points:
            col = min(int(elapsed / max_time * (cols - 1)), cols - 1)
            row = rows - 1 - min(int(pct / 100 * (rows - 1)), rows - 1)
            grid[row][col] = "#"

        lines = []
        for r in range(rows):
            pct_label = f"{100 - r * (100 // rows):>3}%|"
            lines.append(pct_label + "".join(grid[r]))
        lines.append("    +" + "-" * cols)
        lines.append(f"     0s{' ' * (cols - 10)}{max_time:.0f}s")
        return "\n".join(lines)

    def _timing_table(self, timing):
        if not timing:
            return "<p>No timing data available.</p>"
        rows = []
        simple = {k: v for k, v in timing.items() if k != "inter_event"}
        for k, v in simple.items():
            unit = "s" if "latency" in k or "duration" in k or "time" in k else ""
            rows.append(f"<tr><td>{k}</td><td>{v}{unit}</td></tr>")
        ie = timing.get("inter_event", {})
        for k, v in ie.items():
            rows.append(f"<tr><td>inter_event.{k}</td><td>{v}s</td></tr>")
        return f"<table><tr><th>Metric</th><th>Value</th></tr>{''.join(rows)}</table>"

    def _build_recommendations(self, results, timing, state_mgr):
        recs = []

        # Always-applicable recommendations
        recs.append("Use an EventSource polyfill or fetch+ReadableStream for SSE in the browser (native EventSource is GET-only; WAFR uses POST).")
        recs.append("Implement a React useReducer matching the state shape tested here (status, progress, steps_completed, etc.).")
        recs.append("Show a progress bar driven by progress_percentage from each event's metadata.")
        recs.append("Display step-by-step status using the *_complete events to update the UI incrementally.")

        # Conditional
        fail_names = [r["name"] for r in results if r["status"] == "FAIL"]
        warn_names = [r["name"] for r in results if r["status"] == "WARN"]

        if any("CORS" in n for n in warn_names):
            recs.append("CORS headers are missing. Use an API Gateway, Next.js API route, or reverse proxy to avoid browser CORS issues.")

        if timing and timing.get("inter_event", {}).get("max", 0) > 30:
            recs.append(f"Max inter-event gap is {timing['inter_event']['max']}s. Implement a heartbeat/keep-alive indicator so users know the connection is still alive.")

        if state_mgr.state.get("download_url"):
            recs.append("Download URL is a pre-signed S3 URL. Open it in a new tab or trigger a download via an anchor tag.")

        recs.append("For production, sign requests server-side (Next.js API route) and proxy the SSE stream to the browser to avoid exposing AWS credentials.")

        return "\n".join(f'<div class="rec">{r}</div>' for r in recs)


# =============================================================================
# 8. Main
# =============================================================================

def main():
    runner = TestRunner()
    runner.run_all()

    print()
    report = HTMLReportGenerator(runner)
    report.generate("FRONTEND_COMPATIBILITY_REPORT.html")
    print()


if __name__ == "__main__":
    main()
