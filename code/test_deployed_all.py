#!/usr/bin/env python3
"""
WAFR AgentCore - Deployed Version Exhaustive Test Suite
Tests against the DEPLOYED agent using `agentcore invoke`.
Saves all output to test_deployed_results.txt
"""

import json, sys, time, os, subprocess
from datetime import datetime, timezone

LOG = "test_deployed_results.txt"
TRANSCRIPT_FILE = "transcript.txt"

_lf = None
def L(m):
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]
    line = f"[{ts}] {m}"
    print(line)
    if _lf: _lf.write(line+"\n"); _lf.flush()

def parse_json_stream(text):
    """Parse multiple JSON objects from agentcore invoke output.
    The output wraps long lines, so we join them first then parse."""
    events = []
    decoder = json.JSONDecoder()
    # agentcore invoke wraps long lines - join to single line for proper parsing
    text = text.replace('\n', ' ').strip()
    pos = 0
    while pos < len(text):
        while pos < len(text) and text[pos] != '{':
            pos += 1
        if pos >= len(text):
            break
        try:
            obj, end_pos = decoder.raw_decode(text, pos)
            events.append(obj)
            pos = end_pos
        except json.JSONDecodeError:
            pos += 1
    return events

def invoke(payload, timeout=700):
    """Invoke deployed agent via agentcore invoke CLI and parse SSE events."""
    events = []
    t0 = time.time()
    try:
        payload_str = json.dumps(payload)
        result = subprocess.run(
            ["agentcore", "invoke", payload_str],
            capture_output=True, text=True, timeout=timeout,
            cwd=os.path.dirname(os.path.abspath(__file__))
        )
        # Combine stdout (main output) - stderr has pydantic warnings
        output = result.stdout
        # Parse all JSON objects from the concatenated stream
        raw_events = parse_json_stream(output)
        for e in raw_events:
            e["_at"] = round(time.time()-t0, 2)
            events.append(e)
        # Also try stderr for any events
        if not events:
            all_output = result.stdout + result.stderr
            raw_events = parse_json_stream(all_output)
            for e in raw_events:
                e["_at"] = round(time.time()-t0, 2)
                events.append(e)
        return {"events": events, "raw": (result.stdout[:1000] + result.stderr[:1000]), "elapsed": time.time()-t0, "returncode": result.returncode}
    except subprocess.TimeoutExpired:
        return {"error": f"Timeout {timeout}s", "events": events, "elapsed": time.time()-t0}
    except Exception as ex:
        return {"error": str(ex), "events": events, "elapsed": time.time()-t0}

P=0; F=0; tests=[]
def chk(label, ok, detail=""):
    global P,F
    if ok: P+=1; tag="PASS"
    else: F+=1; tag="FAIL"
    L(f"  [{tag}] {label}" + (f"  ({detail})" if detail else ""))
    return ok

def section(name):
    L(f"\n{'='*90}\n  {name}\n{'='*90}")
    tests.append(name)

def main():
    global _lf
    _lf = open(LOG,"w",encoding="utf-8")
    L("WAFR AgentCore DEPLOYED Exhaustive Test Suite")
    L(f"Started: {datetime.now(timezone.utc).isoformat()}")

    # Check agentcore available
    try:
        r = subprocess.run(["agentcore", "status"], capture_output=True, text=True, timeout=30)
        if "Ready" in r.stdout:
            L("Agent deployed and ready.\n")
        else:
            L(f"WARNING: Agent may not be ready: {r.stdout[:200]}")
    except Exception as e:
        L(f"ERROR: agentcore CLI not available: {e}")
        _lf.close()
        sys.exit(1)

    # Load transcript
    transcript = open(TRANSCRIPT_FILE, "r", encoding="utf-8").read()
    L(f"Transcript loaded: {len(transcript)} chars ({len(transcript)//1024}KB)\n")

    # ════════════════════════════════════════════════════════════
    # A. QUICK CONNECTIVITY TEST
    # ════════════════════════════════════════════════════════════
    section("A. CONNECTIVITY TEST (list_sessions)")
    res = invoke({"action":"list_sessions"}, timeout=30)
    if res.get("error"):
        chk("connectivity", False, res["error"])
    else:
        ev = res["events"]
        se = next((e for e in ev if e.get("event")=="sessions"), None)
        chk("sessions event received", se is not None)
        if se:
            d = se["data"]
            ss = d.get("sessions",[])
            chk("has sessions", len(ss)>=1, f"{len(ss)} sessions")
            chk("count matches", d.get("count")==len(ss))
            if ss:
                s = ss[0]
                for f in ["session_id","client_name","status","overall_score","grade","created_at"]:
                    chk(f"session has {f}", f in s)
                L(f"  Latest: {s.get('session_id','?')[:40]} score={s.get('overall_score')} grade={s.get('grade')}")

    # ════════════════════════════════════════════════════════════
    # B. FULL PIPELINE TEST (real transcript)
    # ════════════════════════════════════════════════════════════
    section("B. FULL PIPELINE TEST (real transcript, generate_report=True)")
    L("  Starting full pipeline - this will take 3-6 minutes...")
    res = invoke({
        "transcript": transcript,
        "client_name": "Deployed Test Suite",
        "environment": "PRODUCTION",
        "generate_report": True,
        "fast_mode": False
    }, timeout=700)

    sid = None
    if res.get("error") and not res.get("events"):
        chk("pipeline connected", False, res.get("error","unknown"))
    else:
        ev = res["events"]
        el = res["elapsed"]
        types = [e.get("event") for e in ev]
        tcounts = {}
        for t in types: tcounts[t]=tcounts.get(t,0)+1
        L(f"  Events: {len(ev)} in {el:.0f}s  Types: {tcounts}")

        chk("received events", len(ev)>0, str(len(ev)))
        chk("start event", "start" in types)
        chk("progress events", tcounts.get("progress",0)>5)
        chk("complete event", "complete" in types)
        chk("no error", "error" not in types)
        chk("heartbeat events", tcounts.get("heartbeat",0)>0, str(tcounts.get("heartbeat",0)))
        chk("results event", "results" in types)

        # progress monotonic
        pv=[e.get("data",{}).get("metadata",{}).get("progress_percentage",-1) for e in ev if e.get("event")=="progress"]
        pv=[p for p in pv if p>=0]
        if pv:
            chk("progress monotonic", all(pv[i]<=pv[i+1] for i in range(len(pv)-1)), f"{min(pv)}->{max(pv)}%")

        # step completion events
        for step in ["understanding_complete","mapping_complete","confidence_complete","gap_detection_complete","answer_synthesis_complete","scoring_complete"]:
            found = any(e.get("data",{}).get("step")==step for e in ev if e.get("event")=="progress")
            chk(f"step: {step}", found)

        # ENRICHED complete event
        ce = next((e for e in ev if e.get("event")=="complete"), None)
        if ce:
            cd = ce.get("data",{})
            sid = cd.get("session_id")
            chk("complete: session_id", bool(sid))
            chk("complete: status=completed", cd.get("status")=="completed")
            chk("complete: overall_score", isinstance(cd.get("overall_score"),(int,float)))
            chk("complete: grade", "grade" in cd)
            chk("complete: pillar_scores dict", isinstance(cd.get("pillar_scores"),dict) and len(cd.get("pillar_scores",{}))>0)
            chk("complete: insights_count>0", cd.get("insights_count",0)>0)
            chk("complete: gaps_count", "gaps_count" in cd)
            chk("complete: synthesized_count", "synthesized_count" in cd)
            chk("complete: avg_confidence", "avg_confidence" in cd)
            chk("complete: answered_questions>0", cd.get("answered_questions",0)>0)
            chk("complete: workload_id", bool(cd.get("workload_id")))
            chk("complete: download_url", bool(cd.get("download_url")))
            chk("complete: processing_time", bool(cd.get("processing_time")))
            chk("complete: progress=100", cd.get("progress_percentage")==100)
            chk("complete: scores dict", isinstance(cd.get("scores"),dict))
            chk("complete: no traceback", "traceback" not in cd)

            # HITL review_session
            rs = cd.get("review_session")
            chk("complete: has review_session", rs is not None)
            if rs:
                chk("review_session: has session_id", bool(rs.get("session_id")))
                chk("review_session: has status", "status" in rs)
                chk("review_session: has auto_approved", "auto_approved" in str(rs))
                chk("review_session: has pending", "pending" in str(rs))
                s = rs.get("summary", {})
                L(f"  HITL: auto_approved={s.get('auto_approved')} pending={s.get('pending_review')}")

            for pil in ["Operational Excellence","Security","Reliability","Performance Efficiency","Cost Optimization","Sustainability"]:
                chk(f"pillar: {pil}", pil in cd.get("pillar_scores",{}))

            L(f"\n  --- Complete Event Summary ---")
            L(f"  Score: {cd.get('overall_score')} | Grade: {cd.get('grade')}")
            L(f"  Insights: {cd.get('insights_count')} | Gaps: {cd.get('gaps_count')} | Synthesized: {cd.get('synthesized_count')}")
            L(f"  Confidence: {cd.get('avg_confidence')} | Answered: {cd.get('answered_questions')}")
            L(f"  Workload: {cd.get('workload_id')}")
            L(f"  Download: {str(cd.get('download_url',''))[:80]}...")
            L(f"  Pillar Scores: {json.dumps(cd.get('pillar_scores',{}),indent=4)}")

        # all events have timestamps
        chk("all events have timestamp", all("timestamp" in e for e in ev if e.get("event") not in ("PARSE_ERROR",)))

    # ════════════════════════════════════════════════════════════
    # C. SESSION PERSISTENCE
    # ════════════════════════════════════════════════════════════
    section("C1. GET SESSION DETAIL")
    if sid:
        r = invoke({"action":"get_session","session_id":sid}, 30)
        ev = r.get("events",[])
        de = next((e for e in ev if e.get("event")=="session_detail"), None)
        chk("session_detail event", de is not None)
        if de:
            d = de["data"]
            chk("correct session_id", d.get("session_id")==sid)
            chk("has scores", isinstance(d.get("scores"),dict))
            chk("has processing_time", isinstance(d.get("processing_time"),dict))
            chk("has download_url", "download_url" in d)

    section("C2. GET NON-EXISTENT SESSION")
    r = invoke({"action":"get_session","session_id":"fake-session-xyz-000"}, 30)
    ev = r.get("events",[])
    ee = next((e for e in ev if e.get("event")=="error"), None)
    chk("error for non-existent", ee is not None)
    if ee:
        d = ee["data"]
        chk("error_type=NotFoundError", d.get("error_type")=="NotFoundError")
        chk("no traceback", "traceback" not in d and "Traceback" not in str(d))

    # ════════════════════════════════════════════════════════════
    # D. INPUT VALIDATION EDGE CASES
    # ════════════════════════════════════════════════════════════
    section("D1. EMPTY TRANSCRIPT")
    r = invoke({"transcript":"","client_name":"empty"}, 30)
    ee = next((e for e in r.get("events",[]) if e.get("event")=="error"), None)
    chk("error returned", ee is not None)
    if ee: d=ee["data"]; chk("type=ValidationError",d.get("error_type")=="ValidationError")

    section("D2. MISSING TRANSCRIPT FIELD")
    r = invoke({"client_name":"no transcript"}, 30)
    ee = next((e for e in r.get("events",[]) if e.get("event")=="error"), None)
    chk("error returned", ee is not None)
    if ee: chk("mentions transcript","transcript" in ee.get("data",{}).get("error","").lower())

    section("D3. NULL TRANSCRIPT")
    r = invoke({"transcript":None}, 30)
    ee = next((e for e in r.get("events",[]) if e.get("event")=="error"), None)
    chk("error returned", ee is not None)

    section("D4. OVERSIZED TRANSCRIPT (>500KB)")
    big = "Test sentence for review. " * 21000  # ~546KB
    L(f"  Size: {len(big)} chars ({len(big)//1024}KB)")
    r = invoke({"transcript":big}, 30)
    ee = next((e for e in r.get("events",[]) if e.get("event")=="error"), None)
    chk("error returned", ee is not None)
    if ee: chk("mentions size","large" in ee.get("data",{}).get("error","").lower() or "500" in ee.get("data",{}).get("error",""))

    section("D5. WHITESPACE-ONLY TRANSCRIPT")
    r = invoke({"transcript":"   \n\t\n   "}, 30)
    ev = r.get("events",[])
    chk("handled gracefully", any(e.get("event") in ("error","complete","start") for e in ev))

    section("D6. EMPTY PAYLOAD {}")
    r = invoke({}, 30)
    ee = next((e for e in r.get("events",[]) if e.get("event")=="error"), None)
    chk("error returned", ee is not None)
    if ee: chk("no traceback","traceback" not in ee.get("data",{}))

    section("D7. UNICODE TRANSCRIPT")
    uni = "Architecture review. AWS Lambda — serverless. éàüñ 中文 Кириллица emoji. " * 10
    r = invoke({"transcript":uni,"client_name":"unicode"}, 60)
    ev = r.get("events",[])
    chk("received events", len(ev)>0)
    chk("has start or error", any(e.get("event") in ("start","error") for e in ev))

    section("D8. HTML/XSS INJECTION")
    xss = '<script>alert("XSS")</script><img src=x onerror=alert(1)> We use AWS Lambda. "; DROP TABLE;--'
    r = invoke({"transcript":xss,"client_name":"<script>alert(1)</script>"}, 60)
    ev = r.get("events",[])
    chk("received events", len(ev)>0)

    section("D9. EXTRA UNKNOWN FIELDS IN PAYLOAD")
    r = invoke({"transcript":"AWS Lambda serverless.","client_name":"extra","unknown_field":"ignored"}, 60)
    chk("accepted", any(e.get("event") in ("start","error") for e in r.get("events",[])))

    # ════════════════════════════════════════════════════════════
    # E. ACTION COMMANDS
    # ════════════════════════════════════════════════════════════
    section("E1. UNKNOWN ACTION")
    r = invoke({"action":"delete_everything"}, 30)
    ev = r.get("events",[])
    chk("handled (error or fallthrough)", len(ev)>0)

    section("E2. LIST SESSIONS SCHEMA CONSISTENCY")
    r = invoke({"action":"list_sessions"}, 30)
    se = next((e for e in r.get("events",[]) if e.get("event")=="sessions"), None)
    if se:
        d = se["data"]
        chk("has sessions list", isinstance(d.get("sessions"),list))
        chk("has count int", isinstance(d.get("count"),int))
        chk("has event field", se.get("event")=="sessions")
        chk("has timestamp", bool(se.get("timestamp")))

    section("E3. GET SESSION EMPTY ID")
    r = invoke({"action":"get_session","session_id":""}, 30)
    chk("error returned", any(e.get("event")=="error" for e in r.get("events",[])))

    # ════════════════════════════════════════════════════════════
    # F. HITL ACTIONS (if we have a session)
    # ════════════════════════════════════════════════════════════
    if sid:
        section("F1. GET REVIEW ITEMS")
        r = invoke({"action":"get_review_items","session_id":sid}, 30)
        ev = r.get("events",[])
        re_ev = next((e for e in ev if e.get("event")=="review_items"), None)
        chk("review_items event", re_ev is not None)
        if re_ev:
            d = re_ev["data"]
            chk("has review_session_id", bool(d.get("review_session_id")))
            chk("has items list", isinstance(d.get("items"),list))
            chk("has total_items", isinstance(d.get("total_items"),int))
            L(f"  Review items: {d.get('total_items')} total, {d.get('pending_count',0)} pending, {d.get('auto_approved_count',0)} auto-approved")

        section("F2. BATCH APPROVE")
        r = invoke({"action":"batch_approve","session_id":sid,"min_confidence":0.3}, 30)
        ev = r.get("events",[])
        ba_ev = next((e for e in ev if e.get("event")=="batch_approve_result"), None)
        chk("batch_approve event", ba_ev is not None)
        if ba_ev:
            d = ba_ev["data"]
            chk("has approved_count", isinstance(d.get("approved_count"),int))
            L(f"  Batch approved: {d.get('approved_count')}")

        section("F3. FINALIZE REVIEW")
        r = invoke({
            "action":"finalize_review",
            "session_id":sid,
            "generate_report": False,
            "environment": "PRODUCTION"
        }, 300)
        ev = r.get("events",[])
        chk("finalize returned events", len(ev)>0)
        # Check for phase2 completion or error
        has_complete = any(e.get("event") in ("phase2_complete","complete","error") for e in ev)
        chk("finalize has terminal event", has_complete)
    else:
        L("\n  SKIPPING HITL TESTS (no session_id from pipeline)")

    # ════════════════════════════════════════════════════════════
    # G. ERROR SCHEMA CONSISTENCY
    # ════════════════════════════════════════════════════════════
    section("G. ERROR SCHEMA CONSISTENCY (3 different errors)")
    for label, payload in [("empty",{}),("null",{"transcript":None}),("oversize",{"transcript":"x"*600000})]:
        r = invoke(payload, 30)
        ee = next((e for e in r.get("events",[]) if e.get("event")=="error"), None)
        if ee:
            d = ee["data"]
            chk(f"[{label}] has error", "error" in d)
            chk(f"[{label}] has error_type", "error_type" in d)
            chk(f"[{label}] has session_id", "session_id" in d)
            chk(f"[{label}] no traceback", "traceback" not in d)
            chk(f"[{label}] error is str", isinstance(d.get("error"),str))
        else:
            chk(f"[{label}] error event", False)

    # ════════════════════════════════════════════════════════════
    # H. RAPID SEQUENTIAL REQUESTS
    # ════════════════════════════════════════════════════════════
    section("H. 3 RAPID LIST_SESSIONS REQUESTS")
    ok = 0
    for i in range(3):
        r = invoke({"action":"list_sessions"}, 30)
        if any(e.get("event")=="sessions" for e in r.get("events",[])): ok+=1
    chk(f"all 3 succeeded", ok==3, f"{ok}/3")

    # ════════════════════════════════════════════════════════════
    # I. S3 PERSISTENCE VERIFICATION
    # ════════════════════════════════════════════════════════════
    section("I. S3 PERSISTENCE VERIFY")
    r = invoke({"action":"list_sessions"}, 30)
    se = next((e for e in r.get("events",[]) if e.get("event")=="sessions"), None)
    if se:
        ss = se["data"].get("sessions",[])
        chk("sessions persist", len(ss)>=1)
        pipeline_sessions = [s for s in ss if "Deployed Test" in (s.get("client_name") or "")]
        chk("deployed test session in manifest", len(pipeline_sessions)>=1)
        if pipeline_sessions:
            ps = pipeline_sessions[0]
            chk("persisted: has score", ps.get("overall_score",0) > 0)
            chk("persisted: has workload_id", bool(ps.get("workload_id")))
            chk("persisted: status=completed", ps.get("status")=="completed")

    # ════════════════════════════════════════════════════════════
    # SUMMARY
    # ════════════════════════════════════════════════════════════
    L(f"\n{'='*90}")
    L(f"  FINAL SUMMARY - DEPLOYED AGENT")
    L(f"{'='*90}")
    L(f"  Total checks: {P+F}")
    L(f"  Passed:       {P}")
    L(f"  Failed:       {F}")
    if F==0:
        L(f"  >>> ALL CHECKS PASSED <<<")
    else:
        L(f"  >>> {F} CHECKS FAILED <<<")
    L(f"\n  Log saved: {os.path.abspath(LOG)}")

    _lf.close()
    sys.exit(0 if F==0 else 1)

if __name__=="__main__":
    main()
