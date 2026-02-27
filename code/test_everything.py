#!/usr/bin/env python3
"""
WAFR AgentCore - Exhaustive Backend/Agent Test Suite
Saves ALL output to test_everything_results.txt
Focuses on session persistence, enriched events, edge cases, error handling.
"""

import json, sys, time, os, shutil
from datetime import datetime, timezone
import requests

URL = "http://localhost:8080/invocations"
TRANSCRIPT = "transcript.txt"
LOG = "test_everything_results.txt"
SERVER_LOG_SRC = "/tmp/agentcore_dev_server_full.log"

_lf = None
def L(m):
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]
    line = f"[{ts}] {m}"
    print(line)
    if _lf: _lf.write(line+"\n"); _lf.flush()

def send(payload, timeout=600):
    events, raw = [], []
    t0 = time.time()
    try:
        r = requests.post(URL, json=payload, stream=True, timeout=timeout)
        if r.status_code != 200:
            return {"error":f"HTTP {r.status_code}","body":r.text[:300],"events":[],"elapsed":time.time()-t0}
        for line in r.iter_lines():
            if not line: continue
            d = line.decode("utf-8","replace")
            raw.append(d)
            if d.startswith("data: "):
                try:
                    e = json.loads(d[6:]); e["_at"]=round(time.time()-t0,2); events.append(e)
                except: events.append({"event":"PARSE_ERROR","raw":d[6:][:200],"_at":round(time.time()-t0,2)})
    except requests.exceptions.ConnectionError:
        return {"error":"Connection refused","events":[],"elapsed":time.time()-t0}
    except requests.exceptions.Timeout:
        return {"error":f"Timeout {timeout}s","events":events,"elapsed":time.time()-t0}
    except Exception as ex:
        return {"error":str(ex),"events":events,"elapsed":time.time()-t0}
    return {"events":events,"raw":raw,"elapsed":time.time()-t0}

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
    L("WAFR AgentCore Exhaustive Test Suite")
    L(f"Target: {URL}")
    L(f"Started: {datetime.now(timezone.utc).isoformat()}")

    # connectivity
    try:
        requests.post(URL, json={"action":"list_sessions"}, timeout=5)
        L("Server reachable.\n")
    except:
        L("ERROR: Server not reachable. Run: AWS_PROFILE=cloud202 agentcore dev"); _lf.close(); sys.exit(1)

    transcript = open(TRANSCRIPT,"r",encoding="utf-8").read()
    L(f"Transcript loaded: {len(transcript)} chars ({len(transcript)//1024}KB)\n")

    # ════════════════════════════════════════════════════════════
    # A. FULL PIPELINE - 30KB real transcript
    # ════════════════════════════════════════════════════════════
    section("A. FULL PIPELINE TEST (30KB transcript, generate_report=True)")
    res = send({"transcript":transcript,"client_name":"Full Pipeline Test","environment":"PRODUCTION","generate_report":True,"fast_mode":False}, timeout=700)
    if res.get("error") and not res.get("events"):
        chk("pipeline connected", False, res["error"])
    else:
        ev = res["events"]; el = res["elapsed"]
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

        # timing gaps
        gaps=[ev[i]["_at"]-ev[i-1]["_at"] for i in range(1,len(ev))]
        if gaps:
            chk("max gap <20s (heartbeat)", max(gaps)<20, f"max={max(gaps):.1f}s")

        # step completion events
        for step in ["understanding_complete","mapping_complete","confidence_complete","gap_detection_complete","answer_synthesis_complete","scoring_complete"]:
            found = any(e.get("data",{}).get("step")==step for e in ev if e.get("event")=="progress")
            chk(f"step: {step}", found)

        # ENRICHED complete event
        ce = next((e for e in ev if e.get("event")=="complete"),None)
        sid = None
        if ce:
            cd = ce.get("data",{})
            sid = cd.get("session_id")
            chk("complete: session_id", bool(sid))
            chk("complete: status=completed", cd.get("status")=="completed")
            chk("complete: overall_score", isinstance(cd.get("overall_score"),(int,float)))
            chk("complete: grade", "grade" in cd)
            chk("complete: pillar_scores dict", isinstance(cd.get("pillar_scores"),dict) and len(cd.get("pillar_scores",{}))>0, f"{len(cd.get('pillar_scores',{}))} pillars")
            chk("complete: insights_count>0", cd.get("insights_count",0)>0, str(cd.get("insights_count")))
            chk("complete: gaps_count", "gaps_count" in cd)
            chk("complete: synthesized_count", "synthesized_count" in cd)
            chk("complete: avg_confidence", "avg_confidence" in cd)
            chk("complete: answered_questions>0", cd.get("answered_questions",0)>0)
            chk("complete: workload_id", bool(cd.get("workload_id")))
            chk("complete: download_url", bool(cd.get("download_url")))
            chk("complete: console_url", bool(cd.get("console_url")))
            chk("complete: processing_time", bool(cd.get("processing_time")))
            chk("complete: progress=100", cd.get("progress_percentage")==100)
            chk("complete: scores dict", isinstance(cd.get("scores"),dict))
            chk("complete: no traceback", "traceback" not in cd)
            for pil in ["Operational Excellence","Security","Reliability","Performance Efficiency","Cost Optimization","Sustainability"]:
                chk(f"pillar: {pil}", pil in cd.get("pillar_scores",{}))
            L(f"\n  --- Complete Event Summary ---")
            L(f"  Score: {cd.get('overall_score')} | Grade: {cd.get('grade')}")
            L(f"  Insights: {cd.get('insights_count')} | Gaps: {cd.get('gaps_count')} | Synthesized: {cd.get('synthesized_count')}")
            L(f"  Confidence: {cd.get('avg_confidence')} | Answered: {cd.get('answered_questions')}")
            L(f"  Workload: {cd.get('workload_id')}")
            L(f"  Download: {str(cd.get('download_url',''))[:80]}...")
            L(f"  Pillar Scores: {json.dumps(cd.get('pillar_scores',{}),indent=4)}")

        # start event
        se = next((e for e in ev if e.get("event")=="start"),None)
        if se:
            sd=se.get("data",{})
            chk("start: session_id", bool(sd.get("session_id")))
            chk("start: client_name", bool(sd.get("client_name")))
            chk("start: timestamp", bool(se.get("timestamp")))

        # all events have timestamps
        chk("all events have timestamp", all("timestamp" in e for e in ev if e.get("event")!="PARSE_ERROR"))
        chk("all events valid JSON", all(e.get("event")!="PARSE_ERROR" for e in ev))

    # ════════════════════════════════════════════════════════════
    # B. SESSION PERSISTENCE
    # ════════════════════════════════════════════════════════════
    section("B1. LIST SESSIONS (S3 persistence)")
    r = send({"action":"list_sessions"},15)
    ev = r.get("events",[])
    se = next((e for e in ev if e.get("event")=="sessions"),None)
    chk("sessions event", se is not None)
    if se:
        d=se["data"]; ss=d.get("sessions",[])
        chk("count matches", d.get("count")==len(ss))
        chk("sessions >= 1", len(ss)>=1, str(len(ss)))
        if ss:
            s=ss[0]
            for f in ["session_id","client_name","status","overall_score","grade","created_at","workload_id"]:
                chk(f"session has {f}", f in s)
            L(f"  Latest: {s.get('session_id','?')[:40]} score={s.get('overall_score')} grade={s.get('grade')}")

    section("B2. GET SESSION DETAIL")
    if sid:
        r = send({"action":"get_session","session_id":sid},15)
        ev = r.get("events",[])
        de = next((e for e in ev if e.get("event")=="session_detail"),None)
        chk("session_detail event", de is not None)
        if de:
            d=de["data"]
            chk("correct session_id", d.get("session_id")==sid)
            chk("has scores", isinstance(d.get("scores"),dict))
            chk("has pillar_scores", "pillar_scores" in d.get("scores",{}))
            chk("has insights_count", "insights_count" in d)
            chk("has processing_time", isinstance(d.get("processing_time"),dict))
            chk("has download_url", "download_url" in d)
            L(f"  Retrieved: score={d.get('scores',{}).get('overall_score')} status={d.get('status')}")

    section("B3. GET NON-EXISTENT SESSION")
    r = send({"action":"get_session","session_id":"fake-session-xyz-000"},15)
    ev = r.get("events",[])
    ee = next((e for e in ev if e.get("event")=="error"),None)
    chk("error for non-existent", ee is not None)
    if ee:
        d=ee["data"]
        chk("error_type=NotFoundError", d.get("error_type")=="NotFoundError")
        chk("no traceback", "traceback" not in d and "Traceback" not in str(d))

    # ════════════════════════════════════════════════════════════
    # C. INPUT VALIDATION EDGE CASES
    # ════════════════════════════════════════════════════════════
    section("C1. EMPTY TRANSCRIPT")
    r = send({"transcript":"","client_name":"empty"},15)
    ee = next((e for e in r.get("events",[]) if e.get("event")=="error"),None)
    chk("error returned", ee is not None)
    if ee: d=ee["data"]; chk("type=ValidationError",d.get("error_type")=="ValidationError"); chk("no traceback","traceback" not in d)

    section("C2. MISSING TRANSCRIPT FIELD")
    r = send({"client_name":"no transcript"},15)
    ee = next((e for e in r.get("events",[]) if e.get("event")=="error"),None)
    chk("error returned", ee is not None)
    if ee: chk("mentions transcript","transcript" in ee.get("data",{}).get("error","").lower())

    section("C3. NULL TRANSCRIPT")
    r = send({"transcript":None},15)
    ee = next((e for e in r.get("events",[]) if e.get("event")=="error"),None)
    chk("error returned", ee is not None)
    if ee: chk("type=ValidationError",ee.get("data",{}).get("error_type")=="ValidationError")

    section("C4. OVERSIZED TRANSCRIPT (>500KB)")
    big = "Test sentence for review. " * 21000  # ~546KB
    L(f"  Size: {len(big)} chars ({len(big)//1024}KB)")
    r = send({"transcript":big},15)
    ee = next((e for e in r.get("events",[]) if e.get("event")=="error"),None)
    chk("error returned", ee is not None)
    if ee: chk("mentions size","large" in ee.get("data",{}).get("error","").lower() or "500" in ee.get("data",{}).get("error",""))

    section("C5. BOUNDARY TRANSCRIPT (499,999 chars)")
    r = send({"transcript":"x"*499_999,"client_name":"boundary"},30)
    ev = r.get("events",[])
    val_err = any(e.get("event")=="error" and "large" in e.get("data",{}).get("error","").lower() for e in ev)
    chk("not rejected by size validation", not val_err)

    section("C6. WHITESPACE-ONLY TRANSCRIPT")
    r = send({"transcript":"   \n\t\n   "},15)
    ev = r.get("events",[])
    chk("handled gracefully", any(e.get("event") in ("error","complete","start") for e in ev))

    section("C7. EMPTY PAYLOAD {}")
    r = send({},15)
    ee = next((e for e in r.get("events",[]) if e.get("event")=="error"),None)
    chk("error returned", ee is not None)
    if ee: chk("no traceback","traceback" not in ee.get("data",{}))

    section("C8. UNICODE TRANSCRIPT")
    uni = "Architecture review. AWS Lambda — serverless. éàüñ 中文 Кириллица 🚀 emoji. " * 10
    r = send({"transcript":uni,"client_name":"unicode"},30)
    ev = r.get("events",[])
    chk("received events", len(ev)>0)
    chk("has start or error", any(e.get("event") in ("start","error") for e in ev))

    section("C9. HTML/XSS INJECTION")
    xss = '<script>alert("XSS")</script><img src=x onerror=alert(1)> We use AWS Lambda. "; DROP TABLE;--'
    r = send({"transcript":xss,"client_name":"<script>alert(1)</script>"},30)
    ev = r.get("events",[])
    chk("received events", len(ev)>0)
    chk("no script execution in response", "<script>" not in json.dumps([e.get("data") for e in ev]).lower())

    section("C10. VERY SHORT TRANSCRIPT (1 word)")
    r = send({"transcript":"Hello","client_name":"short"},30)
    chk("has terminal event", any(e.get("event") in ("complete","error") for e in r.get("events",[])))

    section("C11. NUMBERS-ONLY TRANSCRIPT")
    r = send({"transcript":"1234567890 "*100},30)
    chk("has terminal event", any(e.get("event") in ("complete","error") for e in r.get("events",[])))

    section("C12. EXTRA UNKNOWN FIELDS IN PAYLOAD")
    r = send({"transcript":"AWS Lambda serverless.","client_name":"extra","unknown_field":"ignored","nested":{"a":1}},30)
    chk("accepted (start or error)", any(e.get("event") in ("start","error") for e in r.get("events",[])))

    section("C13. SPECIAL CHARS IN CLIENT NAME")
    r = send({"transcript":"AWS Lambda.","client_name":'Test "Co" & <angle> \\slash/'},15)
    chk("accepted", any(e.get("event") in ("start","error") for e in r.get("events",[])))

    # ════════════════════════════════════════════════════════════
    # D. ACTION COMMANDS
    # ════════════════════════════════════════════════════════════
    section("D1. UNKNOWN ACTION")
    r = send({"action":"delete_everything"},15)
    ev = r.get("events",[])
    chk("handled (error or fallthrough)", len(ev)>0)

    section("D2. LIST SESSIONS SCHEMA CONSISTENCY")
    r = send({"action":"list_sessions"},15)
    se = next((e for e in r.get("events",[]) if e.get("event")=="sessions"),None)
    if se:
        d=se["data"]
        chk("has sessions list", isinstance(d.get("sessions"),list))
        chk("has count int", isinstance(d.get("count"),int))
        chk("has event field", se.get("event")=="sessions")
        chk("has timestamp", bool(se.get("timestamp")))

    section("D3. GET SESSION EMPTY ID")
    r = send({"action":"get_session","session_id":""},15)
    chk("error returned", any(e.get("event")=="error" for e in r.get("events",[])))

    # ════════════════════════════════════════════════════════════
    # E. ERROR SCHEMA CONSISTENCY
    # ════════════════════════════════════════════════════════════
    section("E. ERROR SCHEMA CONSISTENCY (3 different errors)")
    for label, payload in [("empty",{}),("null",{"transcript":None}),("oversize",{"transcript":"x"*600000})]:
        r = send(payload,15)
        ee = next((e for e in r.get("events",[]) if e.get("event")=="error"),None)
        if ee:
            d=ee["data"]
            chk(f"[{label}] has error", "error" in d)
            chk(f"[{label}] has error_type", "error_type" in d)
            chk(f"[{label}] has session_id", "session_id" in d)
            chk(f"[{label}] no traceback", "traceback" not in d)
            chk(f"[{label}] error is str", isinstance(d.get("error"),str))
        else:
            chk(f"[{label}] error event", False)

    # ════════════════════════════════════════════════════════════
    # F. RAPID SEQUENTIAL REQUESTS
    # ════════════════════════════════════════════════════════════
    section("F1. 5 RAPID LIST_SESSIONS REQUESTS")
    ok=0
    for i in range(5):
        r = send({"action":"list_sessions"},10)
        if any(e.get("event")=="sessions" for e in r.get("events",[])): ok+=1
    chk("all 5 succeeded", ok==5, f"{ok}/5")

    section("F2. MIXED RAPID ACTIONS")
    payloads = [
        {"action":"list_sessions"},
        {"transcript":None},
        {"action":"list_sessions"},
        {"action":"get_session","session_id":"fake"},
        {"action":"list_sessions"},
    ]
    for i,p in enumerate(payloads):
        r = send(p,15)
        chk(f"request {i+1} got response", len(r.get("events",[]))>0)

    # ════════════════════════════════════════════════════════════
    # G. S3 PERSISTENCE VERIFICATION
    # ════════════════════════════════════════════════════════════
    section("G. S3 PERSISTENCE VERIFY (list after full pipeline)")
    r = send({"action":"list_sessions"},15)
    se = next((e for e in r.get("events",[]) if e.get("event")=="sessions"),None)
    if se:
        ss = se["data"].get("sessions",[])
        chk("sessions persist after all tests", len(ss)>=1)
        # Check that the full pipeline session is there
        pipeline_sessions = [s for s in ss if "Full Pipeline" in (s.get("client_name") or "")]
        chk("full pipeline session in manifest", len(pipeline_sessions)>=1)
        if pipeline_sessions:
            ps = pipeline_sessions[0]
            chk("persisted: has score", ps.get("overall_score",0) > 0)
            chk("persisted: has workload_id", bool(ps.get("workload_id")))
            chk("persisted: status=completed", ps.get("status")=="completed")

    # ════════════════════════════════════════════════════════════
    # SUMMARY
    # ════════════════════════════════════════════════════════════
    L(f"\n{'='*90}")
    L(f"  FINAL SUMMARY")
    L(f"{'='*90}")
    L(f"  Total checks: {P+F}")
    L(f"  Passed:       {P}")
    L(f"  Failed:       {F}")
    if F==0:
        L(f"  >>> ALL CHECKS PASSED <<<")
    else:
        L(f"  >>> {F} CHECKS FAILED <<<")
    L(f"\n  Log saved: {os.path.abspath(LOG)}")

    # Save server log snapshot
    slog = f"test_everything_server_log.txt"
    try:
        if os.path.exists(SERVER_LOG_SRC):
            shutil.copy2(SERVER_LOG_SRC, slog)
            L(f"  Server log saved: {os.path.abspath(slog)}")
    except Exception as ex:
        L(f"  Server log copy failed: {ex}")

    _lf.close()
    sys.exit(0 if F==0 else 1)

if __name__=="__main__":
    main()
