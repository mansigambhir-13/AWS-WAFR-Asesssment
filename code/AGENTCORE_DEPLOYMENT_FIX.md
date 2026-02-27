# AgentCore Deployment Fix — Complete Root Cause Analysis & Solutions

## Executive Summary

Analysis of the AgentCore deployment logs (`logs.md`) and local codebase reveals **2 confirmed errors** and **3 additional issues** that affect deployment reliability. The root cause is that the **deployed code on AgentCore is outdated** — the local codebase has already been fixed, but those fixes were never deployed.

---

## 🔴 Issue 1: `verified_lenses` Parameter Missing — CRITICAL

**Status:** ❌ REQUIRES RE-DEPLOYMENT

**Error (from logs, line 307-312):**
```
TypeError: WAToolAgent.populate_answers_from_analysis() got an unexpected keyword argument 'verified_lenses'
```

**Root Cause:**
The **deployed** `wa_tool_agent.py` on AgentCore is an older version that does NOT include the `verified_lenses` parameter in `populate_answers_from_analysis()`. Meanwhile, the **deployed** `orchestrator.py` passes `verified_lenses` via `**populate_kwargs` dict (line 310 in traceback uses old calling pattern), causing the `TypeError`.

**Impact:** WA Tool integration fails completely — no WAFR answers are populated into the workload, no milestone or report is generated. The entire Step 8 (WA Tool workload integration) is broken.

**Local Code (Already Correct):**
```python
# wafr/agents/wa_tool_agent.py — populate_answers_from_analysis signature
def populate_answers_from_analysis(
    self,
    workload_id: str,
    transcript_analysis: Dict,
    transcript: str,
    lens_alias: str = 'wellarchitected',
    mapping_agent=None,
    lens_context: Optional[Dict] = None,
    verified_lenses: Optional[List[str]] = None  # ← Present locally, MISSING in deployed code
) -> Dict[str, Any]:
```

```python
# wafr/agents/orchestrator.py — _populate_workload_answers (local, line 1192-1199)
# Uses explicit keyword arguments (clean pattern)
populate_result = self.wa_tool_agent.populate_answers_from_analysis(
    workload_id=workload_id,
    transcript_analysis=transcript_analysis,
    transcript=transcript,
    mapping_agent=self.mapping_agent,
    lens_context=self.lens_context,
    verified_lenses=verified_lenses,
)
```

**Deployed Code (Outdated — from traceback):**
```python
# Line 1185 in deployed /var/task/wafr/agents/orchestrator.py
# Uses **populate_kwargs dict (old pattern)
populate_result = self.wa_tool_agent.populate_answers_from_analysis(**populate_kwargs)
```

**Fix:** Re-deploy the latest local codebase to AgentCore.

---

## 🟡 Issue 2: `timeout_wrapper()` Parameter Mismatch — FIXED LOCALLY

**Status:** ✅ FIXED IN LOCAL CODE, needs re-deployment

**Error (from previous deployment logs):**
```
timeout_wrapper() got an unexpected keyword argument 'timeout'
```

**Root Cause:**
The deployed version of `timeout_wrapper()` in `utils.py` only accepted `timeout_seconds`. Multiple callers (confidence_agent, batch_optimizer, answer_synthesis_agent) pass `timeout=X` as the keyword argument.

**Local Fix Applied:**
```python
# wafr/agents/utils.py — line 386
def timeout_wrapper(func: Callable, timeout_seconds: float = None, timeout: float = None) -> Any:
    # Support both parameter names for backward compatibility
    effective_timeout = timeout or timeout_seconds
```

**Callers using `timeout=` (all need the fix deployed):**
- `wafr/agents/utils.py` line 482: `timeout_wrapper(lambda: processor(item), timeout=effective_timeout)`
- `wafr/agents/confidence_agent.py` lines 502, 698, 762
- `wafr/agents/batch_optimizer.py` line 268
- `wafr/agents/answer_synthesis_agent.py` line 953

**Fix:** Re-deploy to push the updated `utils.py`.

---

## 🟡 Issue 3: Hardcoded macOS Paths in `.bedrock_agentcore.yaml`

**Status:** ⚠️ POTENTIAL DEPLOYMENT ISSUE

**Problem:**
The `WafrAgent` configuration in `.bedrock_agentcore.yaml` contains hardcoded macOS paths:

```yaml
# Line 67-72
WafrAgent:
    entrypoint: /Users/parv/Desktop/wafr/agentcore_entrypoint.py  # ← macOS path!
    source_path: /Users/parv/Desktop/wafr                          # ← macOS path!
```

These paths are specific to the developer's machine and will not resolve on AgentCore's Linux runtime (`platform: linux/arm64`). The `wafr-orchestrator` agent (lines 3-62) correctly uses relative paths:

```yaml
wafr-orchestrator:
    entrypoint: agentcore_entrypoint.py  # ← relative, correct
    source_path: null                     # ← null, correct
```

**Fix:** Update the `WafrAgent` configuration to use relative paths:
```yaml
WafrAgent:
    entrypoint: agentcore_entrypoint.py
    source_path: null  # Or relative path
```

> **Note:** This may not be actively causing errors if AgentCore resolves paths differently during deployment (e.g., the source is uploaded to `/var/task/` regardless). But it's worth fixing for correctness and to avoid confusion.

---

## 🟢 Issue 4: `infrastructure_config.json` Not Found (Non-Critical)

**Status:** ℹ️ INFORMATIONAL — Working as intended (fallback to hardcoded bucket)

**Log Entry (line 276-277):**
```
wafr.utils.s3_storage - WARNING - infrastructure_config.json not found. Searched: ['/var/infrastructure_config.json', '/var/task/infrastructure_config.json']
wafr.utils.s3_storage - INFO - Using hardcoded production S3 bucket: wafr-agent-production-artifacts-842387632939
```

**Analysis:** The S3 storage utility (`wafr/utils/s3_storage.py`) looks for `infrastructure_config.json` but falls back to a hardcoded production bucket name. The fallback works correctly (report uploaded successfully at line 280), so this is not blocking.

**Optional Fix:** Include `infrastructure_config.json` in the deployment package, or set the `S3_BUCKET` environment variable in the AgentCore execution configuration. This would eliminate the warning log noise.

---

## 🟢 Issue 5: Download URL Not Generated

**Status:** ℹ️ MINOR — Caused by Issue 1

**Log Entry (line 335):**
```
[SSE] Download URL: NOT FOUND
```

**Analysis:** The download URL is generated after WA Tool report creation (in `_create_milestone_and_report`). Since Issue 1 causes `_populate_workload_answers` to fail before reaching the milestone/report generation step, no download URL is ever created.

**Fix:** This will resolve automatically once Issue 1 is fixed via re-deployment.

---

## Deployment Steps

### 1. Verify Local Code is Correct
```bash
# Run the check_deployment.py script to verify signatures
python check_deployment.py
```

Expected output:
- ✅ `verified_lenses` parameter present in `WAToolAgent.populate_answers_from_analysis`
- ✅ `_thread_local` attribute present in `ScoringAgent` and `PromptGeneratorAgent`
- ✅ `timeout_wrapper` accepts both `timeout` and `timeout_seconds`

### 2. (Optional) Fix `.bedrock_agentcore.yaml` Paths
```bash
# Update WafrAgent entrypoint and source_path to relative paths
# See Issue 3 above
```

### 3. Commit Changes
```bash
git add .
git commit -m "Fix deployment issues: timeout_wrapper compat + verified_lenses + yaml paths"
```

### 4. Re-deploy to AgentCore
```bash
# Deploy the latest code
bedrock-agentcore deploy

# Or use the specific agent name:
bedrock-agentcore deploy --agent-name WafrAgent
```

### 5. Verify Deployment
After deployment, check the logs for:
```
# Should NOT see:
❌ timeout_wrapper() got an unexpected keyword argument 'timeout'
❌ WAToolAgent.populate_answers_from_analysis() got an unexpected keyword argument 'verified_lenses'

# Should see:
✅ Workload created with X verified lenses: ['wellarchitected', ...]
✅ Using X verified lenses for population: ['wellarchitected', ...]
✅ Auto-filled X out of Y questions
✅ Download URL: <presigned S3 URL>
```

### 6. Test Invocation
Run a test assessment on AgentCore to verify end-to-end success, especially:
- All 8 pipeline steps complete without errors
- WA Tool workload is created and populated with answers
- Milestone and report are generated
- Download URL is included in the final SSE response

---

## Files Modified (Local — Need Deployment)

| File | Change | Status |
|------|--------|--------|
| `wafr/agents/utils.py` | `timeout_wrapper()` accepts both `timeout` and `timeout_seconds` | ✅ Fixed locally |
| `wafr/agents/wa_tool_agent.py` | `populate_answers_from_analysis()` has `verified_lenses` param | ✅ Already correct |
| `wafr/agents/orchestrator.py` | Passes `verified_lenses` with explicit kwargs | ✅ Already correct |
| `wafr/agents/scoring_agent.py` | Uses `_thread_local` for thread-safe parallel scoring | ✅ Already correct |
| `wafr/agents/prompt_generator_agent.py` | Uses `_thread_local` for thread-safe agent creation | ✅ Already correct |
| `.bedrock_agentcore.yaml` | Hardcoded macOS paths in `WafrAgent` config | ⚠️ Should fix |

---

## Summary

The **single action required** is to **re-deploy the local codebase to AgentCore**. All fixes have already been applied locally. The deployed code is simply outdated and needs to be updated to match the local version.
