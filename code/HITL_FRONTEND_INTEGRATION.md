# HITL Frontend Integration — Complete Specification

**Date:** 2026-02-27
**Backend Status:** Deployed & tested on AgentCore
**Agent ARN:** `arn:aws:bedrock-agentcore:us-east-1:842387632939:runtime/WafrAgent-Dy2gxJCSy4`
**S3 Bucket:** `wafr-agent-production-artifacts-842387632939`

---

## Problem

The HITL review system is fully working on the backend but the frontend is not connected to it. Currently:

- `server/index.ts` has `MOCK_MODE = true` (line 17), so all `/api/wafr/review/*` endpoints return hardcoded mock data
- `Review.tsx` uses a `ReviewItem` interface that doesn't match the real backend schema
- The frontend reads assessment data from DynamoDB but never calls the AgentCore HITL actions
- The SSE `complete` event already sends `review_session` data with all items, but the frontend doesn't use it

---

## Architecture

```
Frontend (Review.tsx)
    ↓ HTTP
Express Server (server/index.ts)
    ↓ AgentCore Runtime API (SigV4)
AWS Bedrock AgentCore (WafrAgent-Dy2gxJCSy4)
    ↓
S3ReviewStorage (sessions/{id}/review_session.json)
```

All HITL actions go through the same AgentCore invoke interface. The Express server translates REST endpoints into AgentCore action payloads.

---

## Backend API — Complete Reference

All actions are sent as JSON payloads to the AgentCore invoke endpoint. Responses are SSE-streamed JSON events.

### 1. Get Review Items

**Request:**
```json
{
  "action": "get_review_items",
  "session_id": "agentcore-1772171242"
}
```

**Response event:** `review_items`
```json
{
  "event": "review_items",
  "data": {
    "session_id": "agentcore-1772171242",
    "review_session_id": "review-agentcore-1772171242",
    "pending_count": 22,
    "total_items": 22,
    "auto_approved_count": 0,
    "items": [
      {
        "review_id": "ced34609-6254-4cc6-8431-cee9e5c86360",
        "question_id": "sus_data",
        "pillar": "SUS",
        "criticality": "MEDIUM",
        "status": "PENDING",
        "reviewer_id": null,
        "reviewed_at": null,
        "decision": null,
        "modified_answer": null,
        "rejection_feedback": null,
        "revision_count": 0,
        "synthesized_answer": {
          "question_id": "sus_data",
          "pillar": "SUS",
          "question_text": "How do you take advantage of data management policies and patterns to support your sustainability goals?",
          "criticality": "MEDIUM",
          "synthesized_answer": "Based on the limited information in the transcript, your organization has implemented some data management practices...",
          "confidence": 0.35,
          "confidence_justification": "The confidence is low because the transcript provides very limited direct evidence...",
          "synthesis_method": "INFERENCE",
          "reasoning_chain": [
            "Step 1: Evidence from transcript insights shows...",
            "Step 2: Logical inference suggests...",
            "Step 3: Combining the evidence...",
            "Step 4: The final synthesized answer..."
          ],
          "assumptions": [
            "The organization doesn't currently have formal data management policies...",
            "The Microsoft AI document processing system is primarily used for operational efficiency..."
          ],
          "evidence_quotes": [
            {
              "text": "Yeah, we have achieved a few things internally, like we've used Microsoft AI to process documents...",
              "location": "Line 116",
              "relevance": "Shows use of AI for document processing which could reduce paper usage"
            },
            {
              "text": "No, we predominantly Microsoft with Azure, but all the Office 365 apps...",
              "location": "Line 157",
              "relevance": "Provides context about their cloud infrastructure"
            }
          ],
          "related_insights": [],
          "requires_attention": [
            "Verify if the organization has any explicit sustainability goals",
            "Confirm if they have any data lifecycle management policies"
          ]
        }
      }
    ],
    "summary": {
      "total": 22,
      "auto_approved": 0,
      "reviewed": 0,
      "pending_review": 22
    }
  },
  "timestamp": "2026-02-27T06:34:21.000Z"
}
```

### 2. Submit Review (single item)

**Request — APPROVE:**
```json
{
  "action": "submit_review",
  "session_id": "agentcore-1772171242",
  "review_id": "ced34609-6254-4cc6-8431-cee9e5c86360",
  "decision": "APPROVE",
  "reviewer_id": "frontend_user"
}
```

**Request — MODIFY:**
```json
{
  "action": "submit_review",
  "session_id": "agentcore-1772171242",
  "review_id": "ced34609-6254-4cc6-8431-cee9e5c86360",
  "decision": "MODIFY",
  "reviewer_id": "frontend_user",
  "modified_answer": "The corrected answer text goes here..."
}
```

**Request — REJECT:**
```json
{
  "action": "submit_review",
  "session_id": "agentcore-1772171242",
  "review_id": "ced34609-6254-4cc6-8431-cee9e5c86360",
  "decision": "REJECT",
  "reviewer_id": "frontend_user",
  "feedback": "This answer is inaccurate because..."
}
```

**Response event:** `review_updated`
```json
{
  "event": "review_updated",
  "data": {
    "session_id": "agentcore-1772171242",
    "review_id": "ced34609-6254-4cc6-8431-cee9e5c86360",
    "decision": "APPROVE",
    "new_status": "APPROVED",
    "question_id": "sus_data",
    "pillar": "SUS",
    "remaining_pending": 21,
    "item": { /* full updated item object */ }
  },
  "timestamp": "2026-02-27T06:34:44.000Z"
}
```

### 3. Batch Approve

**Request:**
```json
{
  "action": "batch_approve",
  "session_id": "agentcore-1772171242",
  "min_confidence": 0.0,
  "reviewer_id": "batch_approve"
}
```

`min_confidence` is optional (default 0.0 = approve all pending). Set to 0.5 to only approve items with confidence >= 0.5.

**Response event:** `batch_approve_result`
```json
{
  "event": "batch_approve_result",
  "data": {
    "session_id": "agentcore-1772171242",
    "approved_count": 21,
    "min_confidence": 0.0,
    "remaining_pending": 0,
    "total_approved": 21,
    "summary": {
      "total": 22,
      "auto_approved": 0,
      "reviewed": 22,
      "pending_review": 0
    }
  },
  "timestamp": "2026-02-27T06:35:15.000Z"
}
```

### 4. Finalize Review (re-run scoring with reviewed answers)

**Request:**
```json
{
  "action": "finalize_review",
  "session_id": "agentcore-1772171242",
  "generate_report": true,
  "environment": "PRODUCTION"
}
```

**Response:** Streams multiple `phase2_progress` events, then a `phase2_complete` event with updated scores and report.

```json
// Progress events
{"event": "phase2_progress", "data": {"step": "init", "message": "Loading pipeline state...", "progress_percentage": 0}}
{"event": "phase2_progress", "data": {"step": "review_loaded", "message": "Loaded 22 validated answers", "progress_percentage": 10}}
{"event": "phase2_progress", "data": {"step": "answers_merged", "message": "Merged 12 transcript + 22 reviewed answers", "progress_percentage": 20}}

// Final event
{
  "event": "phase2_complete",
  "data": {
    "session_id": "agentcore-1772171242",
    "scores": {
      "overall_score": 0.7,
      "grade": "C",
      "pillar_scores": { ... }
    },
    "workload_id": "...",
    "download_url": "..."
  }
}
```

### 5. Error Responses

All errors follow the same schema:
```json
{
  "event": "error",
  "data": {
    "error": "No review session found for agentcore-fake",
    "error_type": "NotFoundError",
    "session_id": "agentcore-fake"
  },
  "timestamp": "2026-02-27T06:34:00.000Z"
}
```

Error types: `NotFoundError`, `ValidationError`

---

## SSE Events During Pipeline (already sent)

During the initial assessment pipeline, two HITL-related events are emitted:

### `review_ready` event (emitted before `complete`)
```json
{
  "event": "review_ready",
  "data": {
    "review_session_id": "review-agentcore-1772171242",
    "pending_count": 22,
    "auto_approved_count": 0,
    "total_items": 22,
    "items": [
      {
        "review_id": "ced34609-...",
        "question_id": "sus_data",
        "pillar": "SUS",
        "criticality": "MEDIUM",
        "status": "PENDING",
        "confidence": 0.35,
        "question_text": "How do you take advantage of...",
        "synthesized_answer": "Based on the limited information..."
      }
    ]
  }
}
```

### `complete` event includes `review_session` field
```json
{
  "event": "complete",
  "data": {
    "session_id": "agentcore-1772171242",
    "overall_score": 0.7,
    "grade": "C",
    "review_session": {
      "session_id": "review-agentcore-1772171242",
      "status": "ACTIVE",
      "items": [ /* full review items array */ ],
      "summary": {
        "total": 22,
        "auto_approved": 0,
        "reviewed": 0,
        "pending_review": 22
      }
    }
  }
}
```

The frontend can use this `review_session` data directly from the `complete` event to populate the Review page without making a separate `get_review_items` call. Store it in DynamoDB alongside the assessment.

---

## Changes Required in `server/index.ts`

### Option A: Call AgentCore Runtime API directly

Replace each HITL endpoint to invoke AgentCore instead of returning mock data. The AgentCore Runtime API uses SigV4 signing with service `bedrock-agentcore`.

```typescript
import { BedrockAgentCoreRuntime } from '@aws-sdk/client-bedrock-agentcore-runtime';
// Or use direct HTTP with SigV4:

const AGENT_ARN = 'arn:aws:bedrock-agentcore:us-east-1:842387632939:runtime/WafrAgent-Dy2gxJCSy4';

async function invokeAgent(payload: any): Promise<any> {
  // Use the same pattern as the existing signRequest helper
  // Service: 'bedrock-agentcore'
  // Endpoint: AgentCore runtime invoke URL
  // Method: POST
  // Body: JSON.stringify(payload)

  const headers = await signRequest('POST', '/invoke', payload, 'us-east-1', 'bedrock-agentcore');
  const response = await fetch(`https://bedrock-agentcore-runtime.us-east-1.amazonaws.com/runtimes/${AGENT_ARN.split('/').pop()}/endpoints/DEFAULT/invoke`, {
    method: 'POST',
    headers: { ...headers, 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });

  // Parse SSE response - the response contains JSON events
  const text = await response.text();
  const events = parseSSEEvents(text);
  return events;
}

// Replace: GET /api/wafr/review/:id/items
app.get('/api/wafr/review/:id/items', async (req, res) => {
  try {
    const events = await invokeAgent({
      action: 'get_review_items',
      session_id: req.params.id
    });
    const reviewEvent = events.find((e: any) => e.event === 'review_items');
    if (reviewEvent) {
      res.json(reviewEvent.data);
    } else {
      const errorEvent = events.find((e: any) => e.event === 'error');
      res.status(404).json(errorEvent?.data || { error: 'Not found' });
    }
  } catch (error: any) {
    res.status(500).json({ error: error.message });
  }
});

// Replace: POST /api/wafr/review/:id/decision
app.post('/api/wafr/review/:id/decision', async (req, res) => {
  try {
    const events = await invokeAgent({
      action: 'submit_review',
      session_id: req.params.id,
      review_id: req.body.review_id,
      decision: req.body.decision.toUpperCase(),
      reviewer_id: req.body.reviewer_id || 'frontend_user',
      modified_answer: req.body.modified_answer || null,
      feedback: req.body.feedback || null
    });
    const updated = events.find((e: any) => e.event === 'review_updated');
    if (updated) {
      res.json(updated.data);
    } else {
      const errorEvent = events.find((e: any) => e.event === 'error');
      res.status(400).json(errorEvent?.data || { error: 'Failed' });
    }
  } catch (error: any) {
    res.status(500).json({ error: error.message });
  }
});

// Replace: POST /api/wafr/review/:id/batch-approve
app.post('/api/wafr/review/:id/batch-approve', async (req, res) => {
  try {
    const events = await invokeAgent({
      action: 'batch_approve',
      session_id: req.params.id,
      min_confidence: req.body.min_confidence || 0.0,
      reviewer_id: req.body.reviewer_id || 'batch_approve'
    });
    const result = events.find((e: any) => e.event === 'batch_approve_result');
    if (result) {
      res.json(result.data);
    } else {
      const errorEvent = events.find((e: any) => e.event === 'error');
      res.status(400).json(errorEvent?.data || { error: 'Failed' });
    }
  } catch (error: any) {
    res.status(500).json({ error: error.message });
  }
});

// Replace: POST /api/wafr/review/:id/finalize
app.post('/api/wafr/review/:id/finalize', async (req, res) => {
  try {
    const events = await invokeAgent({
      action: 'finalize_review',
      session_id: req.params.id,
      generate_report: req.body.generate_report ?? true,
      environment: req.body.environment || 'PRODUCTION'
    });
    const complete = events.find((e: any) => e.event === 'phase2_complete');
    if (complete) {
      res.json(complete.data);
    } else {
      const errorEvent = events.find((e: any) => e.event === 'error');
      res.status(400).json(errorEvent?.data || { error: 'Finalization failed' });
    }
  } catch (error: any) {
    res.status(500).json({ error: error.message });
  }
});

// Replace: GET /api/wafr/review/:id/summary
app.get('/api/wafr/review/:id/summary', async (req, res) => {
  try {
    const events = await invokeAgent({
      action: 'get_review_items',
      session_id: req.params.id
    });
    const reviewEvent = events.find((e: any) => e.event === 'review_items');
    if (reviewEvent) {
      res.json(reviewEvent.data.summary);
    } else {
      res.status(404).json({ error: 'Not found' });
    }
  } catch (error: any) {
    res.status(500).json({ error: error.message });
  }
});
```

### Option B: Use `review_session` from DynamoDB (simpler)

If the SSE handler already stores the `complete` event data in DynamoDB (which it does based on the screenshot), you can extract `review_session` from DynamoDB and avoid calling AgentCore for reads. Only call AgentCore for writes (submit_review, batch_approve, finalize).

---

## Changes Required in `Review.tsx`

### Updated TypeScript Interface

```typescript
interface EvidenceQuote {
  text: string;
  location: string;
  relevance: string;
}

interface SynthesizedAnswer {
  question_id: string;
  pillar: string;
  question_text: string;
  criticality: string;
  synthesized_answer: string;
  confidence: number;
  confidence_justification: string;
  synthesis_method: string;  // "INFERENCE" | "DIRECT_EVIDENCE" | "HYBRID"
  reasoning_chain: string[];
  assumptions: string[];
  evidence_quotes: EvidenceQuote[];
  requires_attention: string[];
}

interface ReviewItem {
  review_id: string;           // UUID — use this for submit_review
  question_id: string;         // WAFR question ID (e.g., "sus_data")
  pillar: string;              // "SUS", "OPS", "SEC", "REL", "PERF", "COST"
  criticality: string;         // "HIGH", "MEDIUM", "LOW"
  status: string;              // "PENDING", "APPROVED", "MODIFIED", "REJECTED"
  reviewer_id: string | null;
  reviewed_at: string | null;
  decision: string | null;     // "APPROVE", "MODIFY", "REJECT"
  modified_answer: string | null;
  rejection_feedback: string | null;
  revision_count: number;
  synthesized_answer: SynthesizedAnswer;
}
```

### Updated API Calls

```typescript
// Load review items
const loadReviewItems = async () => {
  try {
    const response = await api.get(`/api/wafr/review/${sessionId}/items`);
    // Backend returns items in response.data.items
    setItems(response.data.items || []);
    setSummary(response.data.summary || {});
  } catch (error) {
    console.error('Failed to load review items:', error);
  } finally {
    setLoading(false);
  }
};

// Submit individual decision
const handleDecision = async (reviewId: string, decision: 'APPROVE' | 'MODIFY' | 'REJECT') => {
  try {
    const payload: any = {
      review_id: reviewId,      // NOT item_id — use review_id from the item
      decision: decision,       // UPPERCASE: "APPROVE", "MODIFY", "REJECT"
      reviewer_id: 'frontend_user'
    };

    // If modifying, include the modified answer text
    if (decision === 'MODIFY' && modifiedAnswers[reviewId]) {
      payload.modified_answer = modifiedAnswers[reviewId];
    }

    // If rejecting, include feedback
    if (decision === 'REJECT' && comments[reviewId]) {
      payload.feedback = comments[reviewId];
    }

    const response = await api.post(`/api/wafr/review/${sessionId}/decision`, payload);

    // Update local state with the response
    setItems(items.map(item =>
      item.review_id === reviewId
        ? { ...item, status: response.data.new_status, decision: decision }
        : item
    ));

    setSnackbar({
      open: true,
      message: `Item ${decision.toLowerCase()}d — ${response.data.remaining_pending} remaining`,
      severity: 'success'
    });
  } catch (error) {
    console.error('Failed to submit decision:', error);
    setSnackbar({ open: true, message: 'Failed to submit decision', severity: 'error' });
  }
};

// Batch approve
const handleBatchApprove = async () => {
  try {
    const response = await api.post(`/api/wafr/review/${sessionId}/batch-approve`, {
      min_confidence: 0.0  // Approve all pending items
    });

    // Update all items to approved
    setItems(items.map(item =>
      item.status === 'PENDING'
        ? { ...item, status: 'APPROVED', decision: 'APPROVE' }
        : item
    ));

    setSnackbar({
      open: true,
      message: `${response.data.approved_count} items approved`,
      severity: 'success'
    });
  } catch (error) {
    console.error('Failed to batch approve:', error);
    setSnackbar({ open: true, message: 'Failed to batch approve', severity: 'error' });
  }
};

// Finalize review
const handleFinalize = async () => {
  try {
    setFinalizing(true);
    const response = await api.post(`/api/wafr/review/${sessionId}/finalize`, {
      generate_report: true,
      environment: 'PRODUCTION'
    });

    setSnackbar({
      open: true,
      message: `Review finalized! Score: ${response.data.scores?.overall_score} Grade: ${response.data.scores?.grade}`,
      severity: 'success'
    });

    setTimeout(() => navigate(`/reports/${sessionId}`), 2000);
  } catch (error) {
    console.error('Failed to finalize review:', error);
    setSnackbar({ open: true, message: 'Failed to finalize review', severity: 'error' });
  } finally {
    setFinalizing(false);
  }
};
```

### Key Display Fields Per Review Item

| Field Path | What to Display | Example |
|-----------|-----------------|---------|
| `synthesized_answer.question_text` | The WAFR question being answered | "How do you manage workload and operations events?" |
| `synthesized_answer.synthesized_answer` | The AI-generated answer (main content) | "Based on the limited evidence..." |
| `synthesized_answer.confidence` | Confidence score (0.0–1.0) | 0.35 — display as percentage: "35%" |
| `synthesized_answer.synthesis_method` | How the answer was generated | "INFERENCE", "DIRECT_EVIDENCE", "HYBRID" |
| `synthesized_answer.reasoning_chain` | Step-by-step reasoning (array of strings) | Show as expandable numbered list |
| `synthesized_answer.evidence_quotes` | Source quotes from transcript | Show quote text, location, and relevance |
| `synthesized_answer.assumptions` | Assumptions made | Show as bullet list |
| `synthesized_answer.requires_attention` | Items needing human verification | Show as warning bullets |
| `pillar` | WAFR pillar code | "SUS", "OPS", "SEC", "REL", "PERF", "COST" |
| `criticality` | Priority level | "HIGH", "MEDIUM", "LOW" |
| `status` | Current review status | "PENDING", "APPROVED", "MODIFIED", "REJECTED" |

### Pillar Code to Full Name Mapping

```typescript
const PILLAR_NAMES: Record<string, string> = {
  'OPS': 'Operational Excellence',
  'SEC': 'Security',
  'REL': 'Reliability',
  'PERF': 'Performance Efficiency',
  'COST': 'Cost Optimization',
  'SUS': 'Sustainability'
};
```

### Status Colors

```typescript
const STATUS_COLORS: Record<string, string> = {
  'PENDING': 'warning',
  'APPROVED': 'success',
  'MODIFIED': 'info',
  'REJECTED': 'error'
};
```

### Confidence Score Display

```typescript
const getConfidenceColor = (confidence: number) => {
  if (confidence >= 0.75) return 'success';  // Auto-approved threshold
  if (confidence >= 0.5) return 'warning';
  return 'error';  // Low confidence — needs review
};

// Show as: "Confidence: 35%" with color-coded chip
<Chip
  label={`${Math.round(item.synthesized_answer.confidence * 100)}%`}
  color={getConfidenceColor(item.synthesized_answer.confidence)}
  size="small"
/>
```

---

## Complete Data Flow

```
1. User submits transcript via frontend
    ↓
2. SSE stream delivers progress events
    ↓
3. Pipeline completes → "complete" event includes review_session
    ↓
4. Frontend stores assessment + review_session in DynamoDB
    ↓
5. User navigates to Review page
    ↓
6. Review page calls GET /api/wafr/review/{sessionId}/items
    ↓
7. Express server calls AgentCore: {"action":"get_review_items","session_id":"..."}
    ↓
8. AgentCore loads review session from S3 → returns items
    ↓
9. Frontend renders items with approve/modify/reject buttons
    ↓
10. User clicks Approve → POST /api/wafr/review/{sessionId}/decision
    ↓
11. Express server calls AgentCore: {"action":"submit_review","review_id":"...","decision":"APPROVE"}
    ↓
12. AgentCore updates item in S3 → returns updated item
    ↓
13. When all reviewed → user clicks "Finalize Review"
    ↓
14. Express server calls AgentCore: {"action":"finalize_review","session_id":"..."}
    ↓
15. AgentCore re-runs scoring with reviewed answers → returns updated scores/report
    ↓
16. Frontend navigates to Results page with updated scores
```

---

## Testing

After implementing, verify with these CLI commands:

```bash
# 1. Get review items for existing session
agentcore invoke '{"action": "get_review_items", "session_id": "agentcore-1772171242"}'
# Expected: 22 items, 0 pending (all were batch approved in testing)

# 2. Get review items for another session
agentcore invoke '{"action": "get_review_items", "session_id": "agentcore-1772168259"}'
# Expected: 4 items, 0 pending, 4 auto-approved

# 3. Run a new assessment, then test HITL on the new session
agentcore invoke '{"action": "get_review_items", "session_id": "<new-session-id>"}'
agentcore invoke '{"action": "submit_review", "session_id": "<new-session-id>", "review_id": "<from-get-response>", "decision": "APPROVE", "reviewer_id": "test"}'
agentcore invoke '{"action": "batch_approve", "session_id": "<new-session-id>", "min_confidence": 0.0}'
agentcore invoke '{"action": "finalize_review", "session_id": "<new-session-id>", "generate_report": true}'
```

---

## Important Notes

1. **review_id vs session_id**: `session_id` is the assessment session (e.g., `agentcore-1772171242`). `review_id` is the UUID of a specific review item within the session. Always send `session_id` in every request, and `review_id` only for `submit_review`.

2. **Status values are UPPERCASE**: The backend returns `"PENDING"`, `"APPROVED"`, `"MODIFIED"`, `"REJECTED"` — not lowercase.

3. **Decision values are UPPERCASE**: Send `"APPROVE"`, `"MODIFY"`, `"REJECT"` — not lowercase.

4. **Auto-approve threshold is 0.75**: Items with confidence >= 0.75 are auto-approved during the pipeline. Items below 0.75 are flagged as PENDING for human review.

5. **State persists across invocations**: Review sessions are stored in S3. You can call `get_review_items` days later and get the current state.

6. **Finalize is optional**: The initial assessment already runs scoring and generates a report. Finalize re-runs scoring with human-reviewed answers for improved accuracy. The user can skip it.

7. **MODIFY allows answer editing**: When a reviewer modifies an answer, the `modified_answer` field contains their edited text. This replaces the AI-generated answer in the final scoring.
