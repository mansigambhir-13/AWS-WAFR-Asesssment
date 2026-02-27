#!/usr/bin/env python3
"""
Test script for WAFR AgentCore local SSE streaming.

Tests the local dev server and displays SSE events in real-time.
"""

import json
import sys
import time
from datetime import datetime, UTC

import requests

# Local dev server URL
LOCAL_URL = "http://localhost:8080/invocations"

# Load transcript from file
def load_transcript(file_path: str) -> str:
    """Load transcript from a text file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        print(f"❌ Error: Transcript file not found at {file_path}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error reading transcript file: {e}")
        sys.exit(1)

# Path to transcript file
TRANSCRIPT_FILE = "transcript.txt"

# Test payload - FULL PIPELINE
TEST_PAYLOAD = {
    "transcript": load_transcript(TRANSCRIPT_FILE),
    "client_name": "Vonhaus Cloud202",
    "environment": "PRODUCTION",
    "generate_report": True,   # Enable AWS WA Tool integration
    "fast_mode": False,  # Run all steps including lens detection and HRI validation
}


def print_event(event_type: str, data: dict, timestamp: str):
    """Pretty print SSE event."""
    print(f"\n{'='*80}")
    print(f"🔔 EVENT: {event_type}")
    print(f"⏰ TIME: {timestamp}")
    print(f"{'='*80}")
    
    if event_type == "progress":
        step = data.get("step", "unknown")
        message = data.get("message", "")
        metadata = data.get("metadata", {})
        progress = metadata.get("progress_percentage", 0)
        
        # Progress bar
        bar_length = 40
        filled = int(bar_length * progress / 100)
        bar = "█" * filled + "░" * (bar_length - filled)
        
        print(f"📍 STEP: {step}")
        print(f"💬 MESSAGE: {message}")
        print(f"📊 PROGRESS: [{bar}] {progress}%")
        
        if metadata:
            print(f"📋 METADATA: {json.dumps(metadata, indent=2)}")
    
    elif event_type == "start":
        print(f"🚀 STARTING WAFR ASSESSMENT")
        print(f"   Session: {data.get('session_id')}")
        print(f"   Client: {data.get('client_name')}")
        print(f"   Environment: {data.get('environment')}")
        print(f"   Fast Mode: {data.get('fast_mode')}")
    
    elif event_type == "complete":
        status = data.get('status')
        status_icon = "✅" if status == "completed" else "⚠️" if status == "error" else "ℹ️"
        print(f"{status_icon} ASSESSMENT COMPLETE")
        print(f"   Status: {status}")
        print(f"   Session: {data.get('session_id')}")
        
        # Show error if present
        if "error" in data or status == "error":
            print(f"\n❌ ERROR DETAILS:")
            print(f"   {data.get('error', 'No error message provided')}")
        
        summary = data.get("summary", {})
        if summary:
            print(f"\n📊 SUMMARY:")
            for key, value in summary.items():
                print(f"   {key}: {value}")
        
        processing_time = data.get("processing_time", {})
        if processing_time:
            print(f"\n⏱️  PROCESSING TIME:")
            for key, value in processing_time.items():
                print(f"   {key}: {value}s")
        
        workload_id = data.get("workload_id")
        if workload_id:
            print(f"\n🔗 AWS WORKLOAD: {workload_id}")
            console_url = data.get("console_url")
            if console_url:
                print(f"   Console: {console_url}")
    
    elif event_type == "error":
        print(f"❌ ERROR")
        print(f"   Type: {data.get('error_type', 'Unknown')}")
        print(f"   Message: {data.get('error', 'No error message')}")
        
        if "traceback" in data:
            print(f"\n📜 TRACEBACK:")
            print(data["traceback"])
    
    elif event_type == "results":
        print(f"📦 FINAL RESULTS")
        print(json.dumps(data, indent=2, default=str))
    
    else:
        print(f"📄 DATA: {json.dumps(data, indent=2, default=str)}")


def test_sse_streaming():
    """Test SSE streaming from local dev server."""
    print("="*80)
    print("🧪 WAFR AgentCore Local SSE Test")
    print("="*80)
    print(f"\n📡 Connecting to: {LOCAL_URL}")
    print(f"📝 Payload: {json.dumps(TEST_PAYLOAD, indent=2)}\n")
    
    try:
        # Make streaming request
        response = requests.post(
            LOCAL_URL,
            json=TEST_PAYLOAD,
            stream=True,
            timeout=300,  # 5 minute timeout
        )
        
        if response.status_code != 200:
            print(f"❌ Error: HTTP {response.status_code}")
            print(response.text)
            return
        
        print("✅ Connected! Streaming events...\n")
        
        # Process SSE stream
        event_count = 0
        start_time = time.time()
        
        for line in response.iter_lines():
            if not line:
                continue
            
            line = line.decode('utf-8')
            
            # Skip SSE comments
            if line.startswith(':'):
                continue
            
            # Parse SSE event
            if line.startswith('data: '):
                data_str = line[6:]  # Remove 'data: ' prefix
                
                try:
                    event_data = json.loads(data_str)
                    event_type = event_data.get("event", "unknown")
                    data = event_data.get("data", {})
                    timestamp = event_data.get("timestamp", datetime.now(UTC).isoformat())
                    
                    event_count += 1
                    print_event(event_type, data, timestamp)
                    
                    # Exit on completion or error
                    if event_type in ["complete", "error"]:
                        break
                
                except json.JSONDecodeError as e:
                    print(f"⚠️  Failed to parse JSON: {e}")
                    print(f"   Raw data: {data_str}")
        
        elapsed = time.time() - start_time
        
        print("\n" + "="*80)
        print(f"✅ Test Complete!")
        print(f"   Events received: {event_count}")
        print(f"   Total time: {elapsed:.2f}s")
        print("="*80)
    
    except requests.exceptions.ConnectionError:
        print(f"❌ Connection Error: Could not connect to {LOCAL_URL}")
        print("   Make sure the dev server is running:")
        print("   agentcore dev")
    
    except requests.exceptions.Timeout:
        print(f"❌ Timeout: Request took longer than 5 minutes")
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_sse_streaming()
