#!/usr/bin/env python3
"""
Test deployed WAFR AgentCore with SSE streaming.

Uses direct HTTP API to invoke the deployed AgentCore runtime.
"""

import json
import requests
import urllib.parse
import boto3
from datetime import datetime

# AgentCore Configuration
RUNTIME_ARN = "arn:aws:bedrock-agentcore:us-east-1:842387632939:runtime/WafrAgent-Dy2gxJCSy4"
REGION = "us-east-1"
AWS_PROFILE = "cloud202"

# URL encode the ARN for the endpoint
ENCODED_ARN = urllib.parse.quote(RUNTIME_ARN, safe='')
BASE_URL = f"https://bedrock-agentcore.{REGION}.amazonaws.com/runtimes/{ENCODED_ARN}/invocations"

# Read transcript from file
with open("transcript.txt", "r") as f:
    transcript_content = f.read()

# Test payload - FULL PIPELINE
TEST_PAYLOAD = {
    "transcript": transcript_content,
    "client_name": "Vonhaus/Domi Brands",
    "environment": "PRODUCTION",
    "generate_report": True,
    "fast_mode": False,
}


def get_aws_sigv4_headers(url: str, payload: dict, region: str, profile: str):
    """Generate AWS SigV4 signed headers for the request."""
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest
    
    # Create boto3 session
    session = boto3.Session(profile_name=profile, region_name=region)
    credentials = session.get_credentials()
    
    # Create request
    request = AWSRequest(
        method='POST',
        url=url,
        data=json.dumps(payload),
        headers={
            'Content-Type': 'application/json',
        }
    )
    
    # Sign request
    SigV4Auth(credentials, 'bedrock-agentcore', region).add_auth(request)
    
    return dict(request.headers)


def test_deployed_wafr():
    """Test deployed WAFR AgentCore with SSE streaming."""
    print("=" * 80)
    print("DEPLOYED WAFR AGENTCORE TEST")
    print("=" * 80)
    print(f"Runtime ARN: {RUNTIME_ARN}")
    print(f"Region: {REGION}")
    print(f"Profile: {AWS_PROFILE}")
    print(f"Endpoint: {BASE_URL}")
    print("=" * 80)
    print("")
    
    try:
        # Get signed headers
        print("🔐 Signing request with AWS SigV4...")
        headers = get_aws_sigv4_headers(BASE_URL, TEST_PAYLOAD, REGION, AWS_PROFILE)
        
        print("📡 Invoking deployed agent with streaming...")
        print("=" * 80)
        print("")
        
        # Make streaming request
        response = requests.post(
            BASE_URL,
            json=TEST_PAYLOAD,
            headers=headers,
            stream=True,
            timeout=900,  # 15 minute timeout
        )
        
        response.raise_for_status()
        
        print("✅ Connected! Streaming SSE events...\n")
        
        # Stream SSE events
        event_count = 0
        for line in response.iter_lines():
            if line:
                line = line.decode('utf-8')
                
                if line.startswith('data: '):
                    try:
                        event = json.loads(line[6:])
                        event_count += 1
                        
                        # Pretty print each event
                        print("=" * 80)
                        print(json.dumps(event, indent=2))
                        print("=" * 80)
                        print("")
                        
                        # Check for completion
                        event_type = event.get('event', '')
                        if event_type in ['complete', 'error']:
                            break
                            
                    except json.JSONDecodeError:
                        print(line)
        
        print("\n" + "=" * 80)
        print(f"✅ Test Complete! Received {event_count} events")
        print("=" * 80)
    
    except requests.exceptions.HTTPError as e:
        print(f"\n❌ HTTP Error: {e.response.status_code}")
        print(f"Response: {e.response.text}")
        
        print("\n💡 Troubleshooting:")
        print("1. Check AWS credentials: aws sts get-caller-identity --profile cloud202")
        print("2. Verify agent is deployed: agentcore status")
        print("3. Check IAM permissions for bedrock-agentcore:InvokeAgent")
        print("4. Verify runtime ARN is correct")
    
    except requests.exceptions.ConnectionError:
        print("\n❌ Connection Error: Cannot connect to AgentCore Runtime")
        print("Check your internet connection and AWS region")
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_deployed_wafr()
