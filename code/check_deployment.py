#!/usr/bin/env python3
"""
Quick check to verify the deployed code has the correct signatures.
"""

import inspect

# Check wa_tool_agent
from wafr.agents.wa_tool_agent import WAToolAgent

sig = inspect.signature(WAToolAgent.populate_answers_from_analysis)
params = list(sig.parameters.keys())

print("=" * 80)
print("DEPLOYMENT VERIFICATION")
print("=" * 80)

print("\n1. WAToolAgent.populate_answers_from_analysis parameters:")
for param in params:
    print(f"   - {param}")

if 'verified_lenses' in params:
    print("   ✓ PASS: 'verified_lenses' parameter exists")
else:
    print("   ✗ FAIL: 'verified_lenses' parameter MISSING")

# Check orchestrator
from wafr.agents.orchestrator import WafrOrchestrator

sig2 = inspect.signature(WafrOrchestrator._populate_workload_answers)
params2 = list(sig2.parameters.keys())

print("\n2. WafrOrchestrator._populate_workload_answers parameters:")
for param in params2:
    print(f"   - {param}")

if 'verified_lenses' in params2:
    print("   ✓ PASS: 'verified_lenses' parameter exists")
else:
    print("   ✗ FAIL: 'verified_lenses' parameter MISSING")

# Check scoring agent
from wafr.agents.scoring_agent import ScoringAgent

print("\n3. ScoringAgent thread-local check:")
agent = ScoringAgent()
if hasattr(agent, '_thread_local'):
    print("   ✓ PASS: ScoringAgent has '_thread_local' attribute")
else:
    print("   ✗ FAIL: ScoringAgent missing '_thread_local' attribute")

# Check prompt generator
from wafr.agents.prompt_generator_agent import PromptGeneratorAgent

print("\n4. PromptGeneratorAgent thread-local check:")
pg_agent = PromptGeneratorAgent()
if hasattr(pg_agent, '_thread_local'):
    print("   ✓ PASS: PromptGeneratorAgent has '_thread_local' attribute")
else:
    print("   ✗ FAIL: PromptGeneratorAgent missing '_thread_local' attribute")

print("\n" + "=" * 80)
print("If all checks pass, the code is correctly deployed.")
print("If any fail, there's a deployment sync issue.")
print("=" * 80)
