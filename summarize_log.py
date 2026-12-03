"""Summarize logs/run.jsonl: one block per run, one line per model call / tool call."""
import json
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "logs/run.jsonl")
events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

runs, cur = [], None
for e in events:
    if e["event"] == "run_start" or cur is None:
        cur = {"thesis": e.get("thesis", "(run started before run_start logging)"), "events": []}
        runs.append(cur)
    if e["event"] != "run_start":
        cur["events"].append(e)

for i, run in enumerate(runs, 1):
    calls = [e for e in run["events"] if e["event"] == "model_call"]
    tools = [e for e in run["events"] if e["event"] == "tool_call"]
    print(f"\n=== RUN {i}: {run['thesis'][:70]}")
    n = 0
    for e in run["events"]:
        if e["event"] == "model_call":
            n += 1
            print(f"  call {n:2d}: {e['input_tokens']:6d} in / {e['output_tokens']:5d} out  ({e['stop_reason']})")
        else:
            inp = json.dumps(e["input"], ensure_ascii=False)
            print(f"     -> {e['tool']:12s} {inp[:80]}{'  ERROR' if e['error'] else ''}")
    tin = sum(c["input_tokens"] for c in calls)
    tout = sum(c["output_tokens"] for c in calls)
    print(f"  TOTAL: {len(calls)} model calls, {len(tools)} tool calls, {tin} in / {tout} out")