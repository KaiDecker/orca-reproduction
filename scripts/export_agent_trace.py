"""Create a local, redacted event trace from a specified Codex session file."""

import argparse
import hashlib
import json
import re
from pathlib import Path

SAFE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,79}\Z")
CALLS = {"function_call", "custom_tool_call"}
RETURNS = {"function_call_output", "custom_tool_call_output"}
ROOT = Path(__file__).resolve().parents[1]


def summarize(event, calls):
    payload = event.get("payload", {})
    kind = payload.get("type")
    if event["type"] == "response_item" and kind == "message":
        role = payload.get("role")
        if role in {"user", "assistant"}:
            return {"kind": "message", "role": role, "content_redacted": True}
    if event["type"] == "response_item" and kind in CALLS:
        name = payload.get("name", "")
        calls[payload.get("call_id")] = len(calls) + 1
        return {"kind": "tool_call", "tool": name if SAFE_NAME.fullmatch(name) else "redacted",
                "call": calls[payload.get("call_id")], "content_redacted": True}
    if event["type"] == "response_item" and kind in RETURNS:
        return {"kind": "tool_result", "call": calls.get(payload.get("call_id")),
                "content_redacted": True}
    if event["type"] == "event_msg" and kind in {"task_started", "task_complete", "turn_aborted"}:
        return {"kind": kind}
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_file", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/agent-trace.jsonl")
    args = parser.parse_args()
    data = args.session_file.read_bytes()
    lines = data.splitlines()
    calls = {}
    rows = []
    for number, line in enumerate(lines, start=1):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines) and not data.endswith(b"\n"):
                break
            raise
        record = summarize(event, calls)
        if record:
            rows.append({"event": len(rows) + 1, **record})
    provenance = {"kind": "trace_metadata", "source": "Codex local session",
                  "source_snapshot_sha256": hashlib.sha256(data).hexdigest(),
                  "events": len(rows), "mode": "redacted event sequence"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".temporary")
    temp.write_text("\n".join(json.dumps(row) for row in [provenance, *rows]) + "\n", encoding="utf-8")
    temp.replace(args.output)
    print(f"Exported {len(rows)} redacted events.")


if __name__ == "__main__":
    main()
