#!/usr/bin/env python3
"""Export a Claude Code session transcript (.jsonl) to a redacted Markdown file + redacted raw jsonl.
Secrets (GitHub / HF tokens) are replaced by <REDACTED>.
Usage: python scripts/export_chat.py <session.jsonl> <out_dir>
"""
import json, re, sys, os, datetime

SECRET = re.compile(r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,})")

def red(s):
    return SECRET.sub("<REDACTED>", s)

def main(src, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(src))[0]
    md, raw = [], []
    with open(src) as f:
        for line in f:
            line = red(line)
            raw.append(line)
            try:
                d = json.loads(line)
            except Exception:
                continue
            t = d.get("type")
            if t not in ("user", "assistant"):
                continue
            msg = d.get("message", {})
            content = msg.get("content")
            ts = d.get("timestamp", "")
            if isinstance(content, str):
                parts = [("text", content)]
            else:
                parts = []
                for c in content or []:
                    ct = c.get("type")
                    if ct == "text":
                        parts.append(("text", c.get("text", "")))
                    elif ct == "tool_use":
                        inp = c.get("input", {})
                        cmd = inp.get("command") or inp.get("file_path") or json.dumps(inp)[:2000]
                        parts.append(("tool", f"[{c.get('name')}] {inp.get('description','')}\n```\n{cmd}\n```"))
                    elif ct == "tool_result":
                        rc = c.get("content")
                        if isinstance(rc, list):
                            rc = "\n".join(x.get("text", "") for x in rc if isinstance(x, dict))
                        rc = str(rc or "")
                        if len(rc) > 3000:
                            rc = rc[:3000] + f"\n... [{len(rc)-3000} more chars]"
                        parts.append(("result", f"```\n{rc}\n```"))
            for kind, txt in parts:
                if not txt.strip():
                    continue
                if kind == "text" and t == "user" and txt.startswith("<system-reminder>") is False and "<task-notification>" not in txt:
                    md.append(f"\n## USER  ({ts})\n\n{txt}\n")
                elif kind == "text" and t == "assistant":
                    md.append(f"\n## ASSISTANT  ({ts})\n\n{txt}\n")
                elif kind == "tool":
                    md.append(f"\n**Tool call**: {txt}\n")
                elif kind == "result":
                    md.append(f"\n<details><summary>tool result</summary>\n\n{txt}\n\n</details>\n")
    hdr = (f"# Claude Code session transcript — CA-DIFF repository build\n\n"
           f"Session `{base}`, exported {datetime.date.today()}. Secrets redacted. "
           f"Tool results truncated to 3000 chars; the full redacted raw log is `{base}.redacted.jsonl` in this folder.\n")
    with open(os.path.join(out_dir, f"{base}.md"), "w") as f:
        f.write(hdr + "".join(md))
    with open(os.path.join(out_dir, f"{base}.redacted.jsonl"), "w") as f:
        f.writelines(raw)
    print("wrote", len(md), "blocks")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
