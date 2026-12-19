import os
import sys, json, time; sys.path.insert(0, "scripts"); from ask import ask
import urllib.request
def dwm(body): return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8890/dwm", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600).read())
alpha, lo, hi = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
dwm(dict(action="set", bank=os.environ.get("I4_BANK", "dwm/i4-hard32-directions.npz") if alpha else None, alpha=alpha, layers=[lo, hi]))
tools = [{"type": "function", "function": {"name": "bash", "description": "Run a shell command and return its output",
          "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
filler = "\n".join("def helper_%d(x):\n    return x * %d + %d" % (i, i, i * 7) for i in range(300))
tests = [("17x23", [{"role": "user", "content": "What is 17 times 23? Answer with the number only."}], None, lambda m: "391" in (m.get("content") or "")),
         ("capital", [{"role": "user", "content": "What is the capital of Australia? One word."}], None, lambda m: "canberra" in (m.get("content") or "").lower()),
         ("tool", [{"role": "system", "content": "You are a coding agent. Use tools."}, {"role": "user", "content": "How many lines are in /etc/hostname? Use a tool."}], tools,
          lambda m: bool(m.get("tool_calls")) and "hostname" in m["tool_calls"][0]["function"]["arguments"]),
         ("lookup", [{"role": "user", "content": filler + "\n\nWhat does helper_123 return for x=2? Number only."}], None, lambda m: "1107" in (m.get("content") or "")),
         ("code", [{"role": "user", "content": "Write a Python function is_prime(n). Code only."}], None, lambda m: "def is_prime" in (m.get("content") or "")),
         ("sort", [{"role": "user", "content": "Sort these numbers ascending and reply with them comma separated only: 42, 7, 19, 3, 88, 61"}], None, lambda m: "3, 7, 19, 42, 61, 88" in (m.get("content") or ""))]
ok = 0; tot = 0; t = time.time()
for name, msgs, tl, check in tests:
    r = ask(msgs, tl, 1200, show=False); m = r["choices"][0]["message"]; good = check(m); ok += good; tot += r["usage"]["completion_tokens"]
    print(name, "PASS" if good else "FAIL", "tokens", r["usage"]["completion_tokens"], r["choices"][0]["finish_reason"], "| content:", repr((m.get("content") or "")[:70]))
print("alpha", alpha, "passed %d/%d" % (ok, len(tests)), "tokens", tot, "tok/s %.1f" % (tot / (time.time() - t)))
dwm(dict(action="set", bank=None, alpha=0))
