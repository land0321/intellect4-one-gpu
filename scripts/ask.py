import json, sys, time, urllib.request
def ask(messages, tools=None, max_tokens=600, temperature=0, effort=None, show=True):
    body = dict(model="x", messages=messages, max_tokens=max_tokens, temperature=temperature)
    if tools: body["tools"] = tools
    if effort: body["reasoning_effort"] = effort
    t = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8890/v1/chat/completions",
        json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800).read())
    m = r["choices"][0]["message"]; u = r["usage"]
    if show:
        print("--- %.1fs prompt %d cached %d out %d finish %s" % (time.time()-t, u["prompt_tokens"],
              u["prompt_tokens_details"]["cached_tokens"], u["completion_tokens"], r["choices"][0]["finish_reason"]))
        print("REASONING:", (m.get("reasoning_content") or "")[:700]); print("CONTENT:", m.get("content")); print("TOOLS:", m.get("tool_calls"))
    return r
if __name__ == "__main__":
    ask([{"role": "user", "content": sys.argv[1]}], effort=sys.argv[2] if len(sys.argv) > 2 else None)
