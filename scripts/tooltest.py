import sys, json; sys.path.insert(0, "scripts"); from ask import ask
tools = [{"type": "function", "function": {"name": "bash", "description": "Run a shell command and return its output",
          "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command"}}, "required": ["command"]}}},
         {"type": "function", "function": {"name": "read", "description": "Read a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}}}]
msgs = [{"role": "system", "content": "You are a coding agent. Use the tools to do what the user asks. Be brief."},
        {"role": "user", "content": "How many lines are in /etc/hostname? Use a tool to find out."}]
r = ask(msgs, tools, 500)
m = r["choices"][0]["message"]
msgs.append({"role": "assistant", "content": m.get("content"), "tool_calls": m.get("tool_calls")})
for c in m.get("tool_calls") or []:
    msgs.append({"role": "tool", "tool_call_id": c["id"], "content": "1 /etc/hostname"})
r = ask(msgs, tools, 500)
filler = "\n".join("def helper_%d(x):\n    return x * %d + %d  # note %d" % (i, i, i * 7, i) for i in range(2200))
long = [{"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Here is a file:\n" + filler + "\n\nWhat does helper_1234 return for x=2? Answer with the number only."}]
r = ask(long, None, 400)
r = ask(long + [{"role": "assistant", "content": r["choices"][0]["message"].get("content") or ""},
                {"role": "user", "content": "And helper_10 for x=1? Number only."}], None, 400)
