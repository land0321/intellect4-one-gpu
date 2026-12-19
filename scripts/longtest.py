import sys, json; sys.path.insert(0, "scripts"); from ask import ask
n = int(sys.argv[1]) if len(sys.argv) > 1 else 2200
filler = "\n".join("def helper_%d(x):\n    return x * %d + %d  # note %d" % (i, i, i * 7, i) for i in range(n))
msgs = [{"role": "system", "content": "You are a coding agent. Answer with the number only."},
        {"role": "user", "content": "Here is a file (variant %s):\n" % (sys.argv[2] if len(sys.argv) > 2 else "a") + filler + "\n\nWhat does helper_1234 return for x=2?"}]
for q in (None, "And helper_10 for x=1?", "And helper_2000 for x=3?"):
    if q: msgs.append({"role": "user", "content": q})
    r = ask(msgs, None, 1500, show=False)
    m = r["choices"][0]["message"]; print("answer:", m.get("content"), "| finish", r["choices"][0]["finish_reason"])
    msgs.append({"role": "assistant", "content": m.get("content") or ""})
