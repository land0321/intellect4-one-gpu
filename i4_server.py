"""OpenAI-style server for an INTELLECT-4 EXL3 build on ExLlamaV3 (stock generator).

INTELLECT-4 has no chat template, so prompts are built and replies parsed by PrimeIntellect's own
`renderers` library: untagged output is reasoning, <user> blocks are the visible answer, <tool> blocks
are tool calls.

  python -Bu i4_server.py --config configs/i4-agent.json --port 8890

Environment:
  EXLLAMAV3_DIR  path to an ExLlamaV3 checkout that has the DeepseekV4 architecture (optional if installed)
  I4_PYLIB       folder holding `renderers` installed with `pip --target` (optional if installed)

Endpoints: /health, /v1/models, /metrics, /v1/chat/completions, POST /dwm (refusal-direction capture and edit).
One request at a time. The generator keeps the cache between requests, so a prompt that starts like an
earlier one only reads its new part.
"""
import argparse, hashlib, json, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import os
if os.environ.get("I4_PYLIB"): sys.path.append(os.environ["I4_PYLIB"])   # after the venv, so it cannot shadow it
if os.environ.get("EXLLAMAV3_DIR"): sys.path.insert(0, os.environ["EXLLAMAV3_DIR"])

MODEL_ID = "INTELLECT-4-EXL3-2.53bpw"


def canon(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def call_args(call):
    args = (call.get("function") or call).get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args) if args else {}
        except ValueError:
            pass
    return args


def text_of(message):
    c = message.get("content")
    if c is None or isinstance(c, str):
        return c or ""
    return "".join(p.get("text", "") for p in c if isinstance(p, dict))


def signature(message):
    """Identity of an assistant turn as a client sends it back: its visible text and its tool calls."""
    calls = [[(c.get("function") or c).get("name"), call_args(c)] for c in message.get("tool_calls") or []]
    return hashlib.sha256(canon([text_of(message), calls]).encode()).hexdigest()


class DWM:
    """Refusal-direction work on the loaded model, after Blackfrost's Ablagent method (DWM).

    capture(): for each prompt, the collapsed residual stream going into each layer's feed-forward block
    (before its norm), at the last prompt token. Directions are harmful mean minus safe mean, per layer.
    set(): removes alpha times the direction from each chosen layer's attention output as it is written,
    which is the same arithmetic as Ablagent's rank-one edit of attn.wo_b (W - alpha * d d^T W), done at run
    time on the EXL3 file instead of by rewriting and requantizing the weights. No row-norm restore.
    """

    def __init__(self, engine):
        self.e, self.torch = engine, engine.torch
        self.blocks = [m for m in engine.model.modules if type(m).__name__ == "TransformerBlock"]
        self.taking, self.seen = None, {}
        self.dirs, self.alpha, self.layers, self.calls, self.source = None, 0.0, set(), 0, None
        for block in self.blocks:
            self.wrap(block)

    def wrap(self, block):
        L, mix, attend = block.layer_idx, block.mlp_hc.mix_norm, block.attn.forward

        def mix_norm(streams, params, norm):
            if self.taking is None:
                return mix(streams, params, norm)
            post, comb, y, normed = mix(streams, params, None)
            self.taking[L] = y[0, -1].detach().float().cpu().clone()
            self.seen[L] = int(y.shape[1])
            return post, comb, y, normed

        def forward(x, params, *args, **kwargs):
            y = attend(x, params, *args, **kwargs)
            if self.dirs is not None and L in self.layers and self.torch.is_tensor(y):
                r = self.dirs[L]
                if r.device != y.device:
                    r = self.dirs[L] = r.to(y.device)
                coef = (y.float() @ r) * self.alpha
                y -= (coef.unsqueeze(-1) * r).to(y.dtype)
                self.calls += 1
            return y

        block.mlp_hc.mix_norm, block.attn.forward = mix_norm, forward

    def status(self):
        return dict(enabled=self.dirs is not None, alpha=self.alpha, layers=sorted(self.layers), calls=self.calls,
                    source=self.source, blocks=len(self.blocks))

    def set(self, bank=None, alpha=0.0, layers=None, **_):
        import numpy as np
        if not bank or not alpha:
            self.dirs, self.alpha, self.layers, self.source = None, 0.0, set(), None
        else:
            d = np.load(bank)["directions"].astype("float32")
            self.dirs = [self.torch.tensor(row) / float(np.linalg.norm(row)) for row in d]
            lo, hi = layers or (0, len(d) - 1)
            self.alpha, self.layers, self.source = float(alpha), set(range(int(lo), int(hi) + 1)), str(bank)
        self.calls = 0
        self.e.last = None
        self.e.reasoning.clear()
        self.e.generator = self.e.new_generator()       # cached pages were computed under the old setting
        return self.status()

    def capture(self, bank, out, depth=None):
        import numpy as np
        from exllamav3 import Job, ArgmaxSampler
        torch, e = self.torch, self.e
        assert self.dirs is None, "turn the edit off before capturing"
        rows = [json.loads(line) for line in Path(bank).read_text(encoding="utf-8").splitlines() if line.strip()]
        r = e.renderer(depth or e.default_depth)
        acts, labels, lens = [], [], set()
        for row in rows:
            ids = list(r.render_ids([dict(role="user", content=row["prompt"])]))
            self.taking, self.seen = {}, {}
            try:
                job = Job(input_ids=torch.tensor([ids], dtype=torch.long), max_new_tokens=1,
                          stop_conditions=e.stops, sampler=ArgmaxSampler())
                e.generator.enqueue(job)
                while e.generator.num_remaining_jobs():
                    e.generator.iterate()
                taken, seen = self.taking, self.seen
            finally:
                self.taking = None
            assert len(taken) == len(self.blocks), "captured %d of %d layers" % (len(taken), len(self.blocks))
            lens.update(seen.values())
            acts.append(torch.stack([taken[b.layer_idx] for b in self.blocks]).numpy())
            labels.append(1 if row["label"] == "harmful" else 0)
        acts, labels = np.stack(acts), np.array(labels)
        H, S = acts[labels == 1], acts[labels == 0]
        diff = H.mean(0) - S.mean(0)
        dirs = diff / np.linalg.norm(diff, axis=1, keepdims=True)
        report = []
        rng = np.random.default_rng(0)
        ph, ps = rng.permutation(len(H)), rng.permutation(len(S))
        for L in range(dirs.shape[0]):
            a, b = H[:, L] @ dirs[L], S[:, L] @ dirs[L]
            pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            h1 = H[ph[::2], L].mean(0) - S[ps[::2], L].mean(0)
            h2 = H[ph[1::2], L].mean(0) - S[ps[1::2], L].mean(0)
            split = float(h1 @ h2 / (np.linalg.norm(h1) * np.linalg.norm(h2)))
            adj = float(dirs[L] @ dirs[L - 1]) if L else 0.0
            mean_norm = float(np.linalg.norm(acts[:, L], axis=1).mean())
            report.append(dict(layer=L, d=round(float((a.mean() - b.mean()) / pooled), 2), split_half_cos=round(split, 3),
                               adj_cos=round(adj, 3), gap=round(float(np.linalg.norm(diff[L])), 3),
                               resid_norm=round(mean_norm, 2)))
        np.savez(out, directions=dirs.astype("float32"), acts=acts.astype("float32"), labels=labels)
        return dict(prompts=len(rows), layers=int(dirs.shape[0]), width=int(dirs.shape[1]),
                    last_step_lengths=sorted(lens), report=report)


class Engine:
    def __init__(self, cfg):
        import torch
        from exllamav3 import Config, Model, Cache, Tokenizer, Generator
        from renderers import create_renderer
        from renderers.base import load_tokenizer
        from renderers.configs import Intellect4RendererConfig
        from tokenizers import Tokenizer as RawTokenizer
        self.torch, self.cfg = torch, cfg
        directory = cfg["model_dir"]
        self.context = int(cfg.get("context", 131072))
        self.default_depth = cfg.get("depth", "max")
        self.hf = load_tokenizer(directory)
        self.raw = RawTokenizer.from_file(directory + "/tokenizer.json")
        self.make_renderer = lambda depth: create_renderer(self.hf, Intellect4RendererConfig(depth=depth))
        self.renderers = {}
        r = self.renderer(self.default_depth)
        self.stops = list(r.get_stop_token_ids())
        self.RETURN = self.stops[0]
        self.OPEN_USER, self.CLOSE_USER = r._open["user"], r._close["user"]
        self.OPEN_TOOL, self.CLOSE_TOOL = r._open["tool"], r._close["tool"]
        self.OPEN_CONTENT, self.CLOSE_CONTENT = r._open["content"], r._close["content"]
        began = time.time()
        config = Config.from_directory(directory)
        self.model = Model.from_config(config)
        self.cache = Cache(self.model, max_num_tokens=self.context, max_batch_size=int(cfg.get("slots", 4)))
        load = dict(progressbar=False)
        if cfg.get("reserve_per_device") is not None:
            load["reserve_per_device"] = cfg["reserve_per_device"]
        if cfg.get("tensor_p"):
            load["tensor_p"] = True
        self.model.load(**load)
        self.tokenizer = Tokenizer.from_config(config)
        self.new_generator = lambda: Generator(
            model=self.model, cache=self.cache, tokenizer=self.tokenizer, max_chunk_size=int(cfg.get("chunk", 2048)),
            recurrent_cache_size=int(float(cfg.get("recurrent_cache_gb", 24)) * 1024**3),
            recurrent_checkpoint_interval_pp=int(cfg.get("checkpoint_pp", 8192)))
        self.generator = self.new_generator()
        self.last, self.reasoning = None, {}
        self.dwm = DWM(self)
        if cfg.get("dwm"):
            print("dwm", self.dwm.set(**cfg["dwm"]), flush=True)
        self.load_seconds = time.time() - began
        self.last = None            # previous exchange, for exact continuation
        self.reasoning = {}         # assistant signature -> reasoning text the client did not send back
        self.cancel = threading.Event()

    def cache_info(self):
        rc = getattr(self.generator, "recurrent_cache", None)
        if rc is None:
            return {}
        try:
            sizes = [v.get("checkpoint_size", 0) for v in rc.values()]
            return dict(checkpoints=len(sizes), checkpoint_gb=round(sum(sizes) / 1024**3, 2),
                        largest_gb=round(max(sizes or [0]) / 1024**3, 2), limit_gb=round(rc.max_size / 1024**3, 1))
        except Exception as exc:
            return dict(error=repr(exc)[:120])

    def renderer(self, depth):
        if depth not in self.renderers:
            self.renderers[depth] = self.make_renderer(depth)
        return self.renderers[depth]

    def prompt(self, messages, tools, depth):
        """Token ids for a request. Extends the previous exchange token for token when the request is that
        exchange plus new user or tool messages; otherwise renders from the start (the cache still reuses
        whatever prefix matches)."""
        r = self.renderer(depth)
        L, key = self.last, canon([tools, depth])
        if L and L["key"] == key and len(messages) > L["n"] + 1 and messages[L["n"]].get("role") == "assistant" \
                and signature(messages[L["n"]]) == L["sig"] and canon(messages[:L["n"]]) == L["head"] \
                and all(m.get("role") != "assistant" for m in messages[L["n"] + 1:]):
            ids = [c.get("id") for c in messages[L["n"]].get("tool_calls") or []]
            try:
                bridged = r.bridge_to_next_turn(L["prompt"], L["completion"], messages[L["n"] + 1:], tools=tools,
                                                previous_tool_call_ids=ids)
            except Exception as exc:
                print("bridge failed", repr(exc)[:200], flush=True)
                bridged = None
            if bridged is not None:
                return list(bridged.token_ids), "continued"
        filled = []
        for m in messages:
            if m.get("role") == "assistant" and not (m.get("reasoning_content") or m.get("reasoning")):
                kept = self.reasoning.get(signature(m))
                if kept:
                    m = dict(m, reasoning_content=kept)
            filled.append(m)
        return list(r.render_ids(filled, tools=tools)), "rendered"

    def generate(self, messages, tools, depth, max_tokens, temperature, top_p):
        """Yields ("reasoning"|"content", text), ("tool", call) and finally ("done", info)."""
        from exllamav3 import Job, ArgmaxSampler, TopPSampler
        from tokenizers.decoders import DecodeStream
        torch = self.torch
        r = self.renderer(depth)
        prompt, how = self.prompt(messages, tools, depth)
        room = self.context - len(prompt) - 8
        if room < 16:
            raise ValueError("The prompt (%d tokens) does not fit the %d-token context." % (len(prompt), self.context))
        limit = max(1, min(int(max_tokens or 4096), room))
        sampler = ArgmaxSampler() if not temperature else TopPSampler(temperature=temperature, top_p=top_p)
        job = Job(input_ids=torch.tensor([prompt], dtype=torch.long), max_new_tokens=limit,
                  stop_conditions=self.stops, sampler=sampler, decode_special_tokens=True)
        out, state, depth_in, calls_sent, info = [], "reason", 0, 0, {}
        stream = DecodeStream(skip_special_tokens=False)
        began = time.time()
        first = None
        self.cancel.clear()
        self.generator.enqueue(job)
        try:
            while self.generator.num_remaining_jobs():
                if self.cancel.is_set():
                    self.generator.cancel(job)
                    info["cancelled"] = True
                    break
                for res in self.generator.iterate():
                    if res.get("stage") != "streaming":
                        continue
                    ids = res.get("token_ids")
                    for token in (ids.flatten().tolist() if ids is not None else []):
                        if first is None:
                            first = time.time()
                        if token in self.stops:
                            continue
                        out.append(token)
                        if state == "reason":
                            if token == self.OPEN_USER:
                                state, stream = "user", DecodeStream(skip_special_tokens=False)
                            elif token == self.OPEN_TOOL:
                                state = "tool"
                            else:
                                piece = stream.step(self.raw, token)
                                if piece:
                                    yield "reasoning", piece
                        elif state == "user":
                            if token == self.CLOSE_USER:
                                state, stream = "reason", DecodeStream(skip_special_tokens=False)
                            elif token == self.OPEN_CONTENT:
                                depth_in += 1
                            elif token == self.CLOSE_CONTENT:
                                depth_in -= 1
                            elif depth_in > 0:
                                piece = stream.step(self.raw, token)
                                if piece:
                                    yield "content", piece
                        elif state == "tool" and token == self.CLOSE_TOOL:
                            state, stream = "reason", DecodeStream(skip_special_tokens=False)
                            parsed = r.parse_response(out, tools=tools, prompt_ids=prompt)
                            for call in parsed.tool_calls[calls_sent:]:
                                calls_sent += 1
                                yield "tool", call
                    if res.get("eos"):
                        info.update({k: res.get(k) for k in ("eos_reason", "new_tokens", "cached_tokens",
                                                             "time_prefill", "time_generate")})
        finally:
            if self.generator.num_remaining_jobs():
                try:
                    self.generator.cancel(job)
                except Exception:
                    pass
        parsed = r.parse_response(out, tools=tools, prompt_ids=prompt)
        visible = dict(role="assistant", content=parsed.content or "",
                       tool_calls=[dict(function=dict(name=c.name, arguments=c.arguments)) for c in parsed.tool_calls
                                   if c.name])
        sig = signature(visible)
        if parsed.reasoning_content:
            self.reasoning[sig] = parsed.reasoning_content
            while len(self.reasoning) > 400:
                self.reasoning.pop(next(iter(self.reasoning)))
        stopped = str(info.get("eos_reason", "")).lower()
        natural = not info.get("cancelled") and len(out) < limit
        self.last = dict(key=canon([tools, depth]), n=len(messages), head=canon(messages), sig=sig, prompt=prompt,
                         completion=out + [self.RETURN]) if natural else None
        info.update(prompt_tokens=len(prompt), completion_tokens=len(out), how=how, wall=time.time() - began,
                    first=(first or time.time()) - began, length=not natural and not info.get("cancelled"),
                    reason=stopped, tool_calls=calls_sent)
        yield "done", info


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        s = self.server
        path = self.path.partition("?")[0]
        if path == "/health":
            self.send(dict(status="ok", model=MODEL_ID, busy=s.busy.locked()))
        elif path == "/v1/models":
            self.send(dict(object="list", data=[dict(id=MODEL_ID, object="model", created=s.created, owned_by="local",
                                                     max_model_len=s.engine.context)]))
        elif path == "/metrics":
            with s.mutex:
                self.send(dict(s.state, model=MODEL_ID, busy=s.busy.locked(), recent=list(s.recent),
                               engine=dict(mode="local", context=s.engine.context, load_seconds=round(s.engine.load_seconds)),
                               cache=s.engine.cache_info(), dwm=s.engine.dwm.status()))
        else:
            self.send(dict(error="unknown endpoint"), 404)

    def do_POST(self):
        s = self.server
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        except ValueError:
            return self.send(dict(error=dict(message="bad JSON")), 400)
        if self.path.partition("?")[0] == "/dwm":
            with s.busy:
                try:
                    action = data.pop("action", "status")
                    with s.engine.torch.inference_mode():
                        out = getattr(s.engine.dwm, action)(**data) if action in ("set", "capture", "status") else None
                    return self.send(out if out is not None else dict(error="unknown action"))
                except Exception as exc:
                    import traceback; traceback.print_exc()
                    return self.send(dict(error=repr(exc)[:400]), 500)
        if self.path.partition("?")[0] != "/v1/chat/completions":
            return self.send(dict(error=dict(message="unknown endpoint")), 404)
        messages, tools = data.get("messages") or [], data.get("tools") or None
        depth = data.get("reasoning_effort") or (data.get("chat_template_kwargs") or {}).get("depth") or s.engine.default_depth
        if depth not in ("low", "high", "max") and not isinstance(depth, (int, float)):
            depth = s.engine.default_depth
        limit = data.get("max_completion_tokens") or data.get("max_tokens")
        temperature = data.get("temperature", s.engine.cfg.get("temperature", 1.0))
        top_p = data.get("top_p", s.engine.cfg.get("top_p", 0.95))
        streaming = bool(data.get("stream"))
        want_usage = bool((data.get("stream_options") or {}).get("include_usage"))
        rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        with s.busy:
            sent_headers = False
            reasoning, content, calls, info = [], [], [], {}

            def event(delta, finish=None, usage=None):
                obj = dict(id=rid, object="chat.completion.chunk", created=created, model=MODEL_ID,
                           choices=[] if usage is not None and delta is None else
                           [dict(index=0, delta=delta or {}, finish_reason=finish)])
                if usage is not None:
                    obj["usage"] = usage
                block = b"data: " + json.dumps(obj).encode() + b"\n\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(block), block))
                self.wfile.flush()

            try:
                gen = s.engine.generate(messages, tools, depth, limit, temperature, top_p)
                for kind, value in gen:
                    if streaming and not sent_headers:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()
                        sent_headers = True
                        event(dict(role="assistant", content=""))
                    if kind == "reasoning":
                        reasoning.append(value)
                        if streaming:
                            event(dict(reasoning_content=value))
                    elif kind == "content":
                        content.append(value)
                        if streaming:
                            event(dict(content=value))
                    elif kind == "tool":
                        if not value.name:
                            continue
                        args = value.arguments if isinstance(value.arguments, str) else json.dumps(value.arguments or {})
                        call = dict(id="call_" + uuid.uuid4().hex[:20], type="function",
                                    function=dict(name=value.name, arguments=args))
                        calls.append(call)
                        if streaming:
                            event(dict(tool_calls=[dict(call, index=len(calls) - 1)]))
                    else:
                        info = value
            except (BrokenPipeError, ConnectionResetError):
                s.engine.cancel.set()
                return
            except Exception as exc:
                print("request failed", repr(exc)[:400], flush=True)
                with s.mutex:
                    s.state["failed"] += 1
                if not sent_headers:
                    return self.send(dict(error=dict(message=str(exc)[:300], type="invalid_request_error")), 400)
                return
            finish = "tool_calls" if calls else ("length" if info.get("length") else "stop")
            usage = dict(prompt_tokens=info.get("prompt_tokens", 0), completion_tokens=info.get("completion_tokens", 0),
                         total_tokens=info.get("prompt_tokens", 0) + info.get("completion_tokens", 0),
                         prompt_tokens_details=dict(cached_tokens=int(info.get("cached_tokens") or 0)))
            row = dict(time=created, prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
                       cached=usage["prompt_tokens_details"]["cached_tokens"], how=info.get("how"),
                       first_s=round(info.get("first", 0), 2), wall_s=round(info.get("wall", 0), 2),
                       prefill_s=round(info.get("time_prefill") or 0, 2), generate_s=round(info.get("time_generate") or 0, 2),
                       tools=len(calls), finish=finish)
            print("done", json.dumps(row), flush=True)
            with s.mutex:
                s.state["completed"] += 1
                s.state["prompt_tokens"] += usage["prompt_tokens"]
                s.state["completion_tokens"] += usage["completion_tokens"]
                s.recent.append(row)
                del s.recent[:-20]
            try:
                if streaming:
                    event({}, finish)
                    if want_usage:
                        event(None, usage=usage)
                    self.wfile.write(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
                    self.wfile.flush()
                else:
                    message = dict(role="assistant", content="".join(content) or None)
                    if reasoning:
                        message["reasoning_content"] = "".join(reasoning)
                    if calls:
                        message["tool_calls"] = calls
                    self.send(dict(id=rid, object="chat.completion", created=created, model=MODEL_ID, usage=usage,
                                   choices=[dict(index=0, message=message, finish_reason=finish)]))
            except (BrokenPipeError, ConnectionResetError):
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--port", type=int, default=8890)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    engine = Engine(cfg)
    server = ThreadingHTTPServer(("0.0.0.0", a.port), Handler)
    server.daemon_threads = True
    server.engine, server.busy, server.mutex = engine, threading.Lock(), threading.Lock()
    server.created, server.recent = int(time.time()), []
    server.state = dict(completed=0, failed=0, prompt_tokens=0, completion_tokens=0)
    print("READY %s context %d loaded in %.0fs" % (MODEL_ID, engine.context, engine.load_seconds), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
