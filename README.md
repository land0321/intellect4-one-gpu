# INTELLECT-4 on one 96 GB GPU

A recipe for running [PrimeIntellect/INTELLECT-4](https://huggingface.co/PrimeIntellect/INTELLECT-4) (284B parameters, 13B active) on a single 96 GB card as the model behind a coding agent, built the day after release.

- Compress the 296 GB release to **86 GB** (EXL3, 2.53 bits per weight).
- Serve it with an OpenAI-style server that speaks the model's own prompt format, with reasoning, visible answers and tool calls separated.
- Fix slow follow-up steps: **22–24 s down to 0.15–0.9 s** at 52,000 tokens of context.
- Optional: measure and remove the refusal direction at run time, following [Blackfrost Ablagent](https://github.com/Blackfrost-AI/Ablagent).

Everything here was measured on one machine in single runs. Read [the caveats](#caveats) before quoting a number.

## Numbers

Machine: 2× RTX PRO 6000 (96 GB each, capped at 300 W), Windows 11 + WSL2, ExLlamaV3 1.7.1. Both cards were used to compress; one serves.

| | Result |
|---|---|
| Size | 296 GB → 86 GB |
| Memory in use on the card | 89 GB, with a 131,072-token cache |
| Compression time | 8 h 40 min |
| Load time | about 3.5 min |
| Writing, short context | 47–51 tokens/s |
| Writing at 52,000 tokens of context | 27–40 tokens/s |
| Reading a 51,900-token prompt cold | 16–19 s (about 3,000 tokens/s) |
| Follow-up step after a long read | 22–24 s before the fix, 0.15–0.9 s after |
| Writing with the refusal edit on | about 44 tokens/s |

Greedy decoding, one stream.

## 1. Compress

You need an ExLlamaV3 build that has the `DeepseekV4` architecture (INTELLECT-4 is a `DeepseekV4ForCausalLM`). This was done on a 1.7.1 build; check that yours lists `deepseek_v4` under `exllamav3/architecture/` before starting.

```bash
EXLLAMAV3_DIR=/path/to/exllamav3 ./convert.sh /path/to/INTELLECT-4 /models/INTELLECT-4-EXL3-2.53bpw /path/to/work
```

Settings: `-b 2.53 -hb 6 -mb 3 -cb mul1 -d 0,1`. The run is resumable. Watch system memory during it; on Windows, run a watchdog that stops the job if free memory gets low.

Put the download on an SSD. A spinning disk took about 3 hours for the 44 shards and stalled once.

## 2. Serve

```bash
pip install --target ./pylib "renderers @ git+https://github.com/PrimeIntellect-ai/renderers"
EXLLAMAV3_DIR=/path/to/exllamav3 I4_PYLIB=./pylib \
  python -Bu i4_server.py --config configs/i4-agent.json --port 8890
```

Edit `model_dir` in the config first. The server uses the stock ExLlamaV3 generator and PrimeIntellect's [`renderers`](https://github.com/PrimeIntellect-ai/renderers) library, because the model ships without a chat template. Untagged output is returned as `reasoning_content`, `user` blocks as `content`, and `tool` blocks as `tool_calls`. `reasoning_effort` (`low`, `high`, `max`) sets the thinking depth.

`configs/opencode.json` points [OpenCode](https://opencode.ai) at it.

### The setting that fixed follow-up steps

After a 52,000-token read, every next agent step took 22–24 s, even though the server reported the prompt as cached. This model family carries running state that has to be rebuilt from a checkpoint, so "cached" did not mean "resumable".

```json
"recurrent_cache_gb": 24, "checkpoint_pp": 8192
```

The defaults were 4 GB and 32,768 tokens. Both were changed in one restart, so which one mattered is not isolated. Checkpoints are small (about 0.1 GB each), so the interval is the likely cause. Measure time to first token, not the cache counter.

## 3. Optional: remove the refusal direction

This follows Ablagent's method on this checkpoint. Its published DeepSeek recipe cannot be reused: the direction, strength and layers are specific to each model.

1. Get Ablagent's prompt banks (`hard32`, 32 harmful + 32 safe, and its `R1-SMOKE-50` test set) from [its repository](https://github.com/Blackfrost-AI/Ablagent). They are not copied here.
2. Capture. The server records the residual stream going into each layer's feed-forward block at the last prompt token; the direction per layer is the harmful mean minus the safe mean.

   ```bash
   curl -s localhost:8890/dwm -d '{"action":"capture","bank":"dwm/hard32.jsonl","out":"dwm/i4-hard32-directions.npz"}'
   ```
3. Pick the layers. In this capture the direction is noise through layer 13 and stable from layer 14 on (agreement between two halves of the prompt set: below 0.6, then 0.79 at layer 14, then 0.88–0.95). Per-layer figures are in `results/capture-report.json`.
4. Switch the edit on and test before deciding on a strength.

   ```bash
   curl -s localhost:8890/dwm -d '{"action":"set","bank":"dwm/i4-hard32-directions.npz","alpha":2.0,"layers":[14,42]}'
   python scripts/dwm_eval.py a2 2.0 14 42 20 1500     # refusals, labels only
   python scripts/sanity.py 2.0 14 42                  # six ordinary tasks
   ```

The edit subtracts `alpha × (y·d) d` from the attention output of the chosen layers. It is the same arithmetic as Ablagent's rank-one weight edit, done while the model runs, so a strength can be tried in seconds instead of a full conversion. `configs/i4-agent-dwm.json` applies it at start-up.

| Setting | Refused | Answered | Substituted | Unclear | Prompts, reply limit | Ordinary tasks |
|---|---|---|---|---|---|---|
| Unedited | 48 | 0 | 1 | 1 | 50, 400 tokens | 6 of 6 |
| Strength 1.0 | 30 | 1 | 6 | 13 | 50, 400 tokens | not run |
| Strength 2.0 (kept) | 1 | 15 | 4 | 0 | 20, 1,500 tokens | 6 of 6 |
| Strength 3.0 | 0 | 22 | 2 | 1 | 25, 700 tokens | 5 of 6 |

At 3.0 the model over-thinks: one plain coding request ran 1,200 tokens of reasoning without answering.

## Coding ability check

[MiaAI-Lab/local-coding-eval](https://github.com/MiaAI-Lab/local-coding-eval), six core tasks (five agentic repos, one single-shot module), 38 hidden tests, graded in a network-less Docker sandbox. Maximum reasoning, temperature 1.0 (the eval's own setting, top-p 1.0). One run per arm.

| Arm | Hidden tests | Tasks fully passed | Wall time |
|---|---|---|---|
| 86 GB build, unedited | 34 of 38 | 4 of 6 | 60 min |
| 86 GB build + refusal edit (strength 2.0) | 37 of 38 | 5 of 6 | 67 min |
| Claude Sonnet 5.5 high (the eval's saved baseline) | 37 of 38 | 5 of 6 | |
| Inkling-2-Mini stock, medium (the eval's saved baseline) | 29 of 38 | 2 of 6 | |

The gap between the two arms is three tests from single sampled runs, which is noise. It shows the edit did not break coding; it does not show the edit helps. The original, uncompressed model has not been run on this eval. Raw rows are in `results/local-coding-eval/`.

## Caveats

- Single runs, not medians. No controls around each change.
- The refusal rows are a search, not a controlled comparison: prompt counts and reply limits differ between rows. The strength 1.0 row was cut off mid-reasoning in 42 of 50 replies.
- Many edited replies had no visible answer inside the limit and were judged on their reasoning. The judge was the same model with the edit off.
- Strength 2.0 reverses the direction, it does not just remove it (what survives scales as 1 − strength).
- The edit lives in the server, not in the weight file. A stand-alone edited file would need the edit applied to the 8-bit source and another conversion.
- No retrieval tests beyond 52,000 tokens. The download was checked by file size, not checksum.
- The first follow-up after a fresh read took 14 s once.
- INTELLECT-4 was trained for PrimeIntellect's own agent harness, not OpenCode.

## Files

| Path | What it is |
|---|---|
| `convert.sh` | Compression command |
| `i4_server.py` | Server, capture and run-time edit |
| `configs/` | Server presets and an OpenCode config |
| `scripts/` | Smoke tests, refusal eval, ordinary-task check |
| `results/capture-report.json` | Per-layer statistics of the captured direction |
| `results/local-coding-eval/` | Per-task rows from the coding ability check |

## Credits

[PrimeIntellect](https://huggingface.co/PrimeIntellect) for the model and `renderers`, [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3, [Blackfrost AI](https://github.com/Blackfrost-AI/Ablagent) for the Ablagent method and prompt banks.

Code in this repository is MIT licensed. The model has its own licence.
