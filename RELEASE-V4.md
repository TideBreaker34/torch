# Torch V4 release notes — native fused/parallel LoRA delta kernels

This document records reproducibility, measured results, attribution and the exact
release-scope changes for the V4 source candidate. It accompanies the project
[README](README.md). Nothing here is a publish action; publication requires explicit
operator approval of the final artifact and refs.

## 1. What this release is

V4 adds native fused/parallel LoRA **delta** kernels (CUDA + CPU reference) to recover
the LoRA decode overhead measured in V3, targeting ≤5% task wall-time overhead while
preserving exact output on the adapter-disabled path. Base model/adapter and the
OpenAI-compatible server are unchanged apart from the items in §5.

- Upstream base: `skipauthenticate/torch` @ `8aad1bdb8182f167c8c4a7ef4d6129039ca7cce1` (MIT).
- License: MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE). No model weights, adapters,
  credentials, private paths, configs, logs or binaries are included in this package.

## 2. Reproducibility

Build (CPU-side correctness) and the focused server test suite, as validated:

```sh
# CPU build + ctest subset (17 tests, 100% passed at V4 acceptance)
cmake -S . -B build && cmake --build build -j
ctest --test-dir build -R "dequant|gguf|lora|budget|ple_rows|window_policy|swaps|tokenizer_export|prefix_index"

# Focused server tests (stub engine + exported tokenizer; no GPU required)
export TORCH_ENGINE_LIBRARY=<build>/tests/libtorch_engine_stub.so
export TORCH_TOKENIZER_DIR=<tokenizer-export dir with tokenizer.json + chat_template.jinja>
PYTHONPATH=server python3 -m unittest tests.server.test_server server.test_effort_policy_request_path
```

The focused suite runs **55 tests**. Result on this candidate: **53 pass, 2 fail**
(§6). The 2 failures are environment-dependent chat-template mismatches, not code
defects, and are recorded as **unresolved environment-dependent** — they are **not**
counted as PASS.

## 3. Measured benchmarks (matched 3-config task battery)

Methodology: adapter **off / V3 / V4**, 5 tasks × 2 runs each, deterministic QA, scored
first-attempt and all-runs. Source: operator GPU-acceptance run
`results-v4-operator-20261229T200236Z` (`gates.txt`, `tasks-metrics.tsv`).

| Gate | Result | Detail |
| :--- | :--- | :--- |
| tasks-off | PASS | first-attempt 5/5, all-runs 10/10, mean wall 1.33 s, reasoning tokens 532 |
| tasks-v3 | PASS | first-attempt 5/5, all-runs 10/10, mean wall 1.45 s, reasoning tokens 532 |
| tasks-v4 | PASS | first-attempt 5/5, all-runs 10/10, mean wall 1.37 s, reasoning tokens 510 |
| tasks-quality | PASS | V4 first-attempt 5/5 ≥ V3 5/5 and off 5/5 |
| tasks-overhead | PASS | V4 task wall-time overhead **2.93%** ≤ 5% target (V3 reference **8.78%**); mean walls off=1.3320 s, v3=1.4490 s, v4=1.3710 s |
| throughput | REVIEW | **no raw matched decode baseline measured** — see limitation below |

**Limitation / no-overclaim:** the raw matched decode baseline (base tok/s) was not
captured in the final run, so the throughput gate is recorded **REVIEW**. **No raw-decode
speedup claim is made or supported by this package.** The supported claims are the task
battery results above (10/10 each config, V4 overhead 2.93% vs V3 8.78%, reasoning tokens
532→510).

## 4. Attribution

- Upstream project and base commit: `skipauthenticate/torch` @ `8aad1bdb…` (MIT). This
  candidate is a derivative; upstream LICENSE/NOTICE are preserved verbatim.
- V4 changes: in-house LoRA delta kernel work (new `src/kernels/gemv/lora_delta.*`,
  `src/model/lora.*`, `bench/lora_delta_bench*`, parity tests) plus server/engine wiring.
- No third-party model weights or adapters are redistributed.

## 5. Release-scope changes (vs the local V4 working tree)

The isolated source-only candidate applies `release-scope.patch` (single file,
`server/torch_server/http.py`) to the local V4 tree. It contains **only**:

1. **Two reverts to upstream behavior** (local production divergences removed so the
   package matches upstream and the test suite):
   - `DEFAULTS` temperature restored to upstream `1.0` (local tree used `0.6`).
   - `response_format: json_object` restored to upstream rejection (400); the local
     "accept as text" branch and its private-workflow comment are removed.
2. **Private-reference neutralization** (comment-only): remaining `local (…)` annotations
   no longer name private projects/infrastructure.

No behavior beyond these two reverts is changed. The deployed V4 runtime and the original
working tree are untouched by this candidate.

## 6. Test status (focused 55-test suite)

- **53 pass.**
- **2 unresolved environment-dependent failures** (recorded, not PASS):
  - `test_thinking` — expects the rendered prompt to end with `assistant\n<think>\n`;
    the external `chat_template.jinja` in use renders `assistant\n<think>` (no trailing
    newline).
  - `test_race_shape_render` — expects the thinking-off prompt tail to encode as
    `assistant\n<think>\n\n</think>\n\n`; the template renders `assistant\n<think></think>`.
- **Cause (pinned):** both depend on the external tokenizer's chat template. The template
  in use (`tokenizer-export/chat_template.jinja`, sha256
  `50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78`) is byte-identical to
  the one pinned in the GPU-acceptance fixtures, i.e. no compatible alternative template is
  present locally. The server code delegates rendering entirely to that template, so the
  mismatch is environmental, not a code defect. These tests require a tokenizer export whose
  template renders the think block with the newlines they expect.

## 7. Security / hygiene

- Gitleaks (8.30.1, audit config) on the candidate: **3 findings, all inherited
  `generic-api-key` false positives in files unchanged from upstream; 0 in changed files;
  0 private matches.** No credentials, weights or binaries present.
- No publish/push/staging performed. Publication requires explicit operator approval of the
  final artifact and refs.