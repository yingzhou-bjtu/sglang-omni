# Inkling-2-Mini: native packed checkpoint on one S5000

Inkling is the cascade's **external SGLang chat service**. Omni starts it;
SGLang owns the attention, MoE and DSpark implementation. This opt-in profile
uses the original NVFP4/MXFP8 experts and bundled `mtp.safetensors`. It does
not convert the checkpoint to BF16 or turn off speculation.

## Reproduce

Use an isolated, MUSA-enabled environment with a compatible SGLang kernel
wheel. The tested stack was torch/torch_musa `2.11.0.post2+musa5.2.0`,
torchada `0.1.111`, Triton `3.2.0`, sglang-kernel `0.4.10`, MATE `0.2.6`.
Do not run the Omni launcher's CUDA `install` command in this environment.
Set `OMNI_SRC` to this checkout, `SGLANG_SRC` to a **clean** SGLang checkout
at `0cc32d64030cef5d486b81a5fbe2e84fcb696f00`, `MODEL` to the model
directory, and `INKLING_MUSA_PYTHON` to the absolute path to the interpreter.
The source pin is the MUSA 5.2 port, not a commit in public SGLang main.
The tested baseline Python source tarball has SHA-256
`10c7568871f943b17914b82ba9df3c9b54048d6893ea196cd1288578c0048c8c`.

```bash
export INKLING_MUSA_PYTHON
profile="$OMNI_SRC/examples/streaming_cascade/s5000/inkling_musa"
git -C "$SGLANG_SRC" apply --check "$profile/sglang-inkling-s5000-validated.patch"
git -C "$SGLANG_SRC" apply "$profile/sglang-inkling-s5000-validated.patch"
export PYTHONPATH="$SGLANG_SRC/python:$OMNI_SRC${PYTHONPATH:+:$PYTHONPATH}"
bash "$OMNI_SRC/examples/streaming_cascade/inkling_chat_service.sh" serve \
  --model-path "$MODEL" --speculative-algorithm DSPARK \
  --attention-backend triton --speculative-draft-attention-backend triton \
  --sampling-backend pytorch --reasoning-parser inkling --tool-call-parser inkling2 \
  --context-length 2048 --max-total-tokens 2048 --swa-full-tokens-ratio 1 \
  --cuda-graph-backend-prefill full --cuda-graph-bs-prefill 16 32 64 128 \
  --cuda-graph-bs-decode 1 \
  --host 127.0.0.1 --port 18003
```

This requests full prefill, target verification and draft graphs. Actual
3-, 30-, 125- and 5-token requests selected graph replay on the tested card.
Use full prefill, not breakable prefill, which stalled during replay on this
stack. In a second terminal, with `profile` set as above:

```bash
python3 "$profile/check_service.py" --base-url http://127.0.0.1:18003
```

The smoke check requires a first token, `19+23 → 42`, a completed SSE
`tts_start({"text":"ORCHID"})` call, and a stochastic generation with actual
DSpark verifier steps. Returning `/v1/models` or capturing graphs is not
enough. This is a BS=1 chat smoke, not a throughput or general-quality result.

## Which providers are used?

- The **published checkpoint** runs a MUSA Triton source-row GEMV that indexes
  packed experts directly, preserving the split-K partial layout. BF16 grouped
  GEMM is not a substitute for these weights. The activation epilogue uses the
  existing Triton routed SwiGLU; a bit-exact FP32 scale representation avoids
  a failing old-Triton lowering. Torchada activates before SGLang imports.
- For **BF16 expert weights only** (contiguous, aligned, TP=EP=1), MATE runs
  grouped GEMM with per-expert padding to 128 rows. `check_experts.py` checks
  the actual provider call, graph replay with changing routes and CPU parity.
  It does not establish that the published checkpoint uses the BF16 path.
- The MUSA target uses relative-bias attention, the true attention gate/sink,
  and portable short convolution. DSpark uses its real draft head (FP64
  weight preparation on the host at load time) and Triton verification.

The single full patch above is for the pinned **MUSA** checkout, not the
Omni CUDA launcher's pin. The smaller `sglang-mate-bf16.patch` and
`sglang-portable-kernels.patch` are standalone operator review aids; do
not apply them on top of the full patch.
