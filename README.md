# Qwen4-35B-A3B on one RTX 3090: vLLM patches

[AI:claude-fable-5-2]

sm86 patches for serving [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) from one 24 GB RTX 3090 with
vLLM, rebased onto vLLM nightly `124544149d2b97548cbac09ded95dbe51da9255f`
(image `vllm/vllm-openai:nightly-124544149d2b97548cbac09ded95dbe51da9255f`).

This is a fork of [ChriZzn/Qwen4-35B-A3B-RTX3090](https://github.com/ChriZzn/Qwen4-35B-A3B-RTX3090). Go there for
the benchmarks, quality measurements, quantization scripts, kernel tests and the Docker launcher. Its numbers were
measured on `vllm/vllm-openai:qwen4`, not on this rebase. The rebase is checked statically only (the series applies,
the patched files parse, their vLLM imports resolve) and has not run on a GPU.

## Patches

Written for the checkpoint
[chrizzn/Qwen4-35B-A3B-RTX3090-GPTQ-INT4](https://huggingface.co/chrizzn/Qwen4-35B-A3B-RTX3090-GPTQ-INT4): GPTQ INT4
experts on Hadamard-rotated inputs, INT8 dense layers and heads, NVFP4 n-gram table, and an INT8 DFlash2 drafter in
`dflash2-int8/`. That checkpoint loads only with these patches.

"Other quants" says whether a patch also acts with a different Qwen4-35B-A3B checkpoint on sm86. It is read from
each patch's gate, not measured.

| patch | what it does | switch | other quants |
|---|---|---|---|
| `0001-quant-embed` | INT8 token embedding through compressed-tensors | | no: needs an INT8 embedding |
| `0002-hc-int8-sm86` | fused INT8 hyper-connection kernels; the weights are quantized at load | `RTX_HC_INT8` (default 1) | yes, and BF16 hyper-connections become INT8, so quality changes too |
| `0003-w8a16-small-linear-sm86` | INT8 weight-only linear kernel, and a one-launch GEMV for the small BF16 linears | `RTX_W8A16`, `RTX_SMALL_LINEAR` (default 1) | small-linear part yes; W8A16 only for 8-bit symmetric per-channel layers |
| `0004-mtp-draft-vocab` | MTP draft logits over the frequent tokens of `draft_vocab.pt` | `RTX_MTP_VOCAB` (path) | no: needs an INT8 lm_head |
| `0005-embed-host` | INT8 embedding table in pinned host RAM | `RTX_EMBED_HOST=1` | no: needs an INT8 embedding |
| `0006-dflash2-taps` | hidden-state taps for a DFlash2 drafter | a `dflash` drafter is configured | yes |
| `0007-prompt-logprobs-chunk` | prompt log-probs 128 positions at a time instead of 1024 | `VLLM_PROMPT_LOGPROBS_CHUNK` | yes |
| `0008-hadamard-experts` | rotates the MoE input and intermediate for Hadamard-quantized experts | `rtx_hadamard` in the checkpoint config | no |
| `0009-vision-stage-offload` | vision tower in host RAM, copied to the GPU one block at a time | `--cpu-offload-params visual` | yes |
| `0010-dflash2-codebooks-host` | DFlash2 selector tables in pinned host RAM | `RTX_DRAFT_CODEBOOK_HOST=1` | yes |
| `0011-dflash2-draft-vocab` | DFlash2 candidates over the frequent tokens of `draft_vocab_multi.pt` | `RTX_DFLASH_VOCAB` (path) | no: needs an INT8 lm_head |
| `0012-qsa-fused-indexer-sm86` | BF16 QSA indexer prepare in one kernel where upstream's fused kernel is off | `RTX_QSA_FUSED=0` turns it off | with an `fp8` or `rtx_kv4` main KV cache; with `nvfp4` upstream's fused kernel runs instead |
| `0013-kv4-sm86` | 4-bit KV cache | `--kv-cache-dtype rtx_kv4` | yes |

Changes from the upstream series:

- `0001` is only the embedding hunk. Upstream now passes the quant config to the lm_head and shares the target's
  embedding and lm_head with the MTP head.
- `0013` keeps `rtx_kv4` out of upstream's fused QSA prepare kernel, which now also runs for uint8 caches below
  sm_89 and would write its own layout.

## Applying

The patches apply in numeric order to the `vllm` package of that commit, from the directory that holds `vllm/`:

```bash
cd "$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')"
for p in /path/to/patches/*.patch; do git apply "$p"; done
```

`patches/draft_vocab.pt` and `patches/draft_vocab_multi.pt` are the token lists `0004` and `0011` read. Both
default to `/opt/qwen4-rtx3090/draft_vocab.pt`; point `RTX_MTP_VOCAB` or `RTX_DFLASH_VOCAB` at the file to use.

The upstream launcher (`docker/serve.sh`) has the serving flags. The ones tied to the patches are
`--kv-cache-dtype rtx_kv4` and a `dflash` speculative config whose drafter uses `kv_cache_dtype: bfloat16` and
`attention_backend: TRITON_ATTN`.

## License

Apache-2.0 (see `LICENSE`). The patches modify [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0); `0006` is
adapted from [tonyd2wild/Qwen4-35B-A3B-RTX3090](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090) (Apache-2.0).
