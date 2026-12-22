# ClipProj Seq Fixer

A [ComfyUI](https://github.com/comfyanonymous/ComfyUI) custom node that wraps a
`CLIP` with toggleable diagnostics and an **exact chunked-attention workaround**
for a long-sequence bug in the interaction between
[ComfyUI-ClipProj](https://github.com/nicolab28/ComfyUI-ClipProj) (the projection
node) and **Intel Arc** GPUs.

> Everything here targets the text-encoder output produced by
> [ComfyUI-ClipProj](https://github.com/nicolab28/ComfyUI-ClipProj): the node is a
> pass-through meant to be wired **after** a ClipProj projection node.

> **Intel Arc only.** This node exists to work around two regressions in Intel's
> `intel/compute-runtime` driver (the Level-Zero / OpenCL runtime). On NVIDIA or
> AMD it is a harmless no-op.

> **Potentially obsolete.** This is a stop-gap. Once Intel fixes the underlying
> `intel/compute-runtime` driver bugs (issues **#963** and **#973**), the
> `chunked_attention` workaround can be disabled and this whole pack can be
> removed.

---

## What it does

Wire it **after** the [ComfyUI-ClipProj](https://github.com/nicolab28/ComfyUI-ClipProj)
projection node, before the node that consumes the `CLIP` (e.g. a MiniMax H3
text-encoder node):

```
Load CLIP  →  ClipProj Apply  →  ClipProj Seq Fixer  →  H3 node's "clip" input
```

It passes the `CLIP` through unchanged and adds three toggles:

| toggle | default | purpose |
|---|---|---|
| `chunked_attention` | `True` | Exact long-sequence causal self-attention workaround (see below) |
| `abort_on_nan` | `True` | Raise if the encoded conditioning contains NaN/Inf |
| `debug` | `False` | Print `seq_len / rms / nan / VRAM` per encode |

## Why it exists

On an Intel Arc A770 the MiniMax H3 text encoder (a Qwen3-VL model projected via
ClipProj) produces **all-NaN** conditioning or an
`UR_RESULT_ERROR_OUT_OF_HOST_MEMORY` (error 38) once the conditioning sequence
exceeds roughly **6000 tokens** (a 15 s reference video plus several reference
images):

- `seq 5561` → clean (`cond rms ≈ 5.6`)
- `seq 7015` → NaN / OOM / exploding values (`cond rms` up to `8.4e8`)

The root cause is **not** the model, ComfyUI, or the ClipProj node — it is a bug
in Intel's **compute-runtime** driver, triggered by memory pressure.

## How the workaround works

`install_causal_attention_fix()` patches ComfyUI's shared
`comfy.ldm.modules.attention.attention_pytorch` once. For causal sequences longer
than a threshold it routes the text encoder's self-attention through
`_chunked_causal_attention()`, which slices the **queries** into 512-token chunks,
each attending only to its causal prefix. The O(seq²) score matrix is never
materialised — peak memory is O(seq × chunk) instead, dropping the encode from
~6.3 GB transient to ~800 MB at `seq 7015`.

- Exact — verified **bit-identical** to full causal attention.
- The workaround only affects the one-time text-encoder encode; DiT sampling is
  untouched.
- It is **self-contained** and deliberately does not touch
  [ComfyUI-ClipProj](https://github.com/nicolab28/ComfyUI-ClipProj), so that node
  can be updated freely without losing the fix.

## Installation

Clone into your `custom_nodes/` directory and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/DrScarab/ComfyUI-ClipProjSeqFixer
```

The node then appears in the `diagnostics` category as **ClipProj Seq Fixer**.

## Compatibility

- **GPU**: Intel Arc (tested on an Arc A770 16 GB, `xe` kernel driver, XPU
  PyTorch).
- **CUDA / other backends**: the node is a no-op — it just passes the CLIP through
  with the standard attention path.
- **Requires**: [ComfyUI-ClipProj](https://github.com/nicolab28/ComfyUI-ClipProj)
  upstream is recommended but not strictly required to import this node; the
  workaround targets the text-encoder attention regardless of which projection
  node produced the CLIP.

## License

MITNC-1.0 — see [LICENSE](LICENSE).
