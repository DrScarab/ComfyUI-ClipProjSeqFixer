"""ClipProj Seq Fixer — a CLIP pass-through node for long-sequence attention on Intel Arc.

This is an **Intel Arc only** workaround for
`ComfyUI-ClipProj <https://github.com/nicolab28/ComfyUI-ClipProj>`_. It exists
because of two regressions in Intel's compute-runtime driver
(`intel/compute-runtime` issues #963 and #973) that corrupt or OOM the text
encoder's causal self-attention under memory pressure. On NVIDIA/AMD it is a
harmless no-op.

Place it AFTER the ClipProj Apply (or ClipProj Loader) node:

    Load CLIP  ->  ClipProj Apply  ->  ClipProj Seq Fixer  ->  H3 node's clip input

It wraps the CLIP and adds three independent toggles:

  * chunked_attention  — workaround for an Intel Arc driver bug: under memory
    pressure the XPU SDPA kernel returns NaN / host OOM / exploding values.
    When on, the text encoder's causal self-attention is computed in chunks
    (exact) for sequences longer than ATTN_CHUNK_THRESHOLD, so the O(seq^2)
    score matrix is never built.

  * abort_on_nan       — raise instead of silently producing garbage when the
    encoded conditioning contains NaN/Inf.

  * debug              — print one line per encode with seq_len / rms / NaN / VRAM.

POTENTIALLY OBSOLETE: this node is a stop-gap. Once Intel fixes the compute-runtime
bugs in #963 / #973, the chunked-attention workaround can be disabled (and this
whole pack can be removed).

Nothing here depends on the ClipProj node's internals, so updating ComfyUI-ClipProj
does not lose the workaround or the diagnostics.
"""

import torch


BANNER = "*************** ClipProjSeqFixer ***************"

# Sequence length above which the chunked self-attention kicks in. The exact
# breakpoint is eviction- (i.e. memory-pressure-) dependent and has been seen
# below 5904 tokens, so keep this comfortably lower than the last known-good
# length. Chunking is exact, so a lower value is always safe — just slightly
# slower for that range.
ATTN_CHUNK_THRESHOLD = 1024

_CHUNK_ENABLED = True
_INSTALLED = False


def _rms(t):
    try:
        return float(t.float().pow(2).mean().sqrt())
    except Exception:
        return float("nan")


def _count_bad(t):
    try:
        return int(torch.isnan(t).sum()), int(torch.isinf(t).sum())
    except Exception:
        return 0, 0


def _mem(device):
    """VRAM state of the given device: 'free=.. alloc=.. reserved=.. total=..' MB."""
    try:
        if isinstance(device, str):
            device = torch.device(device)
        if device is None or getattr(device, "type", "") not in ("cuda", "xpu"):
            return "mem=n/a"
        backend = getattr(torch, device.type, None)
        if backend is None:
            return "mem=n/a"
        idx = device.index if device.index is not None else 0
        alloc = backend.memory_allocated(idx)
        reserved = backend.memory_reserved(idx)
        total = backend.get_device_properties(idx).total_memory
        return (f"free={(total - reserved) / 1048576:.0f}MB "
                f"alloc={alloc / 1048576:.0f}MB "
                f"reserved={reserved / 1048576:.0f}MB "
                f"total={total / 1048576:.0f}MB")
    except Exception:
        return "mem=n/a"


def _chunked_causal_attention(q, k, v, heads, enable_gqa=False, chunk=512):
    """Exact causal self-attention computed in query chunks.

    On Intel XPU the masked SDPA kernel corrupts (NaN) and the O(seq^2) einsum
    exhausts host memory once the sequence is long, so the full score matrix is
    never built: queries are sliced into chunks and each slice attends only to
    its causal prefix. Peak memory is O(seq * chunk) instead of O(seq^2).

    q, k, v arrive already reshaped to [B, heads/kv_heads, seq, dim_head]
    (skip_reshape=True). Returns [B, seq, heads * dim_head].
    """
    if enable_gqa:
        import comfy.ops
        k, v = comfy.ops.repeat_kv_for_gqa(k, v, q.shape[-3], -3)
    b, h, seq, d = q.shape
    scale = d ** -0.5
    qf, kf, vf = q.float(), k.float(), v.float()
    out = torch.empty((b, h, seq, d), dtype=q.dtype, device=q.device)
    for start in range(0, seq, chunk):
        end = min(start + chunk, seq)
        scores = qf[:, :, start:end] @ kf[:, :, :end].transpose(-2, -1)
        scores = scores * scale
        row = torch.arange(start, end, device=q.device).reshape(1, 1, -1, 1)
        col = torch.arange(end, device=q.device).reshape(1, 1, 1, -1)
        scores = scores.masked_fill(~(col <= row), float("-inf"))
        scores = scores.softmax(dim=-1)
        out[:, :, start:end] = (scores @ vf[:, :, :end]).to(q.dtype)
    return out.transpose(1, 2).reshape(b, seq, h * d)


def install_causal_attention_fix():
    """Route long causal sequences through chunked attention, once, idempotently.

    Patches the shared ``attention_pytorch`` that ``optimized_attention_for_device``
    returns for small inputs. The wrapper reads ``_CHUNK_ENABLED`` and
    ``ATTN_CHUNK_THRESHOLD`` at call time, so the node toggle takes effect
    without re-patching.
    """
    global _INSTALLED
    import comfy.ldm.modules.attention as _attn
    import comfy.ops
    if _INSTALLED:
        return

    SDP_BATCH_LIMIT = _attn.SDP_BATCH_LIMIT
    _reshape_qkv_to_heads = _attn._reshape_qkv_to_heads

    def attention_pytorch_causal(q, k, v, heads, mask=None, attn_precision=None,
                                 skip_reshape=False, skip_output_reshape=False, **kwargs):
        if _CHUNK_ENABLED and skip_reshape and mask is not None and q.shape[2] > ATTN_CHUNK_THRESHOLD:
            try:
                causal = bool(torch.equal(mask, mask.triu(1)))
            except Exception:
                causal = False
            if causal:
                return _chunked_causal_attention(q, k, v, heads,
                                                 kwargs.get("enable_gqa", False))

        if skip_reshape:
            b, _, _, dim_head = q.shape
        else:
            b, _, dim_head = q.shape
            dim_head //= heads
            q, k, v = _reshape_qkv_to_heads(q, k, v, b, heads, dim_head,
                                            kwargs.get("enable_gqa", False), expand_kv=False)
            q, k, v = map(lambda t: t.transpose(1, 2), (q, k, v))

        if mask is not None:
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)

        sdpa_keys = ("scale", "enable_gqa")
        sdpa_extra = {k: v for k, v in kwargs.items() if k in sdpa_keys}

        if SDP_BATCH_LIMIT >= b:
            out = comfy.ops.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                         dropout_p=0.0, is_causal=False,
                                                         **sdpa_extra)
            if not skip_output_reshape:
                out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)
        else:
            out = torch.empty((b, q.shape[2], heads * dim_head), dtype=q.dtype,
                              layout=q.layout, device=q.device)
            for i in range(0, b, SDP_BATCH_LIMIT):
                m = mask
                if mask is not None:
                    if mask.shape[0] > 1:
                        m = mask[i : i + SDP_BATCH_LIMIT]
                out[i : i + SDP_BATCH_LIMIT] = comfy.ops.scaled_dot_product_attention(
                    q[i : i + SDP_BATCH_LIMIT],
                    k[i : i + SDP_BATCH_LIMIT],
                    v[i : i + SDP_BATCH_LIMIT],
                    attn_mask=m, dropout_p=0.0, is_causal=False, **sdpa_extra
                ).transpose(1, 2).reshape(-1, q.shape[2], heads * dim_head)
        return out

    _attn.attention_pytorch = _attn.wrap_attn(attention_pytorch_causal)
    _INSTALLED = True


def _set_chunk(enabled):
    global _CHUNK_ENABLED
    _CHUNK_ENABLED = bool(enabled)
    install_causal_attention_fix()


class _ClipProjSeqFixer:
    """Delegating CLIP wrapper that instruments the encode and applies the fixes."""

    def __init__(self, clip, abort_on_nan, debug, chunked_attention):
        self.__dict__["_clip"] = clip
        self.__dict__["_abort"] = abort_on_nan
        self.__dict__["_debug"] = debug
        self.__dict__["_chunked"] = chunked_attention

    def __getattr__(self, name):
        return getattr(self.__dict__["_clip"], name)

    def clone(self):
        return _ClipProjSeqFixer(self.__dict__["_clip"].clone(),
                                 self.__dict__["_abort"],
                                 self.__dict__["_debug"],
                                 self.__dict__["_chunked"])

    def encode_from_tokens_scheduled(self, tokens, unprojected=False, add_dict={},
                                     show_pbar=True):
        _set_chunk(self.__dict__["_chunked"])
        if self.__dict__["_debug"]:
            print(f"{BANNER} encode START chunked={self.__dict__['_chunked']} "
                  f"abort={self.__dict__['_abort']}", flush=True)
        device = None
        if self.__dict__["_debug"]:
            try:
                import comfy.model_management
                device = comfy.model_management.get_torch_device()
            except Exception:
                device = None
        out = self.__dict__["_clip"].encode_from_tokens_scheduled(
            tokens, unprojected=unprojected, add_dict=add_dict, show_pbar=show_pbar)
        self._check(out, device=device)
        return out

    def _check(self, out, device=None):
        if not isinstance(out, (list, tuple)):
            out = [out]
        for pair in out:
            if not isinstance(pair, (list, tuple)) or len(pair) < 1:
                continue
            cond = pair[0]
            if not isinstance(cond, torch.Tensor):
                continue
            nan, inf = _count_bad(cond)
            seq = cond.shape[1] if cond.dim() >= 2 else -1
            if self.__dict__["_debug"]:
                mem_dev = device if device is not None else cond.device
                print(f"{BANNER} conditioning seq_len={seq} rms={_rms(cond):.4f} "
                      f"nan={nan} inf={inf} {_mem(mem_dev)}", flush=True)
            if self.__dict__["_abort"] and (nan or inf):
                raise RuntimeError(
                    f"ClipProjSeqFixer: conditioning has NaN/Inf "
                    f"(nan={nan}, inf={inf}, seq_len={seq}) — aborting the run. "
                    f"Disable 'abort_on_nan' to continue anyway.")


class ClipProjSeqFixer:
    """CLIP pass-through for long-sequence causality on Intel Arc, with diagnostics."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "chunked_attention": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Chunk the text encoder's self-attention for long "
                               "sequences (>1024 tokens) to avoid an Intel Arc driver "
                               "bug that causes NaN/OOM. Leave on; turn off after a "
                               "driver update."}),
                "abort_on_nan": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Abort the run if the encoded conditioning contains "
                               "NaN/Inf instead of producing garbage."}),
                "debug": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Print ClipProjSeqFixer diagnostics (seq_len, rms, NaN, "
                               "VRAM) for the conditioning."}),
            },
        }

    RETURN_TYPES = ("CLIP",)
    RETURN_NAMES = ("clip",)
    FUNCTION = "apply"
    CATEGORY = "diagnostics"
    DESCRIPTION = ("Wrap a CLIP (place after ClipProj Apply) with toggleable "
                   "diagnostics and the chunked long-sequence attention workaround. "
                   "Intel Arc only — a no-op elsewhere.")

    def apply(self, clip, chunked_attention=True, abort_on_nan=True, debug=False):
        _set_chunk(chunked_attention)
        return (_ClipProjSeqFixer(clip, abort_on_nan, debug, chunked_attention),)


NODE_CLASS_MAPPINGS = {"ClipProjSeqFixer": ClipProjSeqFixer}
NODE_DISPLAY_NAME_MAPPINGS = {"ClipProjSeqFixer": "ClipProj Seq Fixer"}
