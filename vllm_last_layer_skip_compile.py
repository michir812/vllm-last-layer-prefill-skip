"""
"Last-layer skip" patch for vLLM 0.33.0 (prefill, variant A) -- compile-capable version (experimental)
Same computation as vllm_last_layer_skip.py, but the last decoder layer runs inside a custom op
(lls::last_layer_forward) that is added to compilation_config.splitting_ops. The op always runs eagerly
(outside the compiled graph), so the per-step branch and the number of selected rows are not frozen by
torch.compile. The other layers stay compiled.

Differences from vllm_last_layer_skip.py:
  - The target layer is decided when the layer is constructed (last layer index), not when the KV cache is
    initialized: torch.compile traces the model during the memory profiling run, before that.
  - The op writes into output buffers allocated before it (like unified_attention_with_output), because
    piecewise CUDA graphs read the next piece's inputs from fixed addresses.
  - "Is this step truncated" is decided by comparing with another attention layer's num_actual_tokens,
    because CUDA graph padding makes hidden_states longer than the real number of tokens.
  - cudagraph_mode=FULL (full graphs also for mixed prefill/decode batches) is refused: the graph would replay
    the original path on truncated metadata. FULL_AND_PIECEWISE (the default), PIECEWISE, FULL_DECODE_ONLY
    and NONE are fine: pure-decode steps never use the truncated path.
  - In compile mode, the last layer (which runs eagerly inside the op) uses vLLM's CUDA kernels for RMSNorm and
    activations, as in eager mode, instead of the PyTorch-native versions chosen for torch.compile (fewer kernels
    in the decode CUDA graph). They are switched only while the op runs, because some modules are shared with the
    other (compiled) layers. RoPE stays native (its module and cos/sin cache are shared across layers).
    LLS_CUDA_KERNELS=0 disables this.
  - In decode-only steps, the last layer reuses the attention metadata of another full-attention layer in the same
    KV cache group instead of rebuilding its own (it would be identical). Only when the metadata builder keeps no
    per-builder GPU buffers, so full CUDA graphs stay valid. LLS_REUSE_DECODE_METADATA=0 disables this.
  - install() sets VLLM_DISABLE_COMPILE_CACHE=1 unless already set (kv_sharing_fast_prefill is excluded from
    vLLM's compile-cache hash; disabling the cache avoids loading a graph compiled without the patch).

Usage:
    import os; os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    import vllm_last_layer_skip_compile as P
    P.install()
    llm = LLM(model=..., kv_sharing_fast_prefill=True, ...)   # enforce_eager=True or False
    P.check_installed(llm)

Note: with full CUDA graphs for decode, decode steps replay the captured graph and do not run the op's Python
code, so orig_calls does not count them (fast_calls is unaffected: prefill steps never use full graphs).
"""

import contextlib
import os
import re

import torch

STATS = {"fast_calls": 0, "orig_calls": 0,   # calls of the op body (the last layer)
         "meta_reused": 0, "meta_built": 0}  # last layer's metadata: reused from a sibling group / built
TARGET_LAYERS: set[str] = set()              # target attention layers chosen on the runner side
REF_LAYER: list = [None]                     # a non-truncated attention layer, for the truncation check
SUPPORTS_COMPILE = True
SPLIT_OP = "lls::last_layer_forward"
_LAYERS: dict = {}                           # attention layer name -> decoder layer (the target only)
USE_CUDA_KERNELS = os.environ.get("LLS_CUDA_KERNELS", "1") == "1"   # set to "0" to compare
REUSE_DECODE_METADATA = os.environ.get("LLS_REUSE_DECODE_METADATA", "1") == "1"   # set to "0" to compare
_REUSE = {"target": None, "sibling": None, "pending": False}
_PLACEHOLDER = object()
_LIB = None
_INSTALLED = False


def _layer_number(name: str) -> int:
    m = re.findall(r"layers\.(\d+)\.", name)
    return int(m[-1]) if m else -1


def _is_gemma4(layer) -> bool:
    return hasattr(layer, "pre_feedforward_layernorm")


# ---------------------------------------------------------------------------
# 1. Runner side: the last attention layer receives query-truncated metadata
# ---------------------------------------------------------------------------

def _patch_runner():
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.worker import gpu_model_runner as gmr

    try:
        from vllm.config import get_layers_from_vllm_config
    except ImportError:  # pragma: no cover
        get_layers_from_vllm_config = gmr.get_layers_from_vllm_config

    cls = gmr.GPUModelRunner
    if getattr(cls, "_last_layer_skip_compile_patched", False):
        return
    orig = cls.maybe_add_kv_sharing_layers_to_kv_cache_groups

    def wrapped(self, kv_cache_config):
        orig(self, kv_cache_config)
        if self.cache_config.kv_sharing_fast_prefill:
            attn_layers = list(get_layers_from_vllm_config(self.vllm_config, Attention))
            if attn_layers:
                target = max(attn_layers, key=_layer_number)
                self.kv_sharing_fast_prefill_eligible_layers.add(target)
                TARGET_LAYERS.add(target)
                others = [n for n in attn_layers if n not in self.kv_sharing_fast_prefill_eligible_layers]
                REF_LAYER[0] = max(others, key=_layer_number) if others else None
                print(f"[last_layer_skip] target attention layer: {target} / reference: {REF_LAYER[0]}")

    orig_init_kv = cls.initialize_kv_cache

    def initialize_kv_cache(self, *a, **kw):
        out = orig_init_kv(self, *a, **kw)
        _setup_metadata_reuse(self)        # attention groups are (re)created in initialize_kv_cache
        return out

    orig_build = cls._build_attention_metadata

    def _build_attention_metadata(self, *a, **kw):
        _REUSE["pending"] = False
        attn_metadata, spec_cm = orig_build(self, *a, **kw)
        if _REUSE["pending"]:
            _REUSE["pending"] = False
            for d in (attn_metadata if isinstance(attn_metadata, list) else [attn_metadata]):
                if d.get(_REUSE["target"]) is _PLACEHOLDER:
                    d[_REUSE["target"]] = d[_REUSE["sibling"]]
        return attn_metadata, spec_cm

    cls.maybe_add_kv_sharing_layers_to_kv_cache_groups = wrapped
    cls.initialize_kv_cache = initialize_kv_cache
    cls._build_attention_metadata = _build_attention_metadata
    cls._last_layer_skip_compile_patched = True


# ---------------------------------------------------------------------------
# 1b. Runner side: in decode-only steps, reuse a sibling group's metadata for the last layer
# ---------------------------------------------------------------------------
# The last layer gets its own attention group (a FastPrefill backend class), so its metadata is rebuilt in every
# step, including decode-only steps where it equals the metadata of the other full-attention layers.

def _decode_like(cm):
    """Steps where the fast-prefill metadata equals the normal metadata
    (same conditions as make_kv_sharing_fast_prefill_common_attn_metadata)."""
    return (cm.max_query_len == 1 or getattr(cm, "logits_indices_padded", None) is None
            or getattr(cm, "num_logits_indices", None) is None)


def _no_private_buffers(builder):
    """build() writes no per-builder GPU buffers (FA3 AOT scheduling, DCP, R-SWA, multimodal prefix), so a full
    CUDA graph captured with this builder's metadata stays valid when the Python side uses other metadata."""
    return all(getattr(builder, a, None) is None for a in
               ("scheduler_metadata", "_dcp_context_kv_lens", "persistent_rswa_prefix_lens",
                "mm_prefix_query_ranges_gpu"))


def _setup_metadata_reuse(runner):
    _REUSE.update(target=None, sibling=None, pending=False)
    if not (REUSE_DECODE_METADATA and TARGET_LAYERS):
        return
    target = next(iter(TARGET_LAYERS))
    for groups in runner.attn_groups:
        tg = next((g for g in groups if target in g.layer_names), None)
        if tg is None:
            continue
        reason, sg = None, None
        if len(tg.metadata_builders) != 1:
            reason = "ubatching"
        else:
            tb = tg.get_metadata_builder(0)
            under = type(tb).__mro__[1]          # FastPrefillAttentionBuilder -> the backend's own builder
            sg = next((g for g in groups if g is not tg and len(g.metadata_builders) == 1
                       and type(g.get_metadata_builder(0)) is under), None)
            if sg is None:
                reason = "no other attention group with the same backend in this KV cache group"
            elif sg.kernel_block_size != tg.kernel_block_size:
                reason = "different kernel block size"
            elif not (_no_private_buffers(tb) and _no_private_buffers(sg.get_metadata_builder(0))):
                reason = "the metadata builder keeps per-builder GPU buffers"
        if reason:
            print(f"[last_layer_skip] decode metadata reuse: off ({reason})")
            return
        t_orig = tg.build_metadata

        def t_build(cm, ubatch_idx=0, common_prefix_len=0, _tg=tg, _orig=t_orig, **kw):
            if ubatch_idx == 0 and not kw and _decode_like(cm):
                if _tg.kernel_block_size is not None:   # keep this group's kernel block table (captured) current
                    _tg.map_to_kernel_block_table(cm.block_table_tensor, 0)
                _REUSE["pending"] = True
                STATS["meta_reused"] += 1
                return _PLACEHOLDER
            STATS["meta_built"] += 1
            return _orig(cm, ubatch_idx, common_prefix_len, **kw)

        tg.build_metadata = t_build
        _REUSE.update(target=target, sibling=sg.layer_names[0])
        print(f"[last_layer_skip] decode metadata reuse: on ({target} uses the metadata of "
              f"{sg.layer_names[0]} in decode-only steps)")
        return
    print("[last_layer_skip] decode metadata reuse: off (target layer's attention group not found)")


def _selected_indices(layer_name, num_tokens):
    """If this layer's metadata is truncated in this step, return the token positions to compute."""
    from vllm.forward_context import get_forward_context

    try:
        md_all = get_forward_context().attn_metadata
    except Exception:
        return None
    if not isinstance(md_all, dict):
        return None
    md = md_all.get(layer_name)
    if md is None:
        return None
    lip = getattr(md, "logits_indices_padded", None)
    n_sel = getattr(md, "num_actual_tokens", None)
    if lip is None or n_sel is None:
        return None
    # Real number of tokens in this step (hidden_states may be padded for CUDA graphs)
    n_real = num_tokens
    ref = md_all.get(REF_LAYER[0]) if REF_LAYER[0] else None
    if ref is not None and getattr(ref, "num_actual_tokens", None) is not None:
        n_real = ref.num_actual_tokens
    if n_sel >= n_real:
        return None   # not truncated (pure-decode step, dummy run, CUDA graph capture)
    return lip[:n_sel]


# ---------------------------------------------------------------------------
# 2. Computation for the selected rows (same as vllm_last_layer_skip.py)
# ---------------------------------------------------------------------------

def _project_qkv(attn_mod, qkv, positions):
    if hasattr(attn_mod, "_project_qkv_gate"):  # Qwen3.5 / Qwen3-Next
        return attn_mod._project_qkv_gate(qkv, positions)
    q, k, v = qkv.split([attn_mod.q_size, attn_mod.kv_size, attn_mod.kv_size], dim=-1)
    hd = attn_mod.head_dim
    q = attn_mod.q_norm(q.view(*q.shape[:-1], q.shape[-1] // hd, hd)).view(q.shape)
    k = attn_mod.k_norm(k.view(*k.shape[:-1], k.shape[-1] // hd, hd)).view(k.shape)
    q, k = attn_mod.rotary_emb(positions, q, k)
    return q, k, v, None


def _layer_scale(layer, x, name):
    if not getattr(layer, "layer_scale", False):
        return x
    s = getattr(layer, name).to(x.dtype)
    return x * ((s[0] if x.dim() == 2 else s) + 1)


def _qwen_selected(layer, positions, hidden_states, residual, idx):
    """Qwen3 / Qwen3.5: KV write for all tokens, the rest for the rows in idx. Returns (h_sel, r_sel)."""
    from vllm.model_executor.layers.attention.attention import (
        unified_attention_with_output,
        unified_kv_cache_update,
    )

    attn_mod = layer.self_attn
    attn_layer = attn_mod.attn
    # Note: in eager mode the fused add-RMSNorm updates hidden_states / residual in place; they are not
    # used after this layer (in compile mode the native, out-of-place implementation is used)
    if residual is None:
        residual = hidden_states
        normed = layer.input_layernorm(hidden_states)
    else:
        normed, residual = layer.input_layernorm(hidden_states, residual)

    qkv, _ = attn_mod.qkv_proj(normed)
    q, k, v, gate = _project_qkv(attn_mod, qkv, positions)
    nh, nkv = attn_layer.num_heads, attn_layer.num_kv_heads
    hs, hsv = attn_layer.head_size, attn_layer.head_size_v
    k3 = k.reshape(-1, nkv, hs)
    v3 = v.reshape(-1, nkv, hsv)
    dep = unified_kv_cache_update(k3, v3, attn_layer.layer_name)

    n_sel = idx.shape[0]
    q_sel = q.reshape(-1, nh * hs)[idx].view(-1, nh, hs)
    out = torch.empty((n_sel, nh * hsv), dtype=q.dtype, device=q.device)
    unified_attention_with_output(
        q_sel, k3[idx], v3[idx], out.view(-1, nh, hsv), attn_layer.layer_name,
        kv_cache_dummy_dep=dep,
    )
    if gate is not None:
        out = out * torch.sigmoid(gate.reshape(-1, gate.shape[-1])[idx])
    attn_out, _ = attn_mod.o_proj(out)
    attn_out = _layer_scale(layer, attn_out, "attn_layer_scale")

    h_sel, r_sel = layer.post_attention_layernorm(attn_out, residual[idx])
    h_sel = layer.mlp(h_sel)
    h_sel = _layer_scale(layer, h_sel, "ffn_layer_scale")
    return h_sel, r_sel


def _make_selected_attention(attn_layer, idx):
    """Gemma 4: replacement for Attention.forward (KV write for all tokens, attention for the rows in idx)."""
    from vllm.model_executor.layers.attention.attention import (
        unified_attention_with_output,
        unified_kv_cache_update,
    )

    def forward(query, key, value, output_shape=None, output_dtype=None):
        nh, nkv = attn_layer.num_heads, attn_layer.num_kv_heads
        hs, hsv = attn_layer.head_size, attn_layer.head_size_v
        k3 = key.reshape(-1, nkv, hs)
        v3 = value.reshape(-1, nkv, hsv)
        dep = unified_kv_cache_update(k3, v3, attn_layer.layer_name)
        q_sel = query.reshape(-1, nh * hs)[idx].view(-1, nh, hs)
        out = torch.empty((idx.shape[0], nh * hsv), dtype=output_dtype or query.dtype, device=query.device)
        unified_attention_with_output(
            q_sel, k3[idx], v3[idx], out.view(-1, nh, hsv), attn_layer.layer_name,
            kv_cache_dummy_dep=dep,
        )
        return out

    return forward


def _gemma4_selected(layer, positions, hidden_states, per_layer_input, idx):
    """Gemma 4: Gemma4DecoderLayer.forward with everything after attention for the rows in idx. Returns h_sel."""
    residual = hidden_states
    normed = layer.input_layernorm(residual)

    attn_layer = layer.self_attn.attn
    attn_layer.forward = _make_selected_attention(attn_layer, idx)   # this instance only, temporarily
    try:
        attn_out = layer.self_attn(positions=positions, hidden_states=normed)
    finally:
        del attn_layer.forward

    h = layer.post_attention_layernorm(attn_out)
    h = h + residual[idx]
    res = h

    h = layer.pre_feedforward_layernorm(h)
    h = layer.mlp(h)
    if layer.enable_moe_block:
        h1 = layer.post_feedforward_layernorm_1(h)
        h2 = layer.pre_feedforward_layernorm_2(res)
        router_logits = layer.router(res)
        h2 = layer.experts(h2, router_logits)
        h2 = layer.post_feedforward_layernorm_2(h2)
        h = h1 + h2
    h = layer.post_feedforward_layernorm(h)
    h = h + res

    if per_layer_input is not None and layer.per_layer_input_gate is not None:
        gate = layer.per_layer_input_gate(h)
        gate = torch.nn.functional.gelu(gate, approximate="tanh")
        contrib = layer.per_layer_projection(gate * per_layer_input[idx])
        h = h + layer.post_per_layer_input_norm(contrib)

    return h * layer.layer_scalar


# ---------------------------------------------------------------------------
# 3. The custom op (runs eagerly; a splitting op under torch.compile)
# ---------------------------------------------------------------------------

def _last_layer_forward(
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    per_layer_input: torch.Tensor | None,
    out_h: torch.Tensor,
    out_r: torch.Tensor | None,
    layer_name: str,
) -> None:
    layer = _LAYERS[layer_name]
    with (_cuda_kernels(layer) if getattr(layer, "_lls_cuda_kernels", False) else contextlib.nullcontext()):
        _last_layer_body(layer, positions, hidden_states, residual, per_layer_input, out_h, out_r, layer_name)


def _last_layer_body(layer, positions, hidden_states, residual, per_layer_input, out_h, out_r, layer_name):
    idx = _selected_indices(layer_name, hidden_states.shape[0])
    if idx is None or getattr(layer, "use_attn_reduce_scatter_for_moe", False):
        STATS["orig_calls"] += 1
        kw = dict(positions=positions, hidden_states=hidden_states, residual=residual)
        if _is_gemma4(layer):
            kw["per_layer_input"] = per_layer_input
        h, r = type(layer)._orig_forward(layer, **kw)
        out_h.copy_(h)
        if out_r is not None:
            out_r.copy_(r)
        return
    STATS["fast_calls"] += 1
    if _is_gemma4(layer):
        h_sel, r_sel = _gemma4_selected(layer, positions, hidden_states, per_layer_input, idx), None
    else:
        h_sel, r_sel = _qwen_selected(layer, positions, hidden_states, residual, idx)
    out_h.zero_()          # the other rows are not used for logits
    out_h[idx] = h_sel
    if out_r is not None:
        out_r.zero_()
        out_r[idx] = r_sel


def _last_layer_forward_fake(positions, hidden_states, residual, per_layer_input, out_h, out_r,
                             layer_name) -> None:
    return None


def _register_op():
    global _LIB
    if _LIB is not None:
        return
    from torch.library import Library
    from vllm.utils.torch_utils import direct_register_custom_op

    _LIB = Library("lls", "FRAGMENT")   # keep a reference: the op lives as long as the library object
    direct_register_custom_op(
        op_name="last_layer_forward",
        op_func=_last_layer_forward,
        mutates_args=["out_h", "out_r"],
        fake_impl=_last_layer_forward_fake,
        target_lib=_LIB,
    )


def _cuda_kernel_modules(layer):
    """Modules of the last layer with a vLLM CUDA kernel (RMSNorm, activations). Some are shared with other layers
    (the activation registry returns one instance per activation), so they are switched only while the op runs
    (_cuda_kernels below), never permanently. RoPE is left alone: get_rope() shares one module across layers, and
    its forward_cuda converts the shared cos/sin cache to the activation dtype in place."""
    from vllm.model_executor.custom_op import CustomOp
    from vllm.model_executor.layers import activation as act
    from vllm.model_executor.layers.layernorm import RMSNorm

    return [m for m in layer.modules()
            if isinstance(m, CustomOp) and (isinstance(m, RMSNorm) or type(m).__module__ == act.__name__)
            and type(m).forward_cuda is not CustomOp.forward_cuda]


@contextlib.contextmanager
def _cuda_kernels(layer):
    """While the op runs: vLLM CUDA kernels for the last layer's RMSNorm and activations (as in eager mode).
    RMSNorm dispatches through vllm.ir ops, so its priority is set too (falls back to native if unsupported,
    e.g. GemmaRMSNorm with a float32 weight)."""
    from vllm import ir

    mods = getattr(layer, "_lls_cuda_mods", [])
    saved = [m._forward_method for m in mods]
    with contextlib.ExitStack() as stack:
        for op in (ir.ops.rms_norm, ir.ops.fused_add_rms_norm):
            if "vllm_c" in op.supported_providers():
                stack.enter_context(op.set_priority(["vllm_c", "native"]))
        try:
            for m in mods:
                m._forward_method = m.forward_cuda
            yield
        finally:
            for m, f in zip(mods, saved):
                m._forward_method = f


def _call_op(layer, positions, hidden_states, residual, per_layer_input, with_residual):
    # Allocated before the op (inside the preceding compiled piece / CUDA graph), so the addresses are fixed
    out_h = torch.empty_like(hidden_states)
    out_r = torch.empty_like(hidden_states) if with_residual else None
    torch.ops.lls.last_layer_forward(positions, hidden_states, residual, per_layer_input,
                                     out_h, out_r, layer._lls_name)
    return out_h, out_r


# ---------------------------------------------------------------------------
# 4. Model side: mark the last layer at construction, replace forward
# ---------------------------------------------------------------------------

def _mark_target(layer):
    layer._lls_target = False
    sa = getattr(layer, "self_attn", None)
    attn = getattr(sa, "attn", None)
    if attn is None or getattr(sa, "is_kv_shared_layer", False):
        return
    from vllm.config import CompilationMode, get_current_vllm_config

    cfg = get_current_vllm_config()
    name = attn.layer_name
    if _layer_number(name) != cfg.model_config.hf_text_config.num_hidden_layers - 1:
        return
    layer._lls_target = True
    layer._lls_name = name
    _LAYERS[name] = layer
    cc = cfg.compilation_config
    compiled = cc.mode == CompilationMode.VLLM_COMPILE
    layer._lls_cuda_kernels = compiled and USE_CUDA_KERNELS
    layer._lls_cuda_mods = _cuda_kernel_modules(layer) if layer._lls_cuda_kernels else []
    if layer._lls_cuda_kernels:
        names = sorted({type(m).__name__ for m in layer._lls_cuda_mods})
        print(f"[last_layer_skip] CUDA kernels while the op runs: {names} + RMSNorm priority vllm_c (RoPE: native)")
    # Same approach as vllm/model_executor/models/bailing_moe_v3.py: append to the default splitting ops
    if (compiled and cc.splitting_ops is not None
            and SPLIT_OP not in cc.splitting_ops):
        cc.splitting_ops.append(SPLIT_OP)


def _no_extra(kwargs):
    if kwargs:
        raise NotImplementedError(f"last_layer_skip: unexpected arguments to the last layer: {sorted(kwargs)}")


def _make_forward(orig, style):
    # Explicit signatures per model family (no inspect.signature, so that torch.compile can trace it)
    if style == "qwen35":      # Qwen3NextDecoderLayer.forward(hidden_states, residual, positions, **kwargs)
        def forward(self, hidden_states, residual, positions, **kwargs):
            if not getattr(self, "_lls_target", False):
                return orig(self, hidden_states=hidden_states, residual=residual, positions=positions, **kwargs)
            _no_extra(kwargs)
            return _call_op(self, positions, hidden_states, residual, None, True)
    elif style == "qwen3":     # Qwen3DecoderLayer.forward(positions, hidden_states, residual)
        def forward(self, positions, hidden_states, residual):
            if not getattr(self, "_lls_target", False):
                return orig(self, positions, hidden_states, residual)
            return _call_op(self, positions, hidden_states, residual, None, True)
    else:                      # Gemma4DecoderLayer.forward(positions, hidden_states, residual, per_layer_input, **kw)
        def forward(self, positions, hidden_states, residual, per_layer_input=None, **kwargs):
            if not getattr(self, "_lls_target", False):
                return orig(self, positions, hidden_states, residual, per_layer_input=per_layer_input, **kwargs)
            _no_extra(kwargs)
            h, _ = _call_op(self, positions, hidden_states, residual, per_layer_input, False)
            return h, None
    return forward


def _patch_layers():
    targets = []
    for mod, name, style in [("qwen3_5", "Qwen3_5DecoderLayer", "qwen35"),
                             ("qwen3", "Qwen3DecoderLayer", "qwen3"),
                             ("gemma4", "Gemma4DecoderLayer", "gemma4")]:
        try:
            m = __import__(f"vllm.model_executor.models.{mod}", fromlist=[name])
            targets.append((getattr(m, name), style))
        except (ImportError, AttributeError):
            pass
    for cls, style in targets:
        if getattr(cls, "_last_layer_skip_patched", False):
            raise RuntimeError(f"{cls.__name__} is already patched (do not use both patch modules in one process)")
        orig_init = cls.__init__

        def __init__(self, *args, _orig_init=orig_init, **kwargs):
            _orig_init(self, *args, **kwargs)
            _mark_target(self)

        cls.__init__ = __init__
        cls._orig_forward = cls.forward
        cls.forward = _make_forward(cls.forward, style)
        cls._last_layer_skip_patched = True


def install():
    """Call before creating the LLM."""
    global _INSTALLED
    if _INSTALLED:
        return
    os.environ.setdefault("VLLM_DISABLE_COMPILE_CACHE", "1")
    _register_op()
    _patch_runner()
    _patch_layers()
    _INSTALLED = True


def check_installed(llm):
    """Check that the last layer is the target and that the settings are supported."""
    from vllm.config import CompilationMode, CUDAGraphMode

    vc = llm.llm_engine.vllm_config
    if getattr(vc, "use_v2_model_runner", False):
        raise RuntimeError("Running on the V2 model runner. Set os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '0' "
                           "before creating the LLM")
    state = {}
    llm.apply_model(lambda m: state.setdefault("model", m))
    layers = None
    for name, mod in state["model"].named_modules():
        if isinstance(mod, torch.nn.ModuleList) and name.endswith("layers") and len(mod) > 1 \
                and type(mod[0]).__name__.endswith("DecoderLayer"):
            if layers is None or len(mod) > len(layers):
                layers = mod
    last = layers[-1]
    if not hasattr(last, "self_attn"):
        raise RuntimeError("The last layer is not a full-attention layer, so this patch cannot be used")
    if getattr(last.self_attn, "is_kv_shared_layer", False):
        raise RuntimeError("The last layer is a KV-shared layer (Gemma 4 E2B, E4B, etc.); not needed")
    attn_layer = last.self_attn.attn
    backend = attn_layer.get_attn_backend()
    if getattr(backend, "forward_includes_kv_cache_update", False):
        raise RuntimeError(f"{backend.__name__} is not supported: its KV-cache write and attention are fused")
    if getattr(attn_layer, "query_quant", None) is not None:
        raise RuntimeError("Query quantization is not supported")
    if not getattr(last, "_lls_target", False):
        raise RuntimeError(f"{type(last).__name__} was not marked as the target (install() must be called "
                           "before creating the LLM)")
    if attn_layer.layer_name not in TARGET_LAYERS:
        raise RuntimeError(f"The target layers chosen by the runner {sorted(TARGET_LAYERS)} do not match "
                           f"the model's last layer {attn_layer.layer_name}")
    cc = vc.compilation_config
    compiled = cc.mode == CompilationMode.VLLM_COMPILE
    if compiled and SPLIT_OP not in (cc.splitting_ops or []):
        raise RuntimeError(f"{SPLIT_OP} is not in splitting_ops {cc.splitting_ops} (if you set splitting_ops "
                           "yourself, add it)")
    mode = cc.cudagraph_mode
    if mode is not None and mode != CUDAGraphMode.NONE and mode.mixed_mode() == CUDAGraphMode.FULL:
        raise RuntimeError(f"cudagraph_mode={mode.name} is not supported (full graphs for prefill steps); "
                           "use FULL_AND_PIECEWISE, PIECEWISE or FULL_DECODE_ONLY")
    print(f"[last_layer_skip] last layer: {attn_layer.layer_name} / backend: {backend.__name__} / V1 runner / "
          f"compile: {'yes' if compiled else 'no'} / cudagraph_mode: {mode.name if mode is not None else '-'} / "
          f"compile cache disabled: {os.environ.get('VLLM_DISABLE_COMPILE_CACHE')} / "
          f"cuda kernels: {'yes' if getattr(last, '_lls_cuda_kernels', False) else 'no'} / "
          f"decode metadata reuse: {'yes' if _REUSE['target'] else 'no'}")
    return attn_layer.layer_name
