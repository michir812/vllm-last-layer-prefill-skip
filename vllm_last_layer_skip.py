"""
"Last-layer skip" patch for vLLM 0.33.0 (prefill, variant A)
Supported models: Qwen3 / Qwen3.5 (Qwen3-Next) / Gemma 4 (12B, 26B A4B, 31B;
E2B and E4B, which have KV-shared layers, are not supported)

In the last layer (a full-attention layer), this patch computes
  - input_layernorm, qkv_proj, q/k norm, RoPE and the KV-cache write ... for all tokens (variant A)
  - attention, output gate, o_proj, post_attention_layernorm and MLP ... only for the last token of each request
The computed rows are written back into a full-size output (the other rows are zero; they are not used for logits).

How it works:
  1. With vLLM's kv_sharing_fast_prefill enabled, the token positions whose logits are computed in each step
     (= the last token of each request) reach the model through the attention metadata.
  2. The last layer is added to the set of layers that receive query-truncated metadata, which normally
     contains only KV-shared layers (by wrapping GPUModelRunner.maybe_add_kv_sharing_layers_to_kv_cache_groups).
  3. The decoder layer's forward is replaced. Only when its own metadata is truncated (= a step that contains
     prefill, for the last layer) does it compute as above. Otherwise (other layers, decode-only steps,
     dummy runs at startup) it calls the original forward.
     - Qwen: the q/k/v projection through the post-attention part is re-implemented in this file.
     - Gemma 4: the attention module's (Gemma4Attention) forward is called with the original code, and only
       the call to vLLM's Attention layer inside it is replaced with "write K/V for all tokens, compute
       attention only for the last tokens". K/V sharing (k_eq_v), v_norm, per-layer RoPE differences, etc.
       are handled by the original code as is.
  Note: with kv_sharing_fast_prefill enabled, the Gemma 4 model runs through its KV-sharing path
     (fast_prefill_forward). In models without KV-shared layers, such as 12B, all layers are computed in the
     first half of that path and the second half is empty.

Usage (call before creating the LLM; the engine must run in the same process):
    import os; os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"   # use the V1 model runner (see Limitations)
    import vllm_last_layer_skip as P
    P.install()
    llm = LLM(model=..., kv_sharing_fast_prefill=True, enforce_eager=True, ...)
    P.check_installed(llm)   # check that the patch applies to the last layer

Limitations:
  - Requires the V1 model runner (VLLM_USE_V2_MODEL_RUNNER=0). The default V2 runner in vLLM 0.33.0 does not
    pass the last-token positions through the attention metadata for hybrid models such as Qwen3.5.
  - Requires enforce_eager=True (torch.compile / CUDA Graph are not supported).
  - The attention backend must allow the KV-cache write and the attention computation to be called
    separately (e.g. FlashAttention).
  - Not compatible with prompt_logprobs (logprobs for all prompt tokens) or speculative decoding such as EAGLE.
"""

import inspect
import re

import torch

STATS = {"fast_calls": 0, "orig_calls": 0}   # number of calls of the target layer (the last layer)
TARGET_LAYERS: set[str] = set()              # names of the target attention layers (decided on the runner side)
_INSTALLED = False


# ---------------------------------------------------------------------------
# 1. Runner side: make the last attention layer receive "query-truncated metadata"
# ---------------------------------------------------------------------------

def _layer_number(name: str) -> int:
    m = re.findall(r"layers\.(\d+)\.", name)
    return int(m[-1]) if m else -1


def _patch_runner():
    from vllm.model_executor.layers.attention import Attention  # same import path as the runner
    from vllm.v1.worker import gpu_model_runner as gmr

    try:
        from vllm.config import get_layers_from_vllm_config
    except ImportError:  # pragma: no cover
        get_layers_from_vllm_config = gmr.get_layers_from_vllm_config

    cls = gmr.GPUModelRunner
    if getattr(cls, "_last_layer_skip_patched", False):
        return
    orig = cls.maybe_add_kv_sharing_layers_to_kv_cache_groups

    def wrapped(self, kv_cache_config):
        orig(self, kv_cache_config)
        if self.cache_config.kv_sharing_fast_prefill:
            attn_layers = list(get_layers_from_vllm_config(self.vllm_config, Attention))
            if attn_layers:
                # The last attention layer (in Qwen3.5, Gated DeltaNet layers are not Attention instances,
                # so they are not included). Instead of relying on registration order, pick the one with
                # the largest "layers.<number>." in its name
                target = max(attn_layers, key=_layer_number)
                self.kv_sharing_fast_prefill_eligible_layers.add(target)
                TARGET_LAYERS.add(target)
                print(f"[last_layer_skip] target attention layer: {target}")

    cls.maybe_add_kv_sharing_layers_to_kv_cache_groups = wrapped
    cls._last_layer_skip_patched = True


# ---------------------------------------------------------------------------
# 2. Model side: replace the decoder layer's forward
# ---------------------------------------------------------------------------

def _project_qkv(attn_mod, qkv, positions):
    """Return q, k, v for all tokens (after RoPE) and the output gate (None if absent)."""
    if hasattr(attn_mod, "_project_qkv_gate"):  # Qwen3.5 / Qwen3-Next (with output gate)
        return attn_mod._project_qkv_gate(qkv, positions)
    # Qwen3 (same as Qwen3Attention.forward in vllm/model_executor/models/qwen3.py)
    q, k, v = qkv.split([attn_mod.q_size, attn_mod.kv_size, attn_mod.kv_size], dim=-1)
    hd = attn_mod.head_dim
    q = attn_mod.q_norm(q.view(*q.shape[:-1], q.shape[-1] // hd, hd)).view(q.shape)
    k = attn_mod.k_norm(k.view(*k.shape[:-1], k.shape[-1] // hd, hd)).view(k.shape)
    q, k = attn_mod.rotary_emb(positions, q, k)
    return q, k, v, None


def _selected_indices(attn_layer, num_tokens):
    """If this layer's metadata is truncated in this step, return the token positions to compute."""
    from vllm.forward_context import get_forward_context

    try:
        md_all = get_forward_context().attn_metadata
    except Exception:
        return None
    if not isinstance(md_all, dict):
        return None
    md = md_all.get(attn_layer.layer_name)
    if md is None:
        return None
    lip = getattr(md, "logits_indices_padded", None)
    n_sel = getattr(md, "num_actual_tokens", None)
    if lip is None or n_sel is None or n_sel >= num_tokens:
        # In decode-only steps etc., the metadata is not truncated -> original forward
        return None
    return lip[:n_sel]


def _layer_scale(layer, x, name):
    if not getattr(layer, "layer_scale", False):
        return x
    s = getattr(layer, name).to(x.dtype)
    return x * ((s[0] if x.dim() == 2 else s) + 1)


# ---------------------------------------------------------------------------
# For Gemma 4
# ---------------------------------------------------------------------------

def _make_selected_attention(attn_layer, idx):
    """Replacement for the forward of vLLM's Attention layer. Writes K/V for all tokens to the cache,
    computes attention only for the rows in idx (the last tokens), and returns an output with that many rows.
    (Same steps as Attention.forward in vllm/model_executor/layers/attention/attention.py)"""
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


def _gemma4_forward_selected(layer, positions, hidden_states, per_layer_input, idx, extra):
    """A version of Gemma4DecoderLayer.forward (vllm/model_executor/models/gemma4.py) that computes
    everything after attention only for the rows in idx. Returns (hidden_states, None), like the original."""
    residual = hidden_states
    normed = layer.input_layernorm(residual)

    attn_layer = layer.self_attn.attn
    attn_layer.forward = _make_selected_attention(attn_layer, idx)   # temporarily replaced on this instance only
    try:
        attn_out = layer.self_attn(positions=positions, hidden_states=normed, **extra)   # (rows = number of last tokens)
    finally:
        del attn_layer.forward

    h = layer.post_attention_layernorm(attn_out)
    h = h + residual[idx]
    res = h

    h = layer.pre_feedforward_layernorm(h)
    h = layer.mlp(h)
    if layer.enable_moe_block:   # 26B A4B etc.: MoE in parallel with the MLP
        h1 = layer.post_feedforward_layernorm_1(h)
        h2 = layer.pre_feedforward_layernorm_2(res)
        router_logits = layer.router(res)
        h2 = layer.experts(h2, router_logits)
        h2 = layer.post_feedforward_layernorm_2(h2)
        h = h1 + h2
    h = layer.post_feedforward_layernorm(h)
    h = h + res

    if per_layer_input is not None and layer.per_layer_input_gate is not None:   # PLE (E2B and E4B only)
        gate = layer.per_layer_input_gate(h)
        gate = torch.nn.functional.gelu(gate, approximate="tanh")
        contrib = layer.per_layer_projection(gate * per_layer_input[idx])
        h = h + layer.post_per_layer_input_norm(contrib)

    h = h * layer.layer_scalar

    out = torch.zeros_like(residual)   # the other rows are not used for logits
    out[idx] = h
    return out, None


def _make_patched_forward(orig_forward):
    sig = inspect.signature(orig_forward)

    def _is_target(layer):
        """Decide whether this layer is the target (the last layer) and cache the answer on the layer.
        The target layer name is decided when the KV cache is initialized, so before that
        (e.g. memory profiling at startup) the decision is deferred."""
        t = layer.__dict__.get("_lls_target")
        if t is not None:
            return t
        if not TARGET_LAYERS:
            return False
        t = hasattr(layer, "self_attn") and layer.self_attn.attn.layer_name in TARGET_LAYERS
        layer.__dict__["_lls_target"] = t
        return t

    def forward(self, *args, **kwargs):
        # Non-target layers (all but the last layer, Gated DeltaNet layers) go to the original forward with no extra work
        if not _is_target(self):
            return orig_forward(self, *args, **kwargs)
        if hasattr(self, "pre_feedforward_layernorm"):   # Gemma 4
            return _gemma4_dispatch(self, args, kwargs)
        if not args and "hidden_states" in kwargs and "positions" in kwargs:   # vLLM normally calls with keywords
            hidden_states = kwargs["hidden_states"]
            residual = kwargs.get("residual")
            positions = kwargs["positions"]
        else:
            ba = sig.bind(self, *args, **kwargs)
            ba.apply_defaults()
            hidden_states = ba.arguments["hidden_states"]
            residual = ba.arguments["residual"]
            positions = ba.arguments["positions"]

        attn_mod = self.self_attn
        attn_layer = attn_mod.attn
        idx = _selected_indices(attn_layer, hidden_states.shape[0])
        if idx is None or getattr(self, "use_attn_reduce_scatter_for_moe", False):
            STATS["orig_calls"] += 1
            return orig_forward(self, *args, **kwargs)
        STATS["fast_calls"] += 1

        from vllm.model_executor.layers.attention.attention import (
            unified_attention_with_output,
            unified_kv_cache_update,
        )

        # --- Input RMSNorm (all tokens, to produce K and V) ---
        if residual is None:
            residual = hidden_states
            normed = self.input_layernorm(hidden_states)
        else:
            normed, residual = self.input_layernorm(hidden_states, residual)

        # --- q, k, v (all tokens, variant A) and KV-cache write (all tokens) ---
        qkv, _ = attn_mod.qkv_proj(normed)
        q, k, v, gate = _project_qkv(attn_mod, qkv, positions)
        nh, nkv = attn_layer.num_heads, attn_layer.num_kv_heads
        hs, hsv = attn_layer.head_size, attn_layer.head_size_v
        k3 = k.reshape(-1, nkv, hs)
        v3 = v.reshape(-1, nkv, hsv)
        dep = unified_kv_cache_update(k3, v3, attn_layer.layer_name)

        # --- Attention (last tokens only; K and V are read from the KV cache) ---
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
        attn_out = _layer_scale(self, attn_out, "attn_layer_scale")

        # --- Residual and MLP (last tokens only) ---
        h_sel, r_sel = self.post_attention_layernorm(attn_out, residual[idx])
        h_sel = self.mlp(h_sel)
        h_sel = _layer_scale(self, h_sel, "ffn_layer_scale")

        # --- Write back into full-size tensors (the other rows are not used for logits) ---
        out_h = torch.zeros_like(residual)
        out_r = torch.zeros_like(residual)
        out_h[idx] = h_sel
        out_r[idx] = r_sel
        return out_h, out_r

    def _gemma4_dispatch(self, args, kwargs):
        if getattr(self.self_attn, "is_kv_shared_layer", False):
            # KV-shared layers (E2B, E4B) are already reduced to the last tokens by vLLM's own mechanism
            return orig_forward(self, *args, **kwargs)
        ba = sig.bind(self, *args, **kwargs)
        ba.apply_defaults()
        hidden_states = ba.arguments["hidden_states"]
        idx = _selected_indices(self.self_attn.attn, hidden_states.shape[0])
        if idx is None:
            STATS["orig_calls"] += 1
            return orig_forward(self, *args, **kwargs)
        STATS["fast_calls"] += 1
        extra = dict(ba.arguments.get("kwargs", {}))
        return _gemma4_forward_selected(self, ba.arguments["positions"], hidden_states,
                                        ba.arguments.get("per_layer_input"), idx, extra)

    return forward


def _patch_layers():
    targets = []
    try:
        from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer
        targets.append(Qwen3_5DecoderLayer)
    except ImportError:
        pass
    try:
        from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer
        targets.append(Qwen3DecoderLayer)
    except ImportError:
        pass
    try:
        from vllm.model_executor.models.gemma4 import Gemma4DecoderLayer
        targets.append(Gemma4DecoderLayer)
    except ImportError:
        pass
    for cls in targets:
        if getattr(cls, "_last_layer_skip_patched", False):
            continue
        cls._orig_forward = cls.forward
        cls.forward = _make_patched_forward(cls.forward)
        cls._last_layer_skip_patched = True


def install():
    """Call before creating the LLM."""
    global _INSTALLED
    if _INSTALLED:
        return
    _patch_runner()
    _patch_layers()
    _INSTALLED = True


def check_installed(llm):
    """Check and print whether the last layer is the target and whether the backend is supported."""
    if getattr(llm.llm_engine.vllm_config, "use_v2_model_runner", False):
        raise RuntimeError(
            "Running on the V2 model runner. Set "
            "os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '0' before creating the LLM")
    state = {}
    llm.apply_model(lambda m: state.setdefault("model", m))
    model = state["model"]
    layers = None
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and name.endswith("layers") and len(mod) > 1 \
                and type(mod[0]).__name__.endswith("DecoderLayer"):
            if layers is None or len(mod) > len(layers):
                layers = mod
    last = layers[-1]
    if not hasattr(last, "self_attn"):
        raise RuntimeError("The last layer is not a full-attention layer, so this patch cannot be used")
    if getattr(last.self_attn, "is_kv_shared_layer", False):
        raise RuntimeError("The last layer is a KV-shared layer (Gemma 4 E2B, E4B, etc.). For this model, vLLM's "
                           "kv_sharing_fast_prefill alone already skips the KV-shared layers including the last one, "
                           "so this patch is not needed")
    attn_layer = last.self_attn.attn
    backend = attn_layer.get_attn_backend()
    if getattr(backend, "forward_includes_kv_cache_update", False):
        raise RuntimeError(f"{backend.__name__} is not supported: its KV-cache write and attention are fused")
    if getattr(attn_layer, "query_quant", None) is not None:
        raise RuntimeError("Query quantization is not supported")
    if not type(last)._last_layer_skip_patched:
        raise RuntimeError(f"{type(last).__name__} is not a patch target")
    if attn_layer.layer_name not in TARGET_LAYERS:
        raise RuntimeError(f"The target layers chosen by the runner {sorted(TARGET_LAYERS)} do not match "
                           f"the model's last layer {attn_layer.layer_name}")
    print(f"[last_layer_skip] last layer: {attn_layer.layer_name} / backend: {backend.__name__} / V1 runner")
    return attn_layer.layer_name
