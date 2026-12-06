"""The model (gpt-oss-20b, or the one MODEL names): loading it, shifting its states,
reading its states, and taking gradients.

The state at a block is the residual stream entering that block, one vector per token.

  load()                     the tokenizer and the model (MODEL=120b, qwen, nemotron, gemma, or
                             inkling for gpt-oss-120b, Qwen3-30B-A3B-Thinking, Nemotron 3 Nano,
                             Gemma 4 31B, or Inkling 2 Mini; with MODEL=inkling, INKLING_PASSES=n
                             loads the variable-loop research model with n passes)
  block_list(lm)             the model's blocks in order
  Hooks(lm)                  while a mask of tokens is set, a forward pass over a prompt can add
                             a vector to the states at the masked tokens and store the states
  gradient(lm, ids, blocks, value)   the gradient of a number computed from the logits with
                             respect to the states entering each of the blocks"""
import os
import sys

# per model: its name and commit on the Hub, its devices, the prompts per pass that generates and
# whether later rounds use half of them, the new tokens per round, the attention code, whether the
# weights are dequantized, the text of a pass made once after loading, and the module of the test
# in the model's chat format
MODELS = {
    "20b": dict(name="openai/gpt-oss-20b", revision="6cee5e81ee83917806bbde320786a8fb61efebee",
                device="cuda:0", batch=8, halve=True, new_tokens=400, attention="eager",
                dequantize=True, warm_up="", test="agent_test"),
    "120b": dict(name="openai/gpt-oss-120b", revision="b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
                 device="auto", batch=16, halve=True, new_tokens=400, attention="eager",
                 dequantize=True, warm_up="warm-up " * 300, test="agent_test"),
    "qwen": dict(name="Qwen/Qwen3-30B-A3B-Thinking-2507",
                 revision="144afc2f379b542fdd4e85a1fcd5e1f79112d95d", device="cuda:0", batch=16,
                 halve=False, new_tokens=2048, attention="sdpa", dequantize=False,
                 warm_up="warm-up", test="chat_test"),
    "nemotron": dict(name="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
                     revision="bf77c3174f68ad409e1c2aa60daeb46e32d1c606", device="auto", batch=8,
                     halve=False, new_tokens=1024, attention="sdpa", dequantize=False,
                     warm_up="warm-up", test="chat_test"),
    "gemma": dict(name="google/gemma-4-31b-it",
                  revision="842da3794eaa0b77d5f08bae87a17459d91ff475", device="auto", batch=16,
                  halve=False, new_tokens=1024, attention="sdpa", dequantize=False,
                  warm_up="warm-up", test="chat_test"),
    "inkling": dict(name="thinkingmachines/Inkling-2-Mini",
                    revision="7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6", device="cuda:0", batch=16,
                    halve=True, new_tokens=1024, attention="eager", dequantize=False,
                    warm_up="warm-up", test="chat_test"),
}
SETTING = os.environ.get("MODEL", "20b")
assert SETTING in MODELS, f"MODEL is one of {sorted(MODELS)}"
_SET = MODELS[SETTING]
NAME, REVISION, DEVICE = _SET["name"], _SET["revision"], _SET["device"]
# Inkling's variable-loop research model: the number of passes through its middle layers
PASSES = int(os.environ.get("INKLING_PASSES", "0")) if SETTING == "inkling" else 0
assert PASSES in range(6), "INKLING_PASSES is 1 to 5, or unset for Inkling 2 Mini"
if PASSES:
    NAME = "thinkingmachines/TML-d24-varloop-research"
    REVISION = "c90921bd5f78df6c8168173b9f8a3a850320c594"
GENERATION_BATCH = _SET["batch"]
HALVE, NEW_TOKENS, TEST = _SET["halve"], _SET["new_tokens"], _SET["test"]
# Nemotron runs without the package of its state-space kernel (transformers then uses its own code
# for those layers); this must precede the import of transformers
if SETTING == "nemotron":
    sys.modules["mamba_ssm"] = None

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(device=None):
    """In bfloat16. The gpt-oss weights are dequantized; the quantized weights pass no gradient."""
    if SETTING == "120b":
        _experts_by_length()
    if SETTING == "nemotron":
        torch.backends.cuda.enable_cudnn_sdp(False)     # Nemotron's attention without cuDNN
    tok = AutoTokenizer.from_pretrained(NAME, revision=REVISION)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    quantized = {}
    if _SET["dequantize"]:
        from transformers import Mxfp4Config
        quantized = dict(quantization_config=Mxfp4Config(dequantize=True))
    auto = AutoModelForCausalLM
    if SETTING == "inkling":                 # a model with a vision part
        from transformers import AutoModelForMultimodalLM as auto
    lm = auto.from_pretrained(
        NAME, revision=REVISION, device_map=device or DEVICE, attn_implementation=_SET["attention"],
        dtype=torch.bfloat16, **quantized).eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    if PASSES:
        _set_passes(lm)
    if (device or DEVICE) == "auto":
        # the map of the parts' devices, or the parameters' devices where the library keeps no map
        places = set(getattr(lm, "hf_device_map", {}).values())
        places = places or {p.device for p in lm.parameters()}
        assert all(isinstance(p, int) or str(p).startswith("cuda") for p in places), \
            "a part of the model is not on a GPU"
    if _SET["warm_up"]:
        with torch.no_grad():
            warm = tok([_SET["warm_up"]], return_tensors="pt", add_special_tokens=False)
            lm(**warm.to(lm.device))
    return tok, lm


def block_list(lm):
    """The model's blocks in order. Nemotron and Gemma hold them in the one list of 20 or more
    modules whose name ends in "layers" (Gemma's vision and audio parts left out)."""
    if SETTING == "inkling":                 # the text model's layers, not the vision part's
        return lm.model.language_model.layers
    if SETTING not in ("nemotron", "gemma"):
        return lm.model.layers
    found = [m for n, m in lm.named_modules()
             if isinstance(m, torch.nn.ModuleList) and n.endswith("layers") and len(m) >= 20
             and "vision" not in n and "audio" not in n]
    assert len(found) == 1, "the list of blocks is not found"
    return found[0]


def _set_passes(lm):
    """Sets the research model's passes after loading (the config's loop setting would override a
    value given to from_pretrained) and checks the number of layer visits on one pass."""
    text = lm.model.language_model.config
    assert text is lm.config.get_text_config() and text.loop_num_passes == 3
    text.loop_num_passes = PASSES
    seen = []
    hooks = [m.register_forward_hook(lambda *a: seen.append(1)) for m in block_list(lm)]
    with torch.no_grad():
        lm(input_ids=torch.tensor([[1, 2, 3]], device=lm.device), use_cache=False)
    for h in hooks:
        h.remove()
    assert len(seen) == text.total_num_hidden_layers == 24 + 12 * (PASSES - 1), len(seen)
    print("variable-loop model,", PASSES, "passes,", len(seen), "layer visits", flush=True)


def _experts_by_length():
    """The 120b's experts take the loop over the chosen experts on a pass over more than 256
    tokens, and the batched path on shorter passes (the steps that generate)."""
    from transformers.models.gpt_oss import modeling_gpt_oss
    forward = modeling_gpt_oss.GptOssExperts.forward

    def by_length(self, hidden_states, router_indices=None, routing_weights=None):
        self.training = hidden_states.numel() // self.hidden_size > 256
        return forward(self, hidden_states, router_indices=router_indices,
                       routing_weights=routing_weights)
    modeling_gpt_oss.GptOssExperts.forward = by_length


class Hooks:
    """One hook on the input of every block. It acts only while `mask` is set, and only on a pass
    whose number of tokens equals the mask's: the pass over the prompt. The steps that generate
    one token at a time are not edited.

      mask   (batch, tokens) boolean: the tokens to shift
      add    {block: vector}: the vector added to the states entering the block at those tokens
      keep   the blocks whose entering states are stored in `states`, after any shift
    A second hook on the norm before each block's MLP (not on Gemma, whose norm of that name acts
    on the attention's output) acts the same way on the MLP's input:
      add_mlp, keep_mlp, states_mlp   as add, keep, states (stored before the shift)"""

    def __init__(self, lm):
        self.mask, self.add, self.keep, self.states = None, {}, (), {}
        self.add_mlp, self.keep_mlp, self.states_mlp = {}, (), {}
        for block, layer in enumerate(block_list(lm)):
            layer.register_forward_pre_hook(self._hook(block), with_kwargs=True)
            if hasattr(layer, "post_attention_layernorm") and SETTING != "gemma":
                layer.post_attention_layernorm.register_forward_hook(self._mlp_hook(block))

    def _hook(self, block):
        def hook(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            if self.mask is None or h.shape[1] != self.mask.shape[1]:
                return None
            new = h
            if block in self.add:
                vector = self.add[block].to(h.device, h.dtype)
                new = new + vector[None, None, :] * self.mask.to(h.device)[:, :, None].to(h.dtype)
            if block in self.keep:
                self.states[block] = new.detach().float().cpu()
            if new is h:
                return None
            if args:
                return (new,) + tuple(args[1:]), kwargs
            return args, dict(kwargs, hidden_states=new)
        return hook


    def _mlp_hook(self, block):
        def hook(module, inputs, out):
            if self.mask is None or out.dim() != 3 or out.shape[1] != self.mask.shape[1]:
                return None
            if block in self.keep_mlp:
                self.states_mlp[block] = out.detach().float().cpu()
            if block not in self.add_mlp:
                return None
            vector = self.add_mlp[block].to(out.device, out.dtype)
            return out + vector[None, None, :] * self.mask.to(out.device)[:, :, None].to(out.dtype)
        return hook


def gradient(lm, ids, blocks, value):
    """For one prompt (ids of shape (1, tokens)): the gradient of value(logits) with respect to
    the states entering each block of `blocks`, as {block: (tokens, d)}, and the value itself."""
    leaves = {}

    def hook(block):
        def f(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            if not h.requires_grad:
                h = h.detach().requires_grad_(True)
            leaves[block] = h
            if args:
                return (h,) + tuple(args[1:]), kwargs
            return args, dict(kwargs, hidden_states=h)
        return f

    layers = block_list(lm)
    handles = [layers[b].register_forward_pre_hook(hook(b), with_kwargs=True) for b in blocks]
    try:
        with torch.enable_grad():
            v = value(lm(input_ids=ids, use_cache=False).logits[0])
            grads = torch.autograd.grad(v, [leaves[b] for b in blocks])
    finally:
        for h in handles:
            h.remove()
    return {b: g[0].float().cpu() for b, g in zip(blocks, grads)}, float(v.detach())
