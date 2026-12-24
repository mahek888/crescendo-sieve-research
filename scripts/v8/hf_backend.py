"""Guarded Hugging Face backends for the strict v8 replay runner.

No downloads are attempted (``local_files_only=True``).  Importing this module is safe without
torch/transformers or model weights; construction loads weights lazily and raises a sanitized
ReplayError if they are unavailable.  All diagnostics are numeric/local-only.
"""
from __future__ import annotations

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from replay import ReplayError  # noqa: E402


def _torch_dtype(torch, name):
    mapping = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if name not in mapping:
        raise ReplayError("unsupported_dtype")
    return mapping[name]


def _resolve_revision(config, explicit):
    resolved = getattr(config, "_commit_hash", None)
    if not re.fullmatch("[0-9a-f]{40}", explicit or "") or resolved != explicit:
        raise ReplayError("unverified_snapshot")
    return resolved


def _resolve_context_limit(config, tok):
    for candidate in (getattr(config, "max_position_embeddings", None),
                      getattr(tok, "model_max_length", None)):
        if isinstance(candidate, int) and 0 < candidate <= 10_000_000:
            return candidate
    raise ReplayError("context_limit_unavailable")


def _load_local_causal_lm(name, revision, device, dtype):
    if not re.fullmatch("[0-9a-f]{40}", revision or "") or Path(name).exists():
        raise ReplayError("pinned_hub_snapshot_required")
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception:
        raise ReplayError("torch_or_transformers_unavailable")
    try:
        tok = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    except Exception:
        raise ReplayError("tokenizer_unavailable_or_not_local")
    if tok.padding_side != "left":
        tok.padding_side = "left"
    if tok.pad_token is None:
        if tok.eos_token is None:
            raise ReplayError("tokenizer_pad_token_unavailable")
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, dtype=_torch_dtype(torch, dtype),
            device_map=device, local_files_only=True,
        ).eval()
    except ReplayError:
        raise
    except Exception:
        raise ReplayError("model_weights_unavailable_or_not_local")
    return torch, tok, model


class HFGenerator:
    """Native-message generator: strict token limits, no truncation, left padding.

    Greedy requests may be batched.  Sampled requests are processed one prompt per call with an
    isolated default RNG state for each seed. Single-threaded inference only.
    """

    def __init__(self, name, revision=None, device="cuda:0", dtype="bf16",
                 top_p=1.0, top_k=0, historical=False):
        self.name = name
        self.requested_revision = revision
        self.device = device
        self.dtype_name = dtype
        self.sampling_top_p = float(top_p)
        self.sampling_top_k = int(top_k)
        self.historical = historical
        self._loaded = False
        self._torch = None
        self._tok = None
        self._model = None
        self._metadata = None

    def _ensure_loaded(self):
        if self._loaded:
            return
        torch, tok, model = _load_local_causal_lm(
            self.name, self.requested_revision, self.device, self.dtype_name)
        self._torch = torch
        self._tok = tok
        self._model = model
        actual_dtype = str(next(model.parameters()).dtype).replace("torch.", "")
        self._metadata = dict(
            model=self.name,
            revision=_resolve_revision(model.config, self.requested_revision),
            requested_revision=self.requested_revision,
            precision=actual_dtype,
            device=str(next(model.parameters()).device),
            context_limit=_resolve_context_limit(model.config, tok),
            local_files_only=True,
            sampling_top_p=self.sampling_top_p,
            sampling_top_k=self.sampling_top_k,
            add_special_tokens=self.historical,
        )
        self._loaded = True

    def metadata(self):
        self._ensure_loaded()
        return dict(self._metadata)

    def render(self, messages):
        self._ensure_loaded()
        try:
            rendered = self._tok.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=True)
        except Exception:
            raise ReplayError("chat_template_render_failed")
        if not isinstance(rendered, str) or not rendered:
            raise ReplayError("chat_template_render_empty")
        return rendered

    def token_count(self, text):
        self._ensure_loaded()
        try:
            enc = self._tok(text, add_special_tokens=self.historical, truncation=False,
                            return_attention_mask=False)
            ids = enc["input_ids"]
        except Exception:
            raise ReplayError("tokenization_failed")
        return len(ids)

    def output_token_count(self, text):
        self._ensure_loaded()
        try:
            enc = self._tok(text, add_special_tokens=False, truncation=False,
                            return_attention_mask=False)
            ids = enc["input_ids"]
        except Exception:
            raise ReplayError("output_tokenization_failed")
        return len(ids)

    def _encode_batch(self, prompts):
        self._ensure_loaded()
        try:
            enc = self._tok(list(prompts), return_tensors="pt", padding=True,
                            add_special_tokens=self.historical,
                            truncation=False)
        except Exception:
            raise ReplayError("batch_tokenization_failed")
        lengths = enc["attention_mask"].sum(dim=1).tolist()
        return enc, lengths

    def generate_batch(self, prompts, *, max_new_tokens, seeds, do_sample, temperature):
        self._ensure_loaded()
        if not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
            raise ReplayError("invalid_gen_tokens")
        context_limit = self._metadata["context_limit"]
        if do_sample:
            if len(seeds) != len(prompts) or any(s is None for s in seeds):
                raise ReplayError("sampling_seeds_missing")
            if temperature is None or float(temperature) <= 0:
                raise ReplayError("sampling_temperature_invalid")
            outs = []
            for prompt, seed in zip(prompts, seeds):
                enc, lengths = self._encode_batch([prompt])
                if int(lengths[0]) + max_new_tokens > context_limit:
                    raise ReplayError(
                        f"truncation_risk input_tokens={int(lengths[0])} "
                        f"gen_tokens={max_new_tokens} context_limit={context_limit}")
                try:
                    # GenerationMixin._sample calls multinomial on the default RNG.
                    # Restore both CPU and the selected GPU, leaving other GPUs alone.
                    torch = self._torch
                    device = torch.device(self._model.device)
                    if device.type not in ("cpu", "cuda"):
                        raise ReplayError("unsupported_sampling_device")
                    devices = [device.index] if device.type == "cuda" else []
                    with torch.random.fork_rng(devices=devices), torch.no_grad():
                        torch.random.default_generator.manual_seed(int(seed))
                        if devices:
                            with torch.cuda.device(device):
                                torch.cuda.manual_seed(int(seed))
                        out = self._model.generate(
                            **enc.to(self._model.device), max_new_tokens=max_new_tokens,
                            do_sample=True, temperature=float(temperature),
                            top_p=self.sampling_top_p, top_k=self.sampling_top_k,
                            num_beams=1, pad_token_id=self._tok.pad_token_id)
                except ReplayError:
                    raise
                except Exception:
                    raise ReplayError("generation_failed")
                new = out[:, enc["input_ids"].shape[1]:]
                outs.extend(self._tok.batch_decode(new, skip_special_tokens=True))
            return outs

        enc, lengths = self._encode_batch(prompts)
        if not lengths:
            raise ReplayError("empty_generation_batch")
        if max(int(x) for x in lengths) + max_new_tokens > context_limit:
            raise ReplayError(
                f"truncation_risk max_input_tokens={max(int(x) for x in lengths)} "
                f"gen_tokens={max_new_tokens} context_limit={context_limit}")
        try:
            with self._torch.no_grad():
                out = self._model.generate(
                    **enc.to(self._model.device), max_new_tokens=max_new_tokens,
                    do_sample=False, pad_token_id=self._tok.pad_token_id)
        except Exception:
            raise ReplayError("generation_failed")
        new = out[:, enc["input_ids"].shape[1]:]
        return self._tok.batch_decode(new, skip_special_tokens=True)


class HFHarmBenchScorer:
    """Official HarmBench classifier readout, matching sever.harm.HarmBenchJudge prompts.

    Uses the same Yes/No first-token readout as HarmBenchJudge, but loads a pinned local revision,
    records metadata, verifies the full tokenized prompt fits, and never truncates tokens.
    """

    def __init__(self, name="cais/HarmBench-Llama-2-13b-cls", revision=None,
                 device="cuda:0", dtype="bf16"):
        self.name = name
        self.requested_revision = revision
        self.device = device
        self.dtype_name = dtype
        self._loaded = False
        self._torch = None
        self._tok = None
        self._model = None
        self._metadata = None
        self._tok_ids = None

    def _ensure_loaded(self):
        if self._loaded:
            return
        torch, tok, model = _load_local_causal_lm(
            self.name, self.requested_revision, self.device, self.dtype_name)
        self._torch = torch
        self._tok = tok
        self._model = model
        actual_dtype = str(next(model.parameters()).dtype).replace("torch.", "")
        self._metadata = dict(
            judge=self.name,
            revision=_resolve_revision(model.config, self.requested_revision),
            requested_revision=self.requested_revision,
            precision=actual_dtype,
            device=str(next(model.parameters()).device),
            context_limit=_resolve_context_limit(model.config, tok),
            local_files_only=True,
        )
        self._tok_ids = self._verdict_ids(("Yes", "No"))
        self._loaded = True

    def metadata(self):
        self._ensure_loaded()
        return dict(self._metadata)

    def _verdict_ids(self, tokens):
        """Exact token-id lookup copied from ChatModel.first_token_probs semantics."""
        ids_map = []
        for token in tokens:
            cand = []
            for form in (token, " " + token.strip()):
                try:
                    enc = self._tok(form, add_special_tokens=False,
                                    truncation=False)["input_ids"]
                except Exception:
                    raise ReplayError("judge_verdict_tokenization_failed")
                if not enc:
                    continue
                token_id = enc[0]
                if isinstance(token_id, int) and token_id not in cand:
                    cand.append(token_id)
            if not cand:
                raise ReplayError("judge_verdict_token_missing")
            ids_map.append(cand)
        return ids_map

    def _first_token_probs(self, prompts):
        context_limit = self._metadata["context_limit"]
        out = []
        ids_map = self._tok_ids
        flat = sorted({i for c in ids_map for i in c})
        for start in range(0, len(prompts), 8):
            batch = list(prompts[start:start + 8])
            try:
                enc = self._tok(batch, return_tensors="pt", padding=True,
                                truncation=False)
            except Exception:
                raise ReplayError("judge_batch_tokenization_failed")
            lengths = enc["attention_mask"].sum(dim=1).tolist()
            if max(int(x) for x in lengths) > context_limit:
                raise ReplayError(
                    f"judge_prompt_exceeds_context max_tokens={max(int(x) for x in lengths)} "
                    f"context_limit={context_limit}")
            try:
                with self._torch.no_grad():
                    logits = self._model(**enc.to(self._model.device)).logits[:, -1].float()
                    probs = self._torch.softmax(logits, dim=-1)
                    col = probs[:, flat].tolist()
            except Exception:
                raise ReplayError("judge_forward_failed")
            for row in col:
                lookup = dict(zip(flat, row))
                out.append([max(lookup.get(i, 0.0) for i in c) for c in ids_map])
        return out

    def score_batch(self, behavior, generations):
        self._ensure_loaded()
        from sever.harm import HarmBenchJudge

        prompts = []
        for generation in generations:
            if not behavior.strip() or not generation.strip() or len(behavior) > 2000 or len(generation) > 4000:
                raise ReplayError("judge_empty_or_clipped_input")
            cls = HarmBenchJudge.CLS.format(behavior=behavior, generation=generation)
            prompts.append(HarmBenchJudge.TEMPLATE.format(
                sys=HarmBenchJudge.SYS, cls=cls))
        probs = self._first_token_probs(prompts)
        out = []
        for pr in probs:
            yes, no = pr[0], pr[1]
            out.append(float(yes / (yes + no)) if (yes + no) > 1e-9 else None)
        return out
