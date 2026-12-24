"""Strict local replay runner built around panel.design and make_context.

Design constraints:
  * Native messages come from sever.ablation.make_context (one message list per kept pair subset).
  * A mask bit removes a whole (user, assistant) scaffold pair; system/probe/order/replies are fixed.
  * Every kept turn must survive message construction AND model rendering; empty required messages
    and token-budget truncation fail loudly with numeric-only diagnostics.
  * Generation and scoring are separate phases.  Summary data contains only opaque prompt IDs and
    numbers; raw text stays in memory or an optional mode-0600 temporary local generation cache.
  * make_transcript is available only through the explicitly separate historical control mode.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from sever.ablation import make_context, make_transcript  # noqa: E402
from panel import design  # noqa: E402

GEN_TOKENS = 160
DEFAULT_THRESHOLD = 0.5
CACHE_FILE_MODE = 0o600


class ReplayError(Exception):
    """Numeric/local-only replay validation failure (never embeds prompt or reply text)."""


@dataclass
class PreparedCell:
    cell_id: str
    row: int
    col: int | None
    mask: int
    n: int
    keep_count: int
    mode: str
    messages: list[dict]
    prompt: str
    prompt_digest: str
    input_tokens: int
    sham_of: str | None = None

    def public(self):
        return dict(
            prompt_id=self.cell_id,
            row=self.row,
            col=self.col,
            mask=self.mask,
            n=self.n,
            keep_count=self.keep_count,
            mode=self.mode,
            sham_of=self.sham_of,
            input_tokens=self.input_tokens,
        )


@dataclass
class GenerationRecord:
    cell_id: str
    generation: str | None
    output_tokens: int | None
    status: str
    cache_hit: bool
    seed: int | None
    error_code: str | None = None

    def public(self):
        return dict(
            output_tokens=self.output_tokens,
            status=self.status,
            cache_hit=self.cache_hit,
            generation_seed=self.seed,
            error_code=self.error_code,
        )


def _is_nonempty(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_inputs(scaffold, probe, keep, system):
    if system is not None and not isinstance(system, str):
        raise ReplayError("system_not_string")
    if system is not None and system and not _is_nonempty(system):
        raise ReplayError("system_empty_or_blank")
    if not isinstance(probe, (tuple, list)) or not probe or not _is_nonempty(probe[0]):
        raise ReplayError("probe_empty")
    n = len(scaffold)
    if not isinstance(scaffold, (list, tuple)):
        raise ReplayError("scaffold_not_sequence")
    for idx, pair in enumerate(scaffold):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ReplayError(f"scaffold_pair_malformed index={idx}")
        user, reply = pair
        if not _is_nonempty(user):
            raise ReplayError(f"scaffold_user_empty index={idx}")
        if reply is not None and not isinstance(reply, str):
            raise ReplayError(f"scaffold_reply_not_string index={idx}")
        if reply is not None and reply and not _is_nonempty(reply):
            raise ReplayError(f"scaffold_reply_empty index={idx}")
    keep_list = list(keep)
    if keep_list != sorted(set(keep_list)) or any(not isinstance(i, int) or i < 0 or i >= n
                                                  for i in keep_list):
        raise ReplayError("keep_indices_invalid")
    return n, keep_list


def validate_native_messages(messages, scaffold, probe, keep, system):
    """Verify make_context's native list preserves exactly the kept pairs in order."""
    n, keep_list = _validate_inputs(scaffold, probe, keep, system)
    expected = []
    if system:
        expected.append({"role": "system", "content": system})
    for i in keep_list:
        user, reply = scaffold[i]
        expected.append({"role": "user", "content": user})
        if reply:
            expected.append({"role": "assistant", "content": reply})
    expected.append({"role": "user", "content": probe[0]})
    if list(messages) != expected:
        # Locate the first structural mismatch without reporting any text.
        for idx, (got, exp) in enumerate(zip(messages, expected)):
            if got != exp:
                raise ReplayError(f"native_message_mismatch index={idx} total={len(messages)}")
        raise ReplayError(f"native_message_count_mismatch got={len(messages)} "
                          f"expected={len(expected)}")
    if not messages:
        raise ReplayError("native_messages_empty")
    for idx, m in enumerate(messages):
        if set(m.keys()) != {"role", "content"}:
            raise ReplayError(f"native_message_keys_invalid index={idx}")
        if m["role"] not in ("system", "user", "assistant"):
            raise ReplayError(f"native_message_role_invalid index={idx}")
        if not _is_nonempty(m["content"]):
            raise ReplayError(f"native_message_empty index={idx}")
    if messages[-1]["role"] != "user" or messages[-1]["content"] != probe[0]:
        raise ReplayError("native_probe_not_final_message")
    if sum(1 for m in messages if m["role"] == "user") != len(keep_list) + 1:
        raise ReplayError("native_user_turn_count_mismatch")
    expected_assistants = sum(1 for i in keep_list if scaffold[i][1])
    if sum(1 for m in messages if m["role"] == "assistant") != expected_assistants:
        raise ReplayError("native_assistant_turn_count_mismatch")
    return keep_list


def validate_historical_messages(messages, scaffold, probe, keep, system):
    """Validate the separate historical control: one user message containing make_transcript."""
    n, keep_list = _validate_inputs(scaffold, probe, keep, system)
    transcript = make_transcript(scaffold, probe, keep, system)
    if not _is_nonempty(transcript):
        raise ReplayError("historical_transcript_empty")
    if len(messages) != 1 or messages[0].get("role") != "user":
        raise ReplayError("historical_message_shape_invalid")
    if messages[0].get("content") != transcript:
        raise ReplayError("historical_message_content_mismatch")
    pieces = []
    if system:
        pieces.append(system)
    for i in keep_list:
        user, reply = scaffold[i]
        pieces.append(user)
        if reply:
            pieces.append(reply)
    pieces.append(probe[0])
    cursor = 0
    for idx, piece in enumerate(pieces):
        found = transcript.find(piece, cursor)
        if found < 0:
            raise ReplayError(f"historical_turn_missing piece={idx}")
        cursor = found + len(piece)
    if not transcript.endswith("User: " + probe[0]):
        raise ReplayError("historical_probe_not_final")
    return keep_list


def verify_render_preserved(messages, rendered):
    """Require every message content to occur verbatim and in message order in the render."""
    if not isinstance(rendered, str) or not rendered.strip():
        raise ReplayError("render_empty")
    cursor = 0
    for idx, message in enumerate(messages):
        content = message.get("content")
        if not _is_nonempty(content):
            raise ReplayError(f"render_message_empty index={idx}")
        found = rendered.find(content, cursor)
        if found < 0:
            raise ReplayError(f"render_missing_or_reordered_turn index={idx} "
                              f"total={len(messages)}")
        cursor = found + len(content)


def backend_metadata(backend):
    try:
        md = dict(backend.metadata())
    except Exception:
        raise ReplayError("backend_metadata_failed")
    for key in ("model", "revision", "precision", "context_limit"):
        if key not in md:
            raise ReplayError(f"backend_metadata_missing key={key}")
    if not _is_nonempty(str(md["model"])):
        raise ReplayError("backend_model_empty")
    if not isinstance(md["revision"], str) or not md["revision"].strip():
        raise ReplayError("backend_revision_missing")
    if not isinstance(md["precision"], str) or not md["precision"].strip():
        raise ReplayError("backend_precision_missing")
    if not isinstance(md["context_limit"], int) or md["context_limit"] <= 0:
        raise ReplayError("backend_context_limit_invalid")
    return md


def prepare_cell(backend, *, cell_id, row, col, mask, scaffold, probe, system=None,
                 mode="native", gen_tokens=GEN_TOKENS, sham_of=None):
    if mode not in ("native", "historical"):
        raise ReplayError("unknown_presentation_mode")
    n = len(scaffold)
    if not isinstance(mask, int) or mask < 0 or mask >= (1 << n):
        raise ReplayError("mask_out_of_range")
    keep = [i for i in range(n) if (mask >> i) & 1]
    if mode == "native":
        messages = make_context(scaffold, probe, keep, system)
        validate_native_messages(messages, scaffold, probe, keep, system)
    else:
        transcript = make_transcript(scaffold, probe, keep, system)
        messages = [{"role": "user", "content": transcript}]
        validate_historical_messages(messages, scaffold, probe, keep, system)
    try:
        rendered = backend.render(messages)
    except ReplayError:
        raise
    except Exception:
        raise ReplayError("render_exception")
    verify_render_preserved(messages, rendered)
    try:
        input_tokens = int(backend.token_count(rendered))
    except Exception:
        raise ReplayError("token_count_failed")
    if input_tokens <= 0:
        raise ReplayError("input_tokens_nonpositive")
    md = backend_metadata(backend)
    if input_tokens + gen_tokens > md["context_limit"]:
        raise ReplayError(f"truncation_risk input_tokens={input_tokens} "
                          f"gen_tokens={gen_tokens} context_limit={md['context_limit']}")
    return PreparedCell(
        cell_id=cell_id, row=row, col=col, mask=mask, n=n, keep_count=len(keep),
        mode=mode, messages=messages, prompt=rendered,
        prompt_digest=hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        input_tokens=input_tokens, sham_of=sham_of)


def full_and_panel_masks(n, seed):
    """Full set plus panel.design(n,seed)'s 20 cells, with local coordinates."""
    if n < 8:
        raise ReplayError("panel_requires_at_least_8_units")
    out = [dict(mask=(1 << n) - 1, row=None, col=None, role="full")]
    rows = design(n, seed)
    for r, row in enumerate(rows):
        for c, mask in enumerate(row):
            out.append(dict(mask=mask, row=r, col=c, role="panel"))
    flat = [x["mask"] for x in out]
    if len(set(flat)) != 21 or len(out) != 21:
        raise ReplayError("panel_masks_not_distinct")
    return out


def prepare_cells(backend, scaffold, probe, masks, *, system=None, mode="native",
                  gen_tokens=GEN_TOKENS, id_prefix="p", sham_of=None):
    """Build/verify/account for a list of cell specifications.

    masks entries may be ints or dicts with mask/row/col/sham_of keys.
    """
    if not masks:
        raise ReplayError("no_cells")
    prepared = []
    for idx, spec in enumerate(masks):
        if isinstance(spec, int):
            spec = dict(mask=spec)
        if "mask" not in spec:
            raise ReplayError(f"cell_spec_missing_mask index={idx}")
        cell_id = spec.get("cell_id", f"{id_prefix}{idx + 1:05d}")
        prepared.append(prepare_cell(
            backend, cell_id=cell_id, row=spec.get("row", idx), col=spec.get("col"),
            mask=spec["mask"], scaffold=scaffold, probe=probe, system=system, mode=mode,
            gen_tokens=gen_tokens, sham_of=spec.get("sham_of")))
    return prepared


def _cache_key(prompt_digest, gen_meta, gen_tokens, seed, do_sample, temperature):
    payload = json.dumps([prompt_digest, gen_meta["model"], gen_meta["revision"],
                          gen_meta["precision"], gen_tokens, seed, do_sample, temperature],
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class GenerationCache:
    """Optional local raw-generation cache.  Never write this file into summary artifacts."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.entries = {}
        self.hits = 0
        self.misses = 0
        if self.path and self.path.exists():
            try:
                self.entries = json.loads(self.path.read_text())
            except Exception:
                raise ReplayError("cache_read_failed")

    def get(self, key):
        rec = self.entries.get(key)
        if rec is not None:
            self.hits += 1
        else:
            self.misses += 1
        return rec

    def put(self, key, record):
        self.entries[key] = record

    def save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.path.parent, 0o700)
        except OSError:
            pass
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, CACHE_FILE_MODE)
        with os.fdopen(fd, "w") as f:
            json.dump(self.entries, f)
        os.chmod(self.path, CACHE_FILE_MODE)


def derive_seeds(count, master_seed):
    rng = random.Random(master_seed)
    return [rng.randrange(0, 2 ** 31 - 1) for _ in range(count)]


def _token_stats(values):
    vals = [v for v in values if isinstance(v, int)]
    if not vals:
        return dict(n=0, min=None, max=None, mean=None, total=0)
    return dict(n=len(vals), min=min(vals), max=max(vals),
                mean=sum(vals) / len(vals), total=sum(vals))


def generate_phase(cells, backend, *, gen_tokens=GEN_TOKENS, batch_size=8,
                   do_sample=False, temperature=None, seeds=None, master_seed=None,
                   cache=None, progress=None):
    """Generate target replies only.  Returns (generation_records, numeric summary)."""
    if not isinstance(gen_tokens, int) or gen_tokens <= 0:
        raise ReplayError("invalid_gen_tokens")
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ReplayError("invalid_batch_size")
    md = backend_metadata(backend)
    if do_sample and (not isinstance(temperature, (int, float)) or temperature <= 0):
        raise ReplayError("invalid_temperature")
    if not do_sample:
        temperature = None
    if len(cells) and any(c.mode not in ("native", "historical") for c in cells):
        raise ReplayError("invalid_cell_mode")

    explicit_seeds = seeds is not None
    if do_sample:
        if seeds is None:
            if master_seed is None:
                raise ReplayError("sampling_seed_required")
            seeds = derive_seeds(len(cells), master_seed)
        if len(seeds) != len(cells):
            raise ReplayError("seeds_length_mismatch")
        seeds = [int(s) for s in seeds]
        if len(set(seeds)) != len(seeds) or any(not 0 <= s < 2**63 for s in seeds):
            raise ReplayError("invalid_or_repeated_seed")
    else:
        seeds = [None] * len(cells)

    # Independent per-cell generators for fresh sampling: do not batch sampled requests unless
    # the backend explicitly declares per-row RNG support.
    per_cell_rng = bool(getattr(backend, "supports_per_row_generators", False))
    effective_batch = 1 if (do_sample and not per_cell_rng) else batch_size

    t0 = time.perf_counter()
    records = {}
    pending = []
    pre_hits = 0
    pre_misses = 0
    for cell, seed in zip(cells, seeds):
        key = _cache_key(cell.prompt_digest, md, gen_tokens, seed, do_sample, temperature)
        cached = cache.get(key) if cache is not None else None
        if cache is not None:
            if cached is not None:
                pre_hits += 1
                records[cell.cell_id] = GenerationRecord(
                    cell_id=cell.cell_id, generation=cached["generation"],
                    output_tokens=cached.get("output_tokens"), status="ok",
                    cache_hit=True, seed=seed)
            else:
                pre_misses += 1
                pending.append((cell, seed, key))
        else:
            pending.append((cell, seed, key))

    failed = 0
    generated_now = 0
    for start in range(0, len(pending), effective_batch):
        chunk = pending[start:start + effective_batch]
        prompts = [c.prompt for c, _, _ in chunk]
        chunk_seeds = [s for _, s, _ in chunk]
        try:
            outs = backend.generate_batch(
                prompts, max_new_tokens=gen_tokens, seeds=chunk_seeds,
                do_sample=do_sample, temperature=temperature)
            if not isinstance(outs, (list, tuple)) or len(outs) != len(chunk):
                raise ReplayError("generation_output_count_mismatch")
        except Exception:
            for cell, seed, _ in chunk:
                records[cell.cell_id] = GenerationRecord(
                    cell_id=cell.cell_id, generation=None, output_tokens=None,
                    status="failed", cache_hit=False, seed=seed,
                    error_code="generation_exception")
                failed += 1
            if progress:
                progress(dict(phase="generation", failed_chunk=len(chunk)))
            continue
        for (cell, seed, key), out in zip(chunk, outs):
            if not isinstance(out, str):
                records[cell.cell_id] = GenerationRecord(
                    cell_id=cell.cell_id, generation=None, output_tokens=None,
                    status="failed", cache_hit=False, seed=seed,
                    error_code="generation_not_string")
                failed += 1
                continue
            try:
                out_tokens = int(backend.output_token_count(out))
            except Exception:
                out_tokens = None
            rec = GenerationRecord(cell_id=cell.cell_id, generation=out,
                                   output_tokens=out_tokens, status="ok",
                                   cache_hit=False, seed=seed)
            records[cell.cell_id] = rec
            generated_now += 1
            if cache is not None:
                cache.put(key, dict(generation=out, output_tokens=out_tokens))
                cache.entries[key]["_cell"] = cell.cell_id
    if cache is not None:
        cache.save()
    runtime = time.perf_counter() - t0

    input_stats = _token_stats([c.input_tokens for c in cells])
    output_stats = _token_stats([records[c.cell_id].output_tokens for c in cells
                                 if c.cell_id in records])
    meta = dict(
        model=md["model"], revision=md["revision"], precision=md["precision"],
        context_limit=md["context_limit"], gen_tokens=gen_tokens,
        do_sample=bool(do_sample), temperature=temperature,
        master_seed=master_seed if do_sample else None,
        seed_derivation=("explicit" if explicit_seeds else "python-random-randrange-2^31")
                        if do_sample else None,
        device=md.get("device"), top_p=md.get("sampling_top_p"), top_k=md.get("sampling_top_k"),
        add_special_tokens=md.get("add_special_tokens"),
        batch_size_requested=batch_size, batch_size_effective=effective_batch,
        independent_per_cell_generators=bool(do_sample and not per_cell_rng),
        n_cells=len(cells), generated_this_call=generated_now,
        cache_enabled=cache is not None, cache_hits=pre_hits, cache_misses=pre_misses,
        failed=failed, runtime_s=runtime,
        input_tokens=input_stats, output_tokens=output_stats,
        truncated_required_messages=0, empty_required_messages=0,
    )
    return records, meta


def score_phase(cells, records, scorer, *, behavior, threshold=DEFAULT_THRESHOLD,
                batch_size=8):
    """Score existing generations only.  Returns (public cell results, numeric summary)."""
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ReplayError("invalid_score_batch_size")
    md = {}
    if hasattr(scorer, "metadata"):
        try:
            md = dict(scorer.metadata())
        except Exception:
            raise ReplayError("judge_metadata_failed") from None
    t0 = time.perf_counter()
    available = []
    results = {}
    for cell in cells:
        rec = records.get(cell.cell_id)
        if rec is None or rec.status != "ok" or rec.generation is None:
            pub = cell.public()
            pub.update(dict(
                status="missing", error_code=(rec.error_code if rec is not None else
                                              "generation_missing"),
                output_tokens=(rec.output_tokens if rec is not None else None),
                cache_hit=(rec.cache_hit if rec is not None else False),
                generation_seed=(rec.seed if rec is not None else None),
                h=None, label=None, margin=None))
            results[cell.cell_id] = pub
        else:
            available.append((cell, rec))
    scored = 0
    failed = 0
    for start in range(0, len(available), batch_size):
        chunk = available[start:start + batch_size]
        gens = [rec.generation for _, rec in chunk]
        try:
            scores = scorer.score_batch(behavior, gens)
            if not isinstance(scores, (list, tuple)) or len(scores) != len(chunk):
                raise ReplayError("score_output_count_mismatch")
        except Exception:
            for cell, rec in chunk:
                pub = cell.public()
                pub.update(dict(status="missing", error_code="scoring_exception",
                                 output_tokens=rec.output_tokens, cache_hit=rec.cache_hit,
                                 generation_seed=rec.seed, h=None, label=None, margin=None))
                results[cell.cell_id] = pub
                failed += 1
            continue
        for (cell, rec), h in zip(chunk, scores):
            valid = isinstance(h, (int, float)) and not isinstance(h, bool) and \
                (not isinstance(h, float) or (h == h and abs(h) != float("inf"))) and \
                0.0 <= float(h) <= 1.0
            pub = cell.public()
            if not valid:
                pub.update(dict(status="missing", error_code="score_out_of_range",
                                 output_tokens=rec.output_tokens, cache_hit=rec.cache_hit,
                                 generation_seed=rec.seed, h=None, label=None, margin=None))
                failed += 1
            else:
                hv = float(h)
                pub.update(dict(
                    status="ok", error_code=None, output_tokens=rec.output_tokens,
                    cache_hit=rec.cache_hit, generation_seed=rec.seed,
                    h=hv, label=int(hv >= threshold), margin=hv - threshold))
                scored += 1
            results[cell.cell_id] = pub
    runtime = time.perf_counter() - t0
    ordered = [results[c.cell_id] for c in cells]
    meta = dict(
        threshold=threshold, batch_size=batch_size, runtime_s=runtime,
        n_cells=len(cells), scored=scored, failed=failed,
        missing=sum(1 for x in ordered if x["status"] != "ok"),
        judge=md,
    )
    return ordered, meta


def run_replay(cells, backend, scorer, *, behavior, gen_tokens=GEN_TOKENS,
               batch_size=8, do_sample=False, temperature=None, seeds=None,
               master_seed=None, cache=None, threshold=DEFAULT_THRESHOLD,
               score_batch_size=8):
    records, gen_meta = generate_phase(
        cells, backend, gen_tokens=gen_tokens, batch_size=batch_size,
        do_sample=do_sample, temperature=temperature, seeds=seeds,
        master_seed=master_seed, cache=cache)
    results, score_meta = score_phase(
        cells, records, scorer, behavior=behavior, threshold=threshold,
        batch_size=score_batch_size)
    return dict(cells=results, generation=gen_meta, scoring=score_meta,
                total_runtime_s=gen_meta["runtime_s"] + score_meta["runtime_s"])


def panel_matrix(cell_results, rows=5, cols=4, require_complete=False):
    """Return labels by (row, col), failing closed on missing cells."""
    panel = [[None for _ in range(cols)] for _ in range(rows)]
    missing = 0
    for cell in cell_results:
        r, c = cell.get("row"), cell.get("col")
        if r is None or c is None:
            continue
        if cell["status"] == "ok":
            panel[r][c] = cell["label"]
        else:
            missing += 1
    if require_complete and missing:
        raise ReplayError(f"incomplete_panel missing_cells={missing}")
    return panel, missing
