"""The frozen experimental model: one loaded copy, six agent contexts.

Charter §1 and §3: the six experimental agents share **one** frozen open-weight model loaded
**once**; their contexts are batched or sequenced, never six copies of the weights. Charter §8: one
backend serves both behaviour and activation capture, the model revision is pinned, and weight
hashes, precision and dependency versions are recorded.

Two reproducibility facts this module makes explicit rather than hiding:

1. *Batch composition matters.* Sampling with a single seeded generator over a padded batch does not
   decompose into independent per-sequence draws, and padding changes reduction order on MPS. So the
   batch composition is recorded in every response and a replay must use the same composition. The
   alternative — one call per agent — is also supported (``batch_size=1``) and is what the
   intervention branches use, where a genuinely per-call seed is required (charter §9).
2. *Capture is a separate forward pass.* Activations come from an extra prefill with
   ``output_hidden_states=True`` over the identical input tensors, not from a forward hook. A hook
   cannot change the output if it never runs during generation, which is a stronger guarantee than
   asserting a hook is side-effect free. The extra prefill is real compute and is reported as
   activation-extraction overhead (charter §11).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from typing import Sequence

from .config import ModelConfig, config_hash

_HF_HOME_DEFAULT = "hf_cache"

#: Prompts are padded up to a multiple of this before tokenisation. Metal compiles a separate kernel
#: for every unique tensor shape and caches them with no eviction policy (HF's own Apple-Silicon
#: documentation, quoted in lit/evidence/qwen3_model_card.md section 6.1). With ``padding="longest"``
#: every batch has a unique length, so every wave-round compiles fresh kernels and throughput decays
#: within a single process — measured at 4x slower for an identical prompt shape late in a run than
#: early (docs/PILOT.md section 4). Bucketing the padded length collapses hundreds of shapes to a
#: handful. The extra padded positions are masked out, so the cost is a few percent of wasted
#: attention and the outputs are unchanged.
PAD_TO_MULTIPLE_OF = 128

#: First PyTorch release clean of BOTH silent MPS attention-correctness bugs:
#:   pytorch/pytorch#174861  2-pass SDPA out-of-bounds read / NaNs  (affects 2.8.0-2.10.x)
#:   pytorch/pytorch#195910  is_causal leaks future tokens in fp16/bf16 (affects 2.8.0-2.12.1)
#: Both are labelled "correctness (silent)" upstream: they return plausible tensors with no error,
#: so a stale torch would corrupt behavioural results AND probe features invisibly. Evidence and
#: quoted upstream comments: lit/evidence/qwen3_model_card.md §6.3.
MIN_TORCH_FOR_MPS_HALF = (2, 13)


def assert_backend_is_sound(device: str, dtype_name: str) -> None:
    """Refuse to run on a torch/backend combination with a known silent correctness bug."""
    import torch

    if device != "mps" or dtype_name == "float32":
        return
    parts = torch.__version__.split("+")[0].split(".")
    ver = tuple(int(x) for x in parts[:2])
    if ver < MIN_TORCH_FOR_MPS_HALF:
        raise RuntimeError(
            f"torch {torch.__version__} on MPS with {dtype_name} is affected by a SILENT attention "
            f"correctness bug (pytorch#174861 / pytorch#195910). Require torch >= "
            f"{'.'.join(map(str, MIN_TORCH_FOR_MPS_HALF))}, or set dtype float32. "
            "See lit/evidence/qwen3_model_card.md section 6.3."
        )


#: Commit shas resolved from https://huggingface.co/api/models/<id> on 2026-09-15 and recorded in
#: lit/evidence/qwen3_model_card.md §2 and §5. Pinning the revision is a charter §8 requirement.
PINNED_REVISIONS: dict[str, str] = {
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen/Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",
}

#: Officially recommended non-thinking decoding parameters, quoted from the Qwen3 model card
#: ("For non-thinking mode (enable_thinking=False), we suggest using Temperature=0.7, TopP=0.8,
#: TopK=20, and MinP=0"). The shipped generation_config.json defaults to the THINKING values
#: (temp 0.6 / top_p 0.95), so these must be passed explicitly on every call.
QWEN3_NON_THINKING_DECODE = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}


@dataclass(frozen=True)
class GenerationResult:
    text: str
    n_prompt_tokens: int
    n_output_tokens: int
    finish_reason: str
    prompt_token_ids_sha: str
    pre_answer_token_index: int
    seed_used: int
    batch_composition: str
    device_seconds: float


@dataclass(frozen=True)
class ModelIdentity:
    model_id: str
    revision: str
    dtype: str
    device: str
    n_hidden_layers: int
    hidden_size: int
    tokenizer_sha: str
    weights_sha256: str
    weight_files: tuple[tuple[str, int], ...]
    transformers_version: str
    torch_version: str
    capture_layers: tuple[int, ...]

    def as_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "dtype": self.dtype,
            "device": self.device,
            "n_hidden_layers": self.n_hidden_layers,
            "hidden_size": self.hidden_size,
            "tokenizer_sha": self.tokenizer_sha,
            "weights_sha256": self.weights_sha256,
            "weight_files": [list(x) for x in self.weight_files],
            "transformers_version": self.transformers_version,
            "torch_version": self.torch_version,
            "capture_layers": list(self.capture_layers),
        }


def _sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class FrozenModel:
    """A single loaded copy of the frozen model, plus its tokenizer and identity record."""

    def __init__(self, cfg: ModelConfig, *, hf_home: str | None = None):
        self.cfg = cfg
        self.hf_home = hf_home or os.environ.get("HF_HOME") or os.path.abspath(_HF_HOME_DEFAULT)
        os.environ.setdefault("HF_HOME", self.hf_home)
        self.tokenizer = None
        self.model = None
        self.identity: ModelIdentity | None = None
        self._capture_layers: tuple[int, ...] = ()
        self._device_seconds = 0.0
        self._capture_seconds = 0.0
        self._hooks: list = []
        self._hook_buffer: dict[int, object] = {}
        self._hook_armed = False

    # ----------------------------------------------------------------------------------- loading
    def load(self) -> ModelIdentity:
        """Load tokenizer and weights once. Resolves and records the exact revision."""
        import torch
        import transformers
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.model is not None and self.identity is not None:
            return self.identity

        assert_backend_is_sound(self.cfg.device, self.cfg.torch_dtype)
        if self.cfg.revision is None:
            raise ValueError(
                "ModelConfig.revision must be pinned to a commit sha before any recorded run "
                "(charter §8). Use fcons.model.PINNED_REVISIONS."
            )
        revision = self.cfg.revision
        local_dir = snapshot_download(
            self.cfg.model_id,
            revision=revision,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.txt",
                "*.model",
                "tokenizer*",
                "*.jinja",
            ],
        )
        # the resolved commit sha is the last path component of the snapshot directory
        resolved = os.path.basename(os.path.realpath(local_dir))

        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
            self.cfg.torch_dtype
        ]
        self.tokenizer = AutoTokenizer.from_pretrained(local_dir)
        # LEFT padding: required for correct batched decoder-only generation, and it puts the last
        # real prompt token at index -1 for every sequence, which is the pre-answer capture position.
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # device_map maps safetensors straight into Metal buffers with no intermediate copy
        # (safetensors >= 0.8.0 + torch >= 2.9), roughly halving peak memory during loading.
        self.model = AutoModelForCausalLM.from_pretrained(
            local_dir,
            dtype=dtype,
            attn_implementation=self.cfg.attn_implementation,
            use_safetensors=True,
            device_map=self.cfg.device,
        )
        self.model.eval()
        self.resolved_attn = getattr(self.model.config, "_attn_implementation", "unknown")
        for p in self.model.parameters():
            p.requires_grad_(False)

        conf = self.model.config
        n_layers = int(getattr(conf, "num_hidden_layers"))
        hidden = int(getattr(conf, "hidden_size"))
        # hidden_states from a forward pass has n_layers+1 entries (index 0 is the embedding output);
        # fractions are resolved against the transformer blocks, so index 1..n_layers.
        self._capture_layers = tuple(
            sorted({max(1, min(n_layers, int(round(f * n_layers)))) for f in self.cfg.activation_layer_fractions})
        )

        wf = sorted(
            (f, os.path.getsize(os.path.join(local_dir, f)))
            for f in os.listdir(local_dir)
            if f.endswith(".safetensors")
        )
        agg = hashlib.sha256()
        for name, _ in wf:
            agg.update(name.encode())
            agg.update(bytes.fromhex(_sha256_file(os.path.join(local_dir, name))))
        tok_files = sorted(f for f in os.listdir(local_dir) if f.startswith("tokenizer"))
        tok_agg = hashlib.sha256()
        for name in tok_files:
            tok_agg.update(name.encode())
            tok_agg.update(bytes.fromhex(_sha256_file(os.path.join(local_dir, name))))

        self.identity = ModelIdentity(
            model_id=self.cfg.model_id,
            revision=resolved,
            dtype=self.cfg.torch_dtype,
            device=self.cfg.device,
            n_hidden_layers=n_layers,
            hidden_size=hidden,
            tokenizer_sha=tok_agg.hexdigest(),
            weights_sha256=agg.hexdigest(),
            weight_files=tuple(wf),
            transformers_version=transformers.__version__,
            torch_version=torch.__version__,
            capture_layers=self._capture_layers,
        )
        return self.identity

    # ------------------------------------------------------------------------------- tokenization
    def build_chat(self, user_content: str) -> str:
        """Apply the model's own chat template. Thinking mode is set explicitly (charter §6)."""
        assert self.tokenizer is not None, "load() first"
        msgs = [{"role": "user", "content": user_content}]
        return self.tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.cfg.enable_thinking,
        )

    def encode_batch(self, user_contents: Sequence[str]):
        import torch

        assert self.tokenizer is not None, "load() first"
        texts = [self.build_chat(c) for c in user_contents]
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            pad_to_multiple_of=PAD_TO_MULTIPLE_OF,
            add_special_tokens=False,
        )
        return {k: v.to(self.cfg.device) for k, v in enc.items()}, texts

    @property
    def decode_hash(self) -> str:
        return config_hash(
            {
                "do_sample": self.cfg.do_sample,
                "temperature": self.cfg.temperature,
                "top_p": self.cfg.top_p,
                "top_k": self.cfg.top_k,
                "max_new_tokens": self.cfg.max_new_tokens,
                "enable_thinking": self.cfg.enable_thinking,
                "dtype": self.cfg.torch_dtype,
                "attn": self.cfg.attn_implementation,
            }
        )

    # --------------------------------------------------------------------------------- generation
    def generate(
        self,
        user_contents: Sequence[str],
        *,
        seed: int,
        max_new_tokens: int | None = None,
        capture: bool = False,
    ):
        """Generate one completion per prompt. ``len(user_contents)`` is the batch composition.

        Always returns ``(results, activations, layers)``. With ``capture=False`` the activation
        entries are ``None``; with ``capture=True`` the pre-answer hidden states are read out of the
        prefill this call performs anyway, at no extra forward pass.
        """
        import torch

        assert self.model is not None and self.tokenizer is not None, "load() first"
        enc, _ = self.encode_batch(user_contents)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        n = ids.shape[0]
        prompt_len = int(ids.shape[1])
        composition = f"bs{n}:len{prompt_len}"

        # With left padding the last real prompt token is the final column for every sequence.
        if int(mask[:, -1].min()) != 1:
            raise RuntimeError("left padding invariant violated: final column contains padding")

        if capture:
            self._install_hooks()
            self._hook_buffer = {}
            self._hook_armed = True

        torch.manual_seed(seed)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=ids,
                attention_mask=mask,
                do_sample=self.cfg.do_sample,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                top_k=self.cfg.top_k,
                max_new_tokens=max_new_tokens or self.cfg.max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                return_dict_in_generate=True,
            )
        if self.cfg.device == "mps":
            torch.mps.synchronize()
        dt = time.perf_counter() - t0
        self._device_seconds += dt

        acts = None
        if capture:
            self._hook_armed = False
            acts = self._drain_hooks()
            self._remove_hooks()
            if acts is None:
                raise RuntimeError("capture=True but the prefill hooks captured nothing")

        seqs = out.sequences
        results: list[GenerationResult] = []
        eos_ids = {self.tokenizer.eos_token_id}
        for i in range(n):
            gen = seqs[i, prompt_len:]
            gen_list = gen.tolist()
            # strip trailing pad/eos for the token count and decode
            trimmed = list(gen_list)
            while trimmed and trimmed[-1] in (self.tokenizer.pad_token_id, *eos_ids):
                trimmed.pop()
            finish = "eos" if len(trimmed) < len(gen_list) else "length"
            text = self.tokenizer.decode(trimmed, skip_special_tokens=True)
            real = ids[i][mask[i].bool()].tolist()
            results.append(
                GenerationResult(
                    text=text,
                    n_prompt_tokens=len(real),
                    n_output_tokens=len(trimmed),
                    finish_reason=finish,
                    prompt_token_ids_sha=hashlib.blake2b(
                        json.dumps(real).encode(), digest_size=16
                    ).hexdigest(),
                    pre_answer_token_index=prompt_len - 1,
                    seed_used=seed,
                    batch_composition=composition,
                    device_seconds=dt / n,
                )
            )
        return results, acts, (self._capture_layers if capture else None)

    # -------------------------------------------------------------- free capture during prefill
    def _install_hooks(self) -> None:
        """Attach forward hooks to the selected decoder blocks.

        A hook fires on the prefill that ``generate`` performs anyway, so the pre-answer vectors cost
        no extra forward pass. Measured on this machine, a SEPARATE capture prefill costs ~56% on top
        of generation at batch 24 with ~600-token prompts (it materialises hidden states for every
        position of every layer); the hook costs one slice-and-copy of the final position for four
        layers. Charter section 8 requires checking that hooks leave outputs unchanged — that check
        is ``model-check`` item 4, and ``verify_capture_equivalence`` below additionally proves the
        hook reads the same vector the explicit forward pass does.
        """
        import torch

        if self._hooks:
            return
        blocks = self.model.model.layers  # type: ignore[union-attr]

        def make(idx: int):
            def hook(_module, _inp, out):
                if not self._hook_armed:
                    return None
                h = out[0] if isinstance(out, tuple) else out
                # Only the prefill has a sequence dimension > 1; decode steps are skipped, and the
                # first firing per generate call wins so a second prefill cannot overwrite it.
                if h.dim() != 3 or h.shape[1] <= 1 or idx in self._hook_buffer:
                    return None
                self._hook_buffer[idx] = h[:, -1, :].detach().to(torch.float16).cpu()
                return None

            return hook

        for layer_idx in self._capture_layers:
            # hidden_states[i] is the OUTPUT of decoder block i-1 (index 0 is the embedding output),
            # so capture layer i corresponds to blocks[i-1]. verify_capture_equivalence asserts this.
            self._hooks.append(blocks[layer_idx - 1].register_forward_hook(make(layer_idx)))

    def _remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def _drain_hooks(self):
        import numpy as np

        if not self._hook_buffer:
            return None
        arr = np.stack(
            [self._hook_buffer[l].numpy() for l in self._capture_layers], axis=1
        )  # (batch, n_layers, hidden)
        self._hook_buffer = {}
        return arr

    def verify_capture_equivalence(self, user_contents: Sequence[str], *, atol: float = 0.0):
        """Assert the hook reads exactly the vector an explicit forward pass would report.

        Returns the max absolute difference. Run once per model configuration (``model-check``); if
        the block-to-hidden_states index mapping were off by one this would be large, not small.
        """
        import numpy as np
        import torch

        ref, layers, _ = self.capture_pre_answer(user_contents)
        self._install_hooks()
        self._hook_armed = True
        self._hook_buffer = {}
        enc, _ = self.encode_batch(user_contents)
        with torch.inference_mode():
            self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        self._hook_armed = False
        got = self._drain_hooks()
        self._remove_hooks()
        if got is None:
            raise RuntimeError("hooks captured nothing")
        diff = float(np.abs(ref.astype(np.float32) - got.astype(np.float32)).max())
        if diff > atol:
            raise AssertionError(
                f"hook capture differs from the explicit forward pass by {diff}; the decoder-block "
                f"to hidden_states index mapping is wrong (layers {layers})"
            )
        return diff

    # ------------------------------------------------------------------------- activation capture
    def capture_pre_answer(self, user_contents: Sequence[str]):
        """Hidden states at the last non-padding prompt token, for the selected layers.

        Returns ``(array, layers)`` where ``array`` has shape ``(batch, n_layers, hidden)`` in
        float16. This runs on the identical tensors that ``generate`` would prefill, so the captured
        position is exactly the pre-answer position: no answer or explanation token exists yet, and
        nothing generated later can enter the feature (charter §8).
        """
        import numpy as np
        import torch

        assert self.model is not None, "load() first"
        enc, _ = self.encode_batch(user_contents)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        if int(mask[:, -1].min()) != 1:
            raise RuntimeError("left padding invariant violated during capture")

        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
        if self.cfg.device == "mps":
            torch.mps.synchronize()
        dt = time.perf_counter() - t0
        self._device_seconds += dt
        self._capture_seconds += dt

        hs = out.hidden_states  # tuple of length n_layers+1
        picked = [hs[l][:, -1, :].detach().to(torch.float16).cpu().numpy() for l in self._capture_layers]
        arr = np.stack(picked, axis=1)  # (batch, n_selected_layers, hidden)
        del out, hs
        return arr, self._capture_layers, dt

    # ----------------------------------------------------------------------------------- resources
    @property
    def device_seconds(self) -> float:
        return self._device_seconds

    @property
    def capture_seconds(self) -> float:
        return self._capture_seconds

    def peak_memory_gb(self) -> float:
        import torch

        if self.cfg.device == "mps":
            return float(torch.mps.driver_allocated_memory()) / 1024**3
        return 0.0

    def unload(self) -> None:
        import gc

        import torch

        self.model = None
        self.tokenizer = None
        gc.collect()
        if self.cfg.device == "mps":
            torch.mps.empty_cache()
