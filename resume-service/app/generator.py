"""Qwen3.5-2B wrapper for the resume-generation endpoint.

Model choice (benchmarked on this machine's Tesla P4, 7.68GB usable VRAM):
- Qwen3.5-4B in fp16 is ~8GB of weights alone -- doesn't fit alongside
  anything else, ruled out on capacity math before benchmarking.
- Qwen3.5-2B in fp16: 3.76GB weights, ~9.8 tok/s decode (plain PyTorch
  fallback -- the fla/causal-conv1d fused kernels for its Gated Delta
  Network layers hit a Triton API version mismatch against this torch
  build and weren't worth chasing for a prototype).

Context is capped below the model's native 8K to leave VRAM headroom for
the classifier's weights + KV-cache growth, since peak usage scales with
total (prompt + generated) tokens.
"""
import json
import os
import re
import threading

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from app.prompts import GENERATION_SYSTEM_PROMPT

MODEL_NAME = os.environ.get("GENERATOR_MODEL", "Qwen/Qwen3.5-2B")
MAX_INPUT_TOKENS = int(os.environ.get("GENERATOR_MAX_INPUT_TOKENS", "6144"))
MAX_NEW_TOKENS = int(os.environ.get("GENERATOR_MAX_NEW_TOKENS", "900"))


class Generator:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # One GPU, one model instance: serialize generate() calls so a
        # streaming and non-streaming request can't corrupt each other's
        # KV cache by running concurrently.
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, dtype=torch.float16, attn_implementation="sdpa",
        ).to(self.device).eval()

    def _prepare_inputs(self, resume: str, jd: str):
        user_msg = f"## Source resume\n{resume}\n\n## Target job description\n{jd}"
        messages = [
            {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        enc = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
        )
        if enc["input_ids"].shape[1] > MAX_INPUT_TOKENS:
            # Truncate the user content, not the system prompt: re-tokenize with
            # truncation applied only to the resume+JD text, keeping the tail
            # (JD is appended last and matters most for tailoring).
            budget = MAX_INPUT_TOKENS - len(self.tokenizer(GENERATION_SYSTEM_PROMPT)["input_ids"]) - 64
            ids = self.tokenizer(user_msg)["input_ids"][:max(budget, 256)]
            user_msg = self.tokenizer.decode(ids, skip_special_tokens=True)
            messages[1]["content"] = user_msg
            enc = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
            )
        return enc.to(self.device)

    @torch.no_grad()
    def generate_payload(self, resume: str, jd: str) -> dict:
        """Return the tailored-resume JSON payload build-cv-html.mjs expects."""
        if not self.is_loaded:
            raise RuntimeError("Generator not loaded")

        with self._lock:
            enc = self._prepare_inputs(resume, jd)
            out = self.model.generate(
                **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            new_tokens = out[0, enc["input_ids"].shape[1]:]
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return _extract_json(text)

    def stream_generate(self, resume: str, jd: str):
        """Yield decoded text chunks as they're produced. Caller must join the
        yielded chunks to get the full text once the generator is exhausted."""
        if not self.is_loaded:
            raise RuntimeError("Generator not loaded")

        with self._lock:
            enc = self._prepare_inputs(resume, jd)
            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True,
            )
            gen_kwargs = dict(
                **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id, streamer=streamer,
            )
            thread = threading.Thread(target=self._generate_no_grad, kwargs=gen_kwargs)
            thread.start()
            try:
                for chunk in streamer:
                    yield chunk
            finally:
                thread.join()

    @torch.no_grad()
    def _generate_no_grad(self, **kwargs):
        self.model.generate(**kwargs)


def _extract_json(text: str) -> dict:
    """Pull the JSON object out of the model's raw text output."""
    text = text.strip()
    # Strip markdown fences if the model added them despite instructions.
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Model output had no JSON object: {text[:200]!r}")
    return json.loads(text[start:end + 1])


generator = Generator()
