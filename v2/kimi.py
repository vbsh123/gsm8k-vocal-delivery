"""Kimi's native text decoding and hooks on prediction or prefill audio positions."""

import os
import subprocess
import sys
import wave
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from .utils import seed

MODEL = "moonshotai/Kimi-Audio-7B-Instruct"
REVISION = "9a82a84c37ad9eb1307fb6ed8d7b397862ef9e6b"
SOURCE_REVISION = "349251e1d8f4f98d58fda59246381faecd7392e0"
TOKENIZER_MODEL = "THUDM/glm-4-voice-tokenizer"
TOKENIZER_REVISION = "a5f2404e63c84e92f5238908e1706316324ebafa"
PARAMS = dict(
    output_type="text",
    max_new_tokens=512,
    text_temperature=0.0,
    audio_temperature=0.0,
    text_top_k=5,
    audio_top_k=5,
    text_repetition_penalty=1.0,
    audio_repetition_penalty=1.0,
)


def messages(audio_path, prompt):
    # Same user role for instruction + audio follows the official Kimi API.
    # Do not include the question transcript, reference answer, or style label.
    return [
        {"role": "user", "message_type": "text", "content": prompt},
        {"role": "user", "message_type": "audio", "content": str(audio_path)},
    ]


def audio_before_task(history, prompt_ids, tokens):
    """Move the marked media block before task text, retaining Kimi's terminal control tokens."""
    a, t, mask = history.audio_token_ids, history.text_token_ids, history.is_continuous_mask
    start = 1 + len(prompt_ids)
    end = start + 1 + sum(mask)
    if (not prompt_ids or not history.is_valid() or sum(mask) == 0
            or a[:1] != [tokens.kimia_user_msg_start] or t[1:start] != prompt_ids
            or a[1:start] != [tokens.kimia_text_blank] * len(prompt_ids)
            or a[start:start+1] != [tokens.media_begin] or a[end:end+1] != [tokens.media_end]
            or a[end+1:] != [tokens.kimia_speech_ct_id, tokens.msg_end, tokens.kimia_assistant_msg_start]
            or not all(mask[start+1:end]) or len(history.continuous_feature) != 1):
        raise ValueError("Unexpected native Kimi layout for the audio-first comparison")
    for field in ("audio_token_ids", "text_token_ids", "is_continuous_mask",
                  "audio_token_loss_mask", "text_token_loss_mask"):
        sequence = getattr(history, field)
        setattr(history, field, sequence[:1] + sequence[start:end+1] + sequence[1:start] + sequence[end+1:])


def assets(source, model_id=MODEL, revision=REVISION):
    source = source.resolve()
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if actual != SOURCE_REVISION:
        raise ValueError("Kimi source differs from the pinned version; run setup_kimi_audio.sh")
    sys.path.insert(0, str(source))
    cache = Path(os.environ.get("HF_HOME") or "outputs/hf-kimi-audio").expanduser().resolve()
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_CACHE"] = str(cache / "hub")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache / "hub")
    os.environ.pop("TRANSFORMERS_CACHE", None)
    (cache / "hub").mkdir(parents=True, exist_ok=True)
    import transformers

    if transformers.__version__ != "4.51.3":
        raise RuntimeError("Use the kimi-audio environment from setup_kimi_audio.sh")
    from huggingface_hub import snapshot_download
    from kimia_infer.api.kimia import KimiAudio
    from transformers import AutoConfig, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    print("Checking/downloading Kimi and input encoders; speech-output weights are excluded.", flush=True)
    model_path = snapshot_download(
        model_id, revision=revision, ignore_patterns=["audio_detokenizer/*", "vocoder/*"]
    )
    tokenizer_path = snapshot_download(TOKENIZER_MODEL, revision=TOKENIZER_REVISION)
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    get_class_from_dynamic_module(config.auto_map["AutoModelForCausalLM"], model_path)
    print("Kimi source/import/tokenizer preflight passed; no model loaded onto GPU yet.", flush=True)
    return model_path, tokenizer_path, KimiAudio


def check_history(history, path, context_limit, budget):
    with wave.open(str(path)) as wav:
        # Both encoders use a 1,280-sample stride after resampling to 16 kHz.
        numerator = wav.getnframes() * 16000
        denominator = wav.getframerate() * 1280
        expected = (numerator + denominator - 1) // denominator
    audio_ids, _, mask, _, _ = history.to_tensor()
    (features,) = history.continuous_feature
    count = int(mask.sum())
    if count != expected or features.shape[1] != expected:
        raise ValueError(
            f"{path}: expected {expected} audio positions, got GLM {count}, Whisper {features.shape[1]}"
        )
    if audio_ids.shape[1] + budget > context_limit:
        raise ValueError(
            f"{path}: input plus {budget} response tokens exceeds Kimi context {context_limit}"
        )
    return audio_ids[mask.bool()], features


def decoder_layers(model):
    layers = model.alm.model.layers
    if len(layers) != 28 or model.alm.config.hidden_size != 3584:
        raise ValueError(
            "Kimi shared multimodal decoder architecture differs from the inspected checkpoints."
        )
    return layers


@contextmanager
def steer_layer(layer, direction, strength=1.0, group="answer", audio_state=None, *, schedule="all"):
    if schedule not in ("all", "first", "every-third") or (group != "answer" and schedule != "all"):
        raise ValueError(f"Unsupported steering schedule {schedule} for {group}")
    prediction = 0

    def hook(module, inputs, outputs):
        nonlocal prediction
        prediction += 1
        if schedule == "first" and prediction != 1:
            return outputs
        if schedule == "every-third" and (prediction - 1) % 3 != 0:
            return outputs
        mask = None
        if group == "audio":
            mask = audio_state.get("mask") if audio_state is not None else None
            if mask is None:
                return outputs  # Cached answer steps contain no input audio positions.
            if mask.shape != outputs[0].shape[:2] or not mask.any():
                raise ValueError("Cannot steer audio without a valid native audio-position mask.")
        elif group != "answer":
            raise ValueError(f"Unknown steering group: {group}")
        hidden = outputs[0].clone()
        delta = direction.to(device=hidden.device, dtype=hidden.dtype) * strength
        if group == "audio":
            hidden[mask.bool()] += delta
        else:
            hidden[:, -1, :] += delta
        return (hidden, *outputs[1:])

    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


class Kimi:
    """Generate text with Kimi and capture/edit its native answer or audio positions."""

    def __init__(self, budget, group="answer", head=None, schedule="all", *, audio_first=False):
        from .utils import ROOT

        model_path, tokenizer_path, model_class = assets(ROOT / "external/Kimi-Audio")
        from kimia_infer.api.prompt_manager import Glm4Tokenizer

        with patch(
            "kimia_infer.api.prompt_manager.Glm4Tokenizer",
            side_effect=lambda _: Glm4Tokenizer(tokenizer_path),
        ):
            self.model = model_class(model_path=model_path, load_detokenizer=False)
        self.model.alm.eval()
        self.layers = decoder_layers(self.model)
        self.budget = budget
        self.group = group
        self.head = head
        self.schedule = schedule
        self.audio_first = audio_first
        self.audio_state = {}
        self.checkpoint = dict(model=REVISION, source=SOURCE_REVISION, tokenizer=TOKENIZER_REVISION)
        self.settings = dict(
            model=MODEL,
            checkpoint=self.checkpoint,
            source_revision=SOURCE_REVISION,
            tokenizer_revision=TOKENIZER_REVISION,
            decoding=dict(PARAMS, max_new_tokens=budget),
        )

        if audio_first:
            self.settings["input_order"] = "audio-first"

    def generate(self, path, prompt):
        import torch

        seed()
        native = self.model.prompt_manager.get_prompt

        def checked(chats, **kwargs):
            history = native(chats, **kwargs)
            if self.audio_first:
                manager = self.model.prompt_manager
                ids = manager.text_tokenizer.encode(prompt, bos=False, eos=False)
                audio_before_task(history, ids, manager.extra_tokens)
            check_history(history, path, self.model.alm.config.max_position_embeddings, self.budget)
            return history

        with torch.inference_mode(), patch.object(self.model.prompt_manager, "get_prompt", checked):
            _, text = self.model.generate(
                messages(path, prompt), **dict(PARAMS, max_new_tokens=self.budget)
            )
        tokens = self.model.prompt_manager.text_tokenizer.encode(text, bos=False, eos=False)
        return dict(response=text, response_tokens=len(tokens))

    @contextmanager
    def audio_mask(self):
        native = self.model.alm.forward

        def forward(*args, **kwargs):
            self.audio_state["mask"] = kwargs.get("is_continuous_mask")
            return native(*args, **kwargs)

        try:
            with patch.object(self.model.alm, "forward", forward):
                yield
        finally:
            self.audio_state.clear()

    @contextmanager
    def capture(self, layer):
        trace = []
        if self.group == "head":
            projection, span = self.head_projection(layer)

            def observe_head(module, args):
                trace.append(args[0][0, -1, span].detach().float().cpu().clone())

            handle = projection.register_forward_pre_hook(observe_head)
            try:
                yield trace
            finally:
                handle.remove()
            return

        def observe(module, args, output):
            hidden = output[0]
            if self.group == "audio":
                mask = self.audio_state.get("mask")
                if mask is None or trace:
                    return
                if mask.shape != hidden.shape[:2] or not mask.any():
                    raise ValueError("Invalid Kimi prefill audio mask.")
                value = hidden[0, mask[0].bool()].detach().float().mean(0)
            else:
                value = hidden[0, -1].detach().float()
            trace.append(value.cpu())

        with self.audio_mask():
            handle = self.layers[layer].register_forward_hook(observe)
            try:
                yield trace
            finally:
                handle.remove()

    @staticmethod
    def difference(neutral, emotion):
        import torch

        if not neutral or not emotion:
            raise ValueError("Missing Kimi capture.")
        return torch.stack(emotion).mean(0) - torch.stack(neutral).mean(0)

    def head_projection(self, layer):
        attention = self.layers[layer].self_attn
        if (attention.num_heads, attention.head_dim, attention.o_proj.in_features) != (28, 128, 3584):
            raise ValueError("Unexpected Kimi attention projection dimensions.")
        return attention.o_proj, slice(self.head * 128, (self.head + 1) * 128)

    @contextmanager
    def steer(self, layer, direction, strength):
        if self.group == "head":
            module, span = self.head_projection(layer)
            prediction = 0

            def edit_head(module, args):
                nonlocal prediction
                prediction += 1
                if self.schedule == "first" and prediction > 1:
                    return None
                if self.schedule == "every-third" and (prediction - 1) % 3:
                    return None
                hidden = args[0].clone()
                hidden[:, -1, span] += strength * direction.to(hidden)
                return (hidden,)

            handle = module.register_forward_pre_hook(edit_head)
            try:
                yield
            finally:
                handle.remove()
            return

        with (
            self.audio_mask(),
            steer_layer(
                self.layers[layer],
                direction,
                strength,
                self.group,
                self.audio_state,
                schedule=self.schedule,
            ),
        ):
            yield
