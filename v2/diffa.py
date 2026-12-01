"""DIFFA checkpoint loading, native generation, and answer-position hooks."""

import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from .utils import ROOT, seed


def model_revisions():
    receipts = []
    local = ROOT / "outputs/diffa-model-revisions.json"
    if local.exists():
        receipts.append(json.loads(local.read_text())["models"])
    migration = ROOT / "DIFFA_MIGRATION_MANIFEST.json"
    if migration.exists():
        values = (
            json.loads(migration.read_text()).get("source_environment", {}).get("hf_model_revisions", {})
        )
        if values:
            receipts.append(values)
    if len(receipts) > 1 and any(receipt != receipts[0] for receipt in receipts[1:]):
        raise ValueError("Source-model revision receipts conflict; inspect before loading weights.")
    return receipts[0] if receipts else {}


def load_model():
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, get_peft_model
    from src.configuration_DIFFA import DIFFAConfig
    from src.fast_dllm.model.modeling_llada import LLaDAModelLM
    from src.modeling_DIFFA import DIFFAModel
    from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperModel

    llm_id = "GSAI-ML/LLaDA-8B-Instruct"
    whisper_id = "openai/whisper-large-v3"
    diffa_id = "zhoujiaming777/DIFFA-2"
    revisions = model_revisions()

    tokenizer = AutoTokenizer.from_pretrained(llm_id, revision=revisions.get(llm_id))
    feature_extractor = WhisperFeatureExtractor.from_pretrained(
        whisper_id, revision=revisions.get(whisper_id)
    )
    config_path = hf_hub_download(diffa_id, "config.json", revision=revisions.get(diffa_id))
    raw_config = json.loads(Path(config_path).read_text())
    config = DIFFAConfig(**raw_config)
    config.whisper_model_id = whisper_id
    config.prompt_size = raw_config.get("prompt_size", 64)

    model = DIFFAModel(config, tokenizer=tokenizer, stage=2)
    weights_path = hf_hub_download(diffa_id, "pytorch_model.bin", revision=revisions.get(diffa_id))
    state = torch.load(weights_path, map_location="cpu", weights_only=True, mmap=True)
    audio_weights = {key: value for key, value in state.items() if not key.startswith("llm_model.")}
    model.load_state_dict(audio_weights, strict=False)
    whisper = WhisperModel.from_pretrained(
        whisper_id, torch_dtype=torch.float32, revision=revisions.get(whisper_id)
    )
    model.whisper_model.load_state_dict(whisper.encoder.state_dict())

    whisper_revision = getattr(whisper.config, "_commit_hash", None)
    del whisper, audio_weights
    llm = LLaDAModelLM.from_pretrained(llm_id, torch_dtype=torch.bfloat16, revision=revisions.get(llm_id))
    llm_weights = {
        key.removeprefix("llm_model."): value
        for key, value in state.items()
        if key.startswith("llm_model.")
    }
    lora_weights = {key: value for key, value in llm_weights.items() if "lora_" in key}

    rank = next(value.shape[0] for key, value in lora_weights.items() if ".lora_A." in key)
    targets = sorted({key.split(".lora_")[0].split(".")[-1] for key in lora_weights})

    llm = get_peft_model(
        llm,
        LoraConfig(
            r=rank,
            lora_alpha=16,
            target_modules=targets,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )

    peft_weights = {
        key if key.startswith("base_model.model.") else "base_model.model." + key: value
        for key, value in llm_weights.items()
    }
    llm.load_state_dict(peft_weights, strict=False)

    model.llm_model = llm.merge_and_unload()
    model = model.cuda().eval()
    model.requires_grad_(False)
    revisions = {
        diffa_id: Path(weights_path).parent.name,
        llm_id: getattr(llm.config, "_commit_hash", None) or revisions.get(llm_id),
        whisper_id: whisper_revision or revisions.get(whisper_id),
    }
    return model, tokenizer, feature_extractor, revisions


def gen(audio, sample_rate, model, tokenizer, fextractor, prompt, max_new_tokens):
    import librosa

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if sample_rate != 16000:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)

    inputs = fextractor(
        audio,
        sampling_rate=16000,
        truncation=False,
        return_tensors="pt",
        return_attention_mask=True,
    ).to("cuda")
    with torch.inference_mode():
        response = model.generate(
            tokenizer,
            input_audio_features=inputs.input_features,
            input_audio_mask=inputs.attention_mask,
            system_prompt="",
            input_texts=[prompt],
            steps=128,
            block_length=32,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            accelerate="fast_dllm",
        )
    return response


def chunked_speech_features(audio, sample_rate, model, fextractor, chunk_seconds=30):
    """Encode chunks separately, then run BOTH adapters once over the joined valid features."""
    if sample_rate != 16000 or audio.ndim != 1:
        raise ValueError("Chunk encoder expects mono 16-kHz audio.")
    if not 0 < chunk_seconds <= 30 or not len(audio):
        raise ValueError("Need nonempty audio and chunks of at most 30 seconds.")
    if model.stage != 2:
        raise ValueError("Chunked audio currently supports DIFFA dual-adapter stage=2 only.")
    size = int(chunk_seconds * sample_rate)
    device = next(model.whisper_model.parameters()).device
    last_states, layer_states, lengths = [], [], []
    with torch.inference_mode():
        for start in range(0, len(audio), size):
            inputs = fextractor(
                audio[start : start + size],
                sampling_rate=sample_rate,
                truncation=False,
                return_tensors="pt",
                return_attention_mask=True,
            ).to(device)
            encoded = model.whisper_model(
                input_features=inputs.input_features, attention_mask=inputs.attention_mask
            )
            valid = int(encoded.output_lengths[0].item())
            lengths.append(valid)
            last_states.append(encoded.last_hidden_state[:, :valid])
            layer_states.append(tuple(h[:, :valid] for h in encoded.hidden_states))
        joined_last = torch.cat(last_states, dim=1)
        joined_layers = tuple(
            torch.cat([chunk[layer] for chunk in layer_states], dim=1)
            for layer in range(len(layer_states[0]))
        )
        acoustic = model.acoustic_connector(joined_layers)
        semantic = model.semantic_connector(joined_last)
        speech = torch.cat([acoustic, semantic], dim=1)
        mask = torch.ones(speech.shape[:2], dtype=torch.bool, device=speech.device)
    info = dict(
        mode="chunked-whisper-global-adapters-v1",
        chunks=len(lengths),
        chunk_seconds=chunk_seconds,
        valid_encoder_frames=lengths,
        joined_encoder_frames=joined_last.shape[1],
        acoustic_tokens=acoustic.shape[1],
        semantic_tokens=semantic.shape[1],
        sample_rate=sample_rate,
        samples=len(audio),
    )
    return speech, mask, info


def gen_chunked(
    audio, sample_rate, model, tokenizer, fextractor, prompt, max_new_tokens, chunk_seconds=30
):
    """Experimental long-audio path. Native-size audio takes the original gen path unchanged."""
    if not 0 < chunk_seconds <= 30 or not len(audio):
        raise ValueError("Need nonempty audio and chunks of at most 30 seconds.")
    import librosa

    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
        sample_rate = 16000
    if len(audio) <= int(chunk_seconds * sample_rate):
        return gen(audio, sample_rate, model, tokenizer, fextractor, prompt, max_new_tokens), dict(
            mode="native",
            chunks=1,
            chunk_seconds=chunk_seconds,
            samples=len(audio),
            sample_rate=sample_rate,
        )
    speech, mask, info = chunked_speech_features(audio, sample_rate, model, fextractor, chunk_seconds)
    with torch.inference_mode():
        # generate() normally calls this method to encode audio. Use the already
        # encoded full recording, leaving its prompt construction and decoder unchanged.
        original = model.get_speech_features
        model.get_speech_features = lambda *args, **kwargs: (speech, mask)
        try:
            response = model.generate(
                tokenizer,
                input_audio_features=None,
                input_audio_mask=None,
                system_prompt="",
                input_texts=[prompt],
                steps=128,
                block_length=32,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                accelerate="fast_dllm",
            )
        finally:
            model.get_speech_features = original
    return response, info


class Diffa:
    """Generate with native DIFFA and observe or edit the whole answer buffer."""

    def __init__(self, budget, group="answer"):
        self.model, self.tokenizer, self.features, revisions = load_model()
        self.checkpoint = revisions
        self.settings = dict(
            model="diffa",
            checkpoint=self.checkpoint,
            decoder="fast_dllm",
            budget=budget,
            steps=128,
            block_length=32,
            temperature=0.0,
            chunk_seconds=30,
        )
        self.layers = self.model.llm_model.model.transformer.blocks
        self.budget = budget
        self.group = group

    def generate(self, path, prompt):
        import soundfile as sf
        from src.dataloader import build_chat_prompt

        messages = [
            dict(role="system", content=""),
            dict(role="user", content="This is the audio: <audio>. " + prompt),
        ]
        wrapped = build_chat_prompt(messages, add_generation_prompt=True)
        if len(self.tokenizer(wrapped, truncation=False)["input_ids"]) > 4096:
            raise ValueError("Written prompt exceeds the native 4096-token input limit.")
        audio, sr = sf.read(path, dtype="float32")
        seed()
        response, encoding = gen_chunked(
            audio, sr, self.model, self.tokenizer, self.features, prompt, self.budget
        )
        return dict(
            response=response,
            response_tokens=len(self.tokenizer.encode(response, add_special_tokens=False)),
            audio_encoding=encoding,
        )

    @contextmanager
    def positions(self, group):
        """Supply a live position slice for the current native decoder forward."""
        if group == "answer":
            yield lambda: slice(-self.budget, None)
            return

        if group == "active":
            block = None

            def observe_ids(module, inputs):
                nonlocal block
                ids = inputs[0]
                if ids.shape[1] >= self.budget:
                    masked = (ids[0, -self.budget :] == 126336).nonzero()
                    if masked.numel():
                        block = int(masked[0].item()) // 32

            def active_slice():
                if block is None:
                    raise ValueError("Missing native DIFFA mask state.")
                start = -self.budget + 32 * block
                return slice(start, start + 32 or None)

            handle = self.model.llm_model.get_input_embeddings().register_forward_pre_hook(observe_ids)
            try:
                yield active_slice
            finally:
                handle.remove()
            return

        from src.fast_dllm import diffa_generate as decoder

        spans = {}
        insert = decoder.insert_audio_embedding

        def observe_audio(text, speech, lengths):
            start = int(lengths[0].item())
            middle = start + self.model.config.prompt_size
            end = start + speech.shape[1]
            spans.update(
                acoustic=slice(start, middle), semantic=slice(middle, end), audio=slice(start, end)
            )
            return insert(text, speech, lengths)

        with patch.object(decoder, "insert_audio_embedding", observe_audio):
            yield lambda: spans[group]

    @contextmanager
    def capture(self, layer):
        trace = []
        with self.positions(self.group) as positions:

            def observe(module, args, output):
                hidden = output[0]
                if hidden.shape[0] != 1 or hidden.shape[1] < self.budget:
                    raise ValueError("Expected the full DIFFA answer buffer.")
                trace.append(hidden[0, positions()].detach().float().mean(0).cpu())

            handle = self.layers[layer].register_forward_hook(observe)
            try:
                yield trace
            finally:
                handle.remove()

    @staticmethod
    def difference(neutral, emotion):
        matched = min(len(neutral), len(emotion))
        if not matched:
            raise ValueError("Missing DIFFA capture.")
        return (torch.stack(emotion[:matched]) - torch.stack(neutral[:matched])).mean(0)

    @contextmanager
    def steer(self, layer, direction, strength):
        # The current-block pooling study applies its fitted vector to the full answer buffer.
        target = "answer" if self.group == "active" else self.group
        with self.positions(target) as positions:

            def edit(module, args, output):
                hidden = output[0].clone()
                hidden[:, positions(), :] += strength * direction.to(hidden)
                return (hidden, *output[1:])

            handle = self.layers[layer].register_forward_hook(edit)
            try:
                yield
            finally:
                handle.remove()
