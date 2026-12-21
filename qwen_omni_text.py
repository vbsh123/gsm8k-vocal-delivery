"""Pinned Qwen2.5-Omni text generation from a waveform and a written instruction."""

MODEL = "Qwen/Qwen2.5-Omni-7B"
REVISION = "ae9e1690543ffd5c0221dc27f79834d0294cba00"
SYSTEM_PROMPT = "You are a helpful assistant."
TRANSFORMERS = "4.52.4"


def conversation(prompt):
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt}]}]


def load_model():
    import torch
    import transformers
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    if transformers.__version__ != TRANSFORMERS:
        raise RuntimeError("Use the pinned environment created by setup_qwen_omni.sh")
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL, revision=REVISION)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.bfloat16,
        device_map="cuda:0", attn_implementation="sdpa").eval()
    model.disable_talker()
    torch.cuda.empty_cache()
    return model, processor


def prepare_inputs(model, processor, path, rendered_prompt):
    import librosa
    import soundfile as sf

    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != 16000:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=16000)
    # Whisper's default max length can truncate a long spoken request. Cover the
    # complete waveform, aligned to a hop, then check its actual attention mask.
    hop = processor.feature_extractor.hop_length
    frames = (len(audio) + hop - 1) // hop
    inputs = processor(text=rendered_prompt, audio=[audio], return_tensors="pt",
                       audio_kwargs={"sampling_rate": 16000, "max_length": max(
                           frames * hop, processor.feature_extractor.n_samples),
                           "padding": "max_length", "truncation": False, "return_attention_mask": True})
    if not frames or abs(int(inputs.feature_attention_mask.sum()) - frames) > 1:
        raise ValueError(f"Incomplete audio features for {path}")
    inputs = inputs.to(model.device).to(model.dtype)
    if not (inputs.input_ids == model.config.thinker_config.audio_token_index).any().item():
        raise ValueError("Audio token missing from Qwen input")
    return inputs


def generate_tokens(model, processor, inputs, budget):
    import torch

    with torch.inference_mode():
        ids = model.generate(**inputs, return_audio=False, thinker_max_new_tokens=budget,
                             thinker_do_sample=False)
    suffix = ids[:, inputs.input_ids.shape[1]:]
    text = processor.batch_decode(suffix, skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)[0].strip()
    return text, suffix[0].tolist()


def generate_prepared(model, processor, inputs, budget):
    text, tokens = generate_tokens(model, processor, inputs, budget)
    return text, len(tokens)


def generate_text(model, processor, path, rendered_prompt, budget):
    inputs = prepare_inputs(model, processor, path, rendered_prompt)
    return generate_prepared(model, processor, inputs, budget)
