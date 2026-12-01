"""Classify the WAV used in the run with the chosen speech classifier."""

MODELS = {
    "emotion2vec": "emotion2vec/emotion2vec_plus_large",
    "sensevoice": "FunAudioLLM/SenseVoiceSmall",
    "speechbrain": "speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
}


def parse_prediction(result):
    scores = [float(score) for score in result["scores"]]
    labels = result["labels"]
    index = max(range(len(scores)), key=scores.__getitem__)
    # Official labels can be bilingual, e.g. "中立/neutral".
    emotion = labels[index].split("/")[-1].strip().lower()
    return {"emotion": emotion, "predicted_label": labels[index], "labels": labels, "scores": scores}


def load_predictor(device, name):
    if name == "speechbrain":
        import torch
        from speechbrain.inference.interfaces import foreign_class

        model = foreign_class(
            source=MODELS[name],
            pymodule_file="custom_interface.py",
            classname="CustomEncoderWav2vec2Classifier",
            savedir="external/speechbrain-emotion",
            run_opts={"device": device},
        )
        model.eval()

        def predict(audio):
            with torch.inference_mode():
                probabilities, _, _, _ = model.classify_batch(torch.from_numpy(audio).unsqueeze(0))
            scores = probabilities.detach().cpu().reshape(-1).tolist()
            labels = [model.hparams.label_encoder.ind2lab[i] for i in range(len(scores))]
            row = parse_prediction(dict(labels=labels, scores=scores))
            codes = {"neu": "neutral", "hap": "happy", "ang": "angry", "sad": "sad"}
            row["emotion"] = codes.get(row["emotion"], row["emotion"])
            return row

        return predict

    import re

    from funasr import AutoModel

    model = AutoModel(model=MODELS[name], hub="hf", device=device, disable_update=True)
    if name == "sensevoice":

        def predict(audio):
            text = model.generate(input=audio, cache={}, language="en", use_itn=False)[0]["text"]
            emotions = {
                "neutral",
                "angry",
                "disgusted",
                "fearful",
                "happy",
                "sad",
                "surprised",
                "emo_unknown",
            }
            labels = [x.lower() for x in re.findall(r"<\|([^|]+)\|>", text) if x.lower() in emotions]
            return dict(emotion=labels[0] if len(labels) == 1 else "unknown", raw_text=text)

        return predict

    def predict(audio):
        result = model.generate(input=audio, granularity="utterance", extract_embedding=False)
        return parse_prediction(result[0])

    return predict


def classify_file(path, predict):
    import librosa
    import soundfile as sf

    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != 16000:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=16000)
    return predict(audio)
