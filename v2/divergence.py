"""Measure first disagreement before a differing token enters the shared history."""

from contextlib import ExitStack
from unittest.mock import patch

import torch


class DecisionMeasured(Exception):
    """End a diagnostic replay before generating the rest of the answer."""


def snapshot(ids, chosen, eligible, buffer, budget):
    if ids.shape != chosen.shape or ids.shape != buffer.shape or ids.shape[0] != 1:
        raise ValueError("Unexpected decoder batch or sequence.")
    if chosen[:, :-budget].any() or (chosen & ~eligible).any():
        raise ValueError("Decoder committed outside eligible answer positions.")
    allowed = eligible[0, -budget:].nonzero().flatten().tolist()
    positions = chosen[0, -budget:].nonzero().flatten().tolist()
    predictions = ids[0, -budget:].tolist()
    return {
        "buffer": buffer[0, -budget:].tolist(),
        "eligible": allowed,
        "proposed": {p: predictions[p] for p in allowed},
        "committed": {p: predictions[p] for p in positions},
    }


def diffa_pair(backend, decoder, paths, prompt, emotion, layer):
    """Compare eligible proposals at equal answer offsets, replaying neutral commits until disagreement."""
    select = decoder.get_transfer_index_dynamic
    # A tuple captures several blocks on exactly the same trajectory. A scalar
    # keeps the original single-layer return shape.
    layers = layer if isinstance(layer, tuple) else (layer,)
    if not layers or len(set(layers)) != len(layers):
        raise ValueError("Expected distinct layers")
    hidden = {}

    def capture(index):
        def hook(module, args, output):
            h = output[0]
            if index in hidden or h.ndim != 3 or h.shape[0] != 1 or h.shape[1] < backend.budget:
                raise ValueError("Expected one full-buffer layer capture per decoder step")
            hidden[index] = h[0, -backend.budget :].detach()

        return hook

    def observe(logits, temperature, remasking, mask_index, x, *args, **kwargs):
        nonlocal step, timing_changes, result
        ids, chosen = select(logits, temperature, remasking, mask_index, x, *args, **kwargs)
        state = snapshot(ids, chosen, mask_index, x, backend.budget)
        sites = state["eligible"]
        if len(hidden) != len(layers) or not sites or not state["committed"]:
            raise ValueError(f"Missing L{layer} activations or eligible native decision")
        tensors = [hidden[i][sites].float().cpu() for i in layers]
        hidden.clear()
        values = torch.stack(tensors, dim=1) if isinstance(layer, tuple) else tensors[0]
        step += 1
        if style == "neutral":
            history.append((state, values))
        else:
            ref, base = history[step - 1]
            if state["buffer"] != ref["buffer"] or sites != ref["eligible"]:
                raise ValueError("Mismatched answer history before proposal divergence")
            indices = [i for i, p in enumerate(sites) if state["proposed"][p] != ref["proposed"][p]]
            if indices:
                positions = [sites[i] for i in indices]
                result = {
                    "step": step,
                    "positions": positions,
                    "eligible": len(sites),
                    "neutral": [ref["proposed"][p] for p in positions],
                    "neutral_commits": list(ref["committed"]),
                    "delta": (values[indices] - base[indices]).mean(0),
                }
                result[emotion] = [state["proposed"][p] for p in positions]
                result[emotion + "_commits"] = list(state["committed"])
                raise DecisionMeasured
            if ref["committed"] != state["committed"]:
                # Same token predictions, different confidence ordering. Keep the next inputs matched.
                timing_changes += 1
                chosen = torch.zeros_like(chosen)
                chosen[0, [x.shape[1] - backend.budget + p for p in ref["committed"]]] = True
        if step == limit:
            raise DecisionMeasured
        return ids, chosen

    with ExitStack() as stack:
        for index in layers:
            stack.enter_context(backend.layers[index].register_forward_hook(capture(index)))
        stack.enter_context(patch.object(decoder, "get_transfer_index_dynamic", observe))
        # Stop both traces early in the common case. Expand only if the shared prefix continues.
        for limit in (1, 8, None):
            history = []
            timing_changes = 0
            result = None
            for style in ("neutral", emotion):
                step = 0
                try:
                    backend.generate(paths[style], prompt)
                except DecisionMeasured:
                    pass
                if not step or hidden:
                    raise ValueError("Native dynamic decoder hook did not run as expected")
            if result is not None:
                return dict(result, timing_changes=timing_changes)
            if step != len(history):
                raise ValueError("Different trace lengths without proposal divergence")
            if step != limit:
                return {"step": None, "positions": [], "delta": None, "timing_changes": timing_changes}


def kimi_pair(model, sampler, paths, prompt, emotion, layer):
    """Trace native choices including EOS, then replay only up to the first differing prediction."""
    original = sampler.sample_text_logits

    def trace(style, stop=None):
        ids = []
        forwards, snapshot = 0, None

        def sample(instance, logits, *args, **kwargs):
            token = original(instance, logits, *args, **kwargs)
            ids.append(int(token.item()))
            return token

        def capture(module, args, output):
            nonlocal forwards, snapshot
            forwards += 1
            if forwards == stop:
                snapshot = output[0][0, -1].detach().float().cpu().clone()

        with patch.object(sampler, "sample_text_logits", sample):
            if stop is None:
                model.generate(paths[style], prompt)
            else:
                with (
                    patch.object(model, "budget", stop),
                    model.layers[layer].register_forward_hook(capture),
                ):
                    model.generate(paths[style], prompt)
                if forwards != stop:
                    raise ValueError("Expected one hidden state per replayed prediction.")
        if not ids:
            raise ValueError("Kimi sampler did not run.")
        return ids, snapshot

    styles = ("neutral", emotion)
    base, donor = [trace(style)[0] for style in styles]
    index = next((i for i, (a, b) in enumerate(zip(base, donor)) if a != b), None)
    if index is None:
        if base != donor:
            raise ValueError("Different trace lengths without a differing prediction including EOS.")
        return {"step": None, "delta": None}
    states = []
    for style, native in zip(styles, (base, donor)):
        replay, snapshot = trace(style, index + 1)
        if replay != native[: index + 1]:
            raise ValueError("Kimi replay changed the token predictions.")
        states.append(snapshot)
    return {"step": index + 1, "tokens": [base[index], donor[index]], "delta": states[1] - states[0]}


def measure(model_name, model, paths, prompt, emotion, layer):
    if model_name == "diffa":
        from src.fast_dllm import diffa_generate

        return diffa_pair(model, diffa_generate, paths, prompt, emotion, layer)
    if model_name == "kimi":
        from kimia_infer.utils.sampler import KimiASampler

        return kimi_pair(model, KimiASampler, paths, prompt, emotion, layer)
    raise ValueError(f"Unsupported model {model_name}")
