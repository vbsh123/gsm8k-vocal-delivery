"""Single-clip inference for Dynin's EMOVA 40 ms SPIRAL-FSQ speech encoder.

The pinned encoder weights contain both the mel filters and the FSQ parameters.
Use PyTorch ops directly so the Omni environment needs no NeMo training stack.
Reference: snu-aidas/emova_speech_tokenizer_vllm, s2u_vendor (Apache-2.0).
"""
import torch
import torch.nn.functional as F

MODEL = 'snu-aidas/emova_speech_tokenizer_vllm'
REV = '1062a384c4950fcda60be38fc0fc3f169acc7e77'


def weights():
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(MODEL, 'model.safetensors', revision=REV)
    with safe_open(path, framework='pt', device='cpu') as f:
        return {key.removeprefix('encoder.'): f.get_tensor(key)
                for key in f.keys() if key.startswith('encoder.')}


def mel(w, audio):
    p = 'encoder.wav2spec.featurizer.'
    frames = (audio.size(-1) + 159) // 160
    x = audio * (1.0 / (audio.abs().amax(dim=1, keepdim=True) + 1e-5))
    x = torch.cat([x[:, :1], x[:, 1:] - .97 * x[:, :-1]], dim=1)
    spec = torch.stft(x, 512, 160, 320, w[p+'window'], return_complex=True)
    power = torch.view_as_real(spec).square().sum(-1).sqrt().square()
    x = (w[p+'fb'] @ power + 2.0**-24).log()
    valid = x[:, :, :frames]
    x = (x - valid.mean(2, keepdim=True)) / (valid.std(2, keepdim=True) + 1e-5)
    x[:, :, frames:] = 0
    return F.pad(x, (0, -x.shape[-1] % 16)), frames


def norm(w, key, x):
    return F.layer_norm(x, (x.size(-1),), w[key+'.weight'], w[key+'.bias'])


def linear(w, key, x):
    return F.linear(x, w[key+'.weight'], w[key+'.bias'])


def transformer(w, prefix, x, frames, depth):
    mask = torch.arange(x.size(2))[None, :] >= frames
    x = x.masked_fill(mask[:, None, :], 0)
    pos = prefix+'pos_conv.0.'
    v = w[pos+'weight_v']
    kernel = v * (w[pos+'weight_g'] / torch.norm_except_dim(v, 2, 2))
    conv = F.conv1d(x, kernel, w[pos+'bias'], padding=64, groups=16)
    x = (x + F.gelu(conv[:, :, :-1])).permute(2, 0, 1)
    for i in range(depth):
        layer = prefix+f'layers.{i}.'
        att = layer+'self_attn.'
        y = norm(w, layer+'self_attn_layer_norm', x)
        y, _ = F.multi_head_attention_forward(
            y, y, y, x.size(-1), x.size(-1)//64, None,
            torch.cat([w[att+c+'_proj.bias'] for c in 'qkv']),
            None, None, False, 0., w[att+'out_proj.weight'], w[att+'out_proj.bias'],
            training=False, key_padding_mask=mask, need_weights=False,
            use_separate_proj_weight=True, q_proj_weight=w[att+'q_proj.weight'],
            k_proj_weight=w[att+'k_proj.weight'], v_proj_weight=w[att+'v_proj.weight'])
        x = x + y
        y = norm(w, layer+'final_layer_norm', x)
        x = x + linear(w, layer+'fc2', F.gelu(linear(w, layer+'fc1', y)))
    return norm(w, prefix+'layer_norm', x.transpose(0, 1)).transpose(1, 2)


@torch.inference_mode()
def encode(w, path):
    import librosa
    signal, _ = librosa.load(path, sr=16000)
    x, frames = mel(w, torch.from_numpy(signal)[None, :])
    for index in range(7):
        p = f'encoder.feature_encoder.block_modules.{index}.'
        if index in (3, 6):
            x = transformer(w, p, x, frames, 2 if index == 3 else 10)
            continue
        stride = 2 if index < 2 else 1
        if index in (0, 1, 4):
            x[:, :, frames:] = 0
            x = F.pad(x, (3-stride, 2))
        x = F.conv1d(x, w[p+'conv.conv.weight'], w[p+'conv.conv.bias'], stride=stride)
        frames = (frames + stride - 1) // stride
        x = norm(w, p+'norm', x.transpose(1, 2)).transpose(1, 2)
        if index in (0, 1, 4):
            x = F.relu(x)
    z = linear(w, 'pre_quant', x.transpose(1, 2))[:, :frames]
    levels = w['quantizer._levels_np']
    half = (levels-1) * .999 / 2
    codes = ((z + torch.tan(.5 / half)).tanh() * half - .5).round() + levels//2
    units = (codes * w['quantizer._basis']).sum(-1).long().unique_consecutive()
    return units.tolist()
