# joint TTS + STT in one Transfusion model on Free Spoken Digit Dataset (FSDD)
#
#   order:  2-token discrete permutation — [0, 1] = TTS (text -> speech), [1, 0] = STT (speech -> text)
#   text:   character transcript, e.g. "george: seven" (or "seven" with --use_speaker=False)
#   speech: variable-length 64-bin log-mel spectrogram (8 kHz, pure PyTorch + Fast Griffin-Lim)
#
# every batch mixes TTS, STT, and order-prefixed / order-free samples together in one forward pass.
#
# usage:
#   uv run --extra examples train_tts_stt.py
#   uv run --extra examples train_tts_stt.py --steps=4000 --amp=True --modality_experts=True

from __future__ import annotations

import io
import math
import random
import time
import urllib.request
import wave
import zipfile
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import fire
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, is_tensor, tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset

from transfusion_pytorch import Modality, Transfusion

# constants

FSDD_URL = 'https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip'

SAMPLE_RATE = 8000
N_FFT = 512
HOP_LENGTH = 128
WIN_LENGTH = 400
N_MELS = 64
MIN_FRAMES = 8
MAX_FRAMES = 64

DIGIT_WORDS = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine')
VOCAB = ' abcdefghijklmnopqrstuvwxyz:'
CHAR_TO_ID = {c: i for i, c in enumerate(VOCAB)}
PERMS = ((0, 1), (1, 0)) # (0, 1) = TTS, (1, 0) = STT

# helpers

def exists(v):
    return v is not None

def divisible_by(num, den):
    return (num % den) == 0

def cycle(dl):
    while True:
        yield from dl

def format_label(speaker: str | None, digit: int) -> str:
    return f'{speaker}: {DIGIT_WORDS[digit]}' if speaker else DIGIT_WORDS[digit]

def parse_label(text: str, use_speaker: bool) -> tuple[str | None, str]:
    if use_speaker and ':' in text:
        spk, word = text.split(':', 1)
        return spk.strip(), word.strip()
    return None, text.strip()

def encode_text(text: str) -> Tensor:
    return tensor([CHAR_TO_ID[c] for c in text])

def decode_text(ids: list[int]) -> str:
    return ''.join(VOCAB[i] for i in ids if 0 <= i < len(VOCAB))

def edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]

# pure-pytorch mel spectrogram & fast griffin-lim vocoder

def make_mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = 40.,
    fmax: float = 4000.
) -> Tensor:
    hz_to_mel = lambda hz: 2595. * math.log10(1. + hz / 700.)
    freqs = torch.linspace(0., sr / 2., n_fft // 2 + 1)
    mels = torch.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = 700. * (10. ** (mels / 2595.) - 1.)

    lo, mid, hi = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    up = (freqs - lo) / (mid - lo).clamp(min = 1e-8)
    down = (hi - freqs) / (hi - mid).clamp(min = 1e-8)
    return torch.minimum(up, down).clamp(min = 0.) * (2. / (hi - lo).clamp(min = 1e-8))

MEL_FB = make_mel_filterbank()
HANN_WIN = torch.hann_window(WIN_LENGTH)

def stft(wav: Tensor) -> Tensor:
    return torch.stft(wav, N_FFT, hop_length = HOP_LENGTH, win_length = WIN_LENGTH, window = HANN_WIN, return_complex = True)

def istft(spec: Tensor, length: int) -> Tensor:
    return torch.istft(spec, N_FFT, hop_length = HOP_LENGTH, win_length = WIN_LENGTH, window = HANN_WIN, length = length)

def wav_to_logmel(wav: Tensor, trim: bool = True) -> Tensor:
    wav = wav.float()
    wav = wav / wav.abs().max().clamp(min = 1e-6) * 0.9
    logmel = (MEL_FB @ stft(wav).abs()).clamp(min = 1e-5).log().T # (frames, n_mels)

    if trim and logmel.shape[0] > MIN_FRAMES:
        energy = logmel.amax(dim = -1)
        active = torch.nonzero(energy > (energy.max() - 4.), as_tuple = False).squeeze(-1)
        if active.numel() > 0:
            s = max(0, int(active[0].item()) - 1)
            e = min(logmel.shape[0], int(active[-1].item()) + 2)
            if e - s >= MIN_FRAMES:
                logmel = logmel[s:e]

    return logmel[:MAX_FRAMES].contiguous()

def logmel_to_wav(logmel: Tensor, n_iter: int = 64) -> Tensor:
    mel = logmel.detach().cpu().float().T.clamp(-12., 4.).exp().clamp(min = 1e-5) # (n_mels, frames)
    fb_t = MEL_FB.T
    mag = (fb_t @ mel).clamp(min = 1e-6)

    # Lee-Seung non-negative mel inversion
    for _ in range(30):
        mag = mag * ((fb_t @ mel) / (fb_t @ (MEL_FB @ mag)).clamp(min = 1e-8))

    # Fast Griffin-Lim phase reconstruction
    length = max(WIN_LENGTH, (mel.shape[-1] - 1) * HOP_LENGTH)
    gen = torch.Generator().manual_seed(0)
    prev = cur = mag * torch.exp(2j * math.pi * torch.rand(mag.shape, generator = gen))

    for _ in range(n_iter):
        cur = mag * torch.exp(1j * stft(istft(prev, length)).angle())
        prev = cur + 0.99 * (cur - prev)

    y = istft(cur, length)
    return y / y.abs().max().clamp(min = 1e-6) * 0.9

def save_wav(waveform: Tensor, path: Path, sample_rate: int = SAMPLE_RATE):
    pcm = (waveform.detach().cpu().clamp(-1., 1.) * 32767).to(torch.int16).numpy()
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(pcm.tobytes())

def save_spectrogram_grid(pairs: list[tuple[Tensor, Tensor]], path: Path):
    # real (top row) vs generated (bottom row) log-mel spectrograms
    h, w, pad = N_MELS, 48, 4
    canvas = np.full((2 * h + 3 * pad, len(pairs) * w + (len(pairs) + 1) * pad, 3), 24, dtype = np.uint8)

    def to_rgb(lm: Tensor) -> np.ndarray:
        t = lm.detach().cpu().float().T.flip(0)
        t = F.interpolate(t[None, None], size = (h, w), mode = 'bilinear', align_corners = False)[0, 0]
        v = ((t + 10.) / 10.5).clamp(0., 1.)
        rgb = torch.stack((
            v.pow(0.7),
            ((v - 0.25).clamp(min = 0.) / 0.75).pow(1.2),
            torch.sin(math.pi * v) * 0.85,
        ), dim = -1)
        return rgb.mul(255).clamp(0, 255).byte().numpy()

    for i, (real_lm, gen_lm) in enumerate(pairs):
        x = pad + i * (w + pad)
        canvas[pad : pad + h, x : x + w] = to_rgb(real_lm)
        canvas[2 * pad + h : 2 * pad + 2 * h, x : x + w] = to_rgb(gen_lm)

    Image.fromarray(canvas).save(path)

# dataset (FSDD: 3,000 recordings, 6 speakers x 10 digits; idx < 5 = held-out test split)

def ensure_fsdd_zip(root: Path) -> Path:
    root.mkdir(parents = True, exist_ok = True)
    zpath = root / 'fsdd.zip'
    if not zpath.exists():
        print(f'[data] downloading FSDD -> {zpath}', flush = True)
        urllib.request.urlretrieve(FSDD_URL, zpath)
    return zpath

class SpokenDigitsDataset(Dataset):
    def __init__(self, root: str = './data/fsdd', train: bool = True, use_speaker: bool = True):
        zpath = ensure_fsdd_zip(Path(root))
        self.use_speaker = use_speaker
        self.items: list[tuple[str, int, str, Tensor]] = []

        with zipfile.ZipFile(zpath) as zf:
            names = sorted(n for n in zf.namelist() if n.endswith('.wav') and '/recordings/' in n)
            for name in names:
                digit_s, speaker, idx_s = name.rsplit('/', 1)[-1][:-4].split('_')
                if train == (int(idx_s) < 5):
                    continue
                digit = int(digit_s)
                with wave.open(io.BytesIO(zf.read(name)), 'rb') as wf:
                    raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype = np.int16).astype(np.float32) / 32768.
                lm = wav_to_logmel(torch.from_numpy(raw), trim = True)
                label = format_label(speaker if use_speaker else None, digit)
                self.items.append((label, digit, speaker, lm))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        label, _, _, lm = self.items[idx]
        return [encode_text(label), ('speech', lm)]

# decoding helpers

def extract_decoded_order(items) -> tuple[int, ...]:
    seen_order, order = False, []
    for item in items:
        mtype = getattr(item, 'modality_type', None)
        if mtype == 'order':
            seen_order = True
        elif not seen_order:
            continue
        elif mtype == 'speech':
            order.append(1)
        elif is_tensor(item) and any(0 <= int(tok) < len(VOCAB) for tok in item.reshape(-1).tolist()):
            order.append(0)
    return tuple(order)

def extract_decoded_text_after_speech(items) -> str:
    seen_speech = False
    for item in items:
        if getattr(item, 'modality_type', None) == 'speech':
            seen_speech = True
        elif seen_speech and is_tensor(item):
            return decode_text(item.reshape(-1).tolist()).strip()
    return ''

def extract_decoded_speech(items) -> Tensor | None:
    for item in items:
        if getattr(item, 'modality_type', None) == 'speech':
            return item.tensor.detach().cpu()
    return None

# model

def build_model(
    dim: int = 256,
    depth: int = 6,
    heads: int = 4,
    attn_res_heads: int = 4,
    dropout: float = 0.1,
    modality_experts: bool = False,
    flash: bool = True,
) -> Transfusion:
    return Transfusion(
        num_text_tokens = len(VOCAB),
        block_causal = True,
        flash = flash,
        prob_uncond = 0.1,
        text_loss_weight = 2.0,
        fallback_to_default_shape_if_invalid = True,
        modality_experts = modality_experts,
        modalities = dict(
            order = Modality(num_tokens = 2, default_shape = (2,), num_dim = 1),
            speech = Modality(
                dim_latent = N_MELS,
                default_shape = (28,),
                num_dim = 1,
                add_pos_emb = True,
                normalize_latent = True,
            ),
        ),
        transformer = dict(
            dim = dim,
            depth = depth,
            heads = heads,
            dim_head = dim // heads,
            dropout = dropout,
            attn_res_heads = attn_res_heads,
        ),
    )

# eval

def mel_summary(lm: Tensor) -> Tensor:
    # 8-segment temporal mean-pooled log-mel descriptor for non-circular retrieval
    return F.adaptive_avg_pool1d(lm.detach().cpu().float().T[None], 8).flatten()

def eval_stt(
    model: Transfusion,
    items: list[tuple[str, int, str, Tensor]],
    use_speaker: bool,
    with_order: bool,
    eval_batch: int = 60,
    show: int = 0,
) -> dict[str, float]:
    exact = word_ok = spk_ok = ed_sum = char_sum = shown = 0
    prefix = [('order', tensor([1, 0]))] if with_order else []

    for start in range(0, len(items), eval_batch):
        chunk = items[start : start + eval_batch]
        outs = model.sample_many(
            [prefix + [('speech', lm)] for _, _, _, lm in chunk],
            max_length = 24,
            text_temperature = 0.,
            cfg_scale = 1.,
            return_without_prompt = False,
        )
        for (ref, digit, spk, _), out in zip(chunk, outs):
            pred = extract_decoded_text_after_speech(out)
            pred_spk, pred_word = parse_label(pred, use_speaker)
            exact += int(pred == ref)
            word_ok += int(pred_word == DIGIT_WORDS[digit])
            spk_ok += int(pred_spk == spk) if use_speaker else 0
            ed_sum += edit_distance(pred, ref)
            char_sum += len(ref)
            if shown < show:
                print(f'  [STT] ref={ref!r:18s} pred={pred!r:18s}', flush = True)
                shown += 1

    n = max(len(items), 1)
    return dict(exact = exact / n, word = word_ok / n, speaker = spk_ok / n, cer = ed_sum / max(char_sum, 1))

def eval_tts(
    model: Transfusion,
    test_ds: SpokenDigitsDataset,
    out_dir: Path,
    with_order: bool,
    cfg_scale: float,
    modality_steps: int,
    eval_batch: int,
):
    use_speaker = test_ds.use_speaker
    real_by_d, real_by_sd = defaultdict(list), defaultdict(list)
    for _, dig, spk, lm in test_ds.items:
        real_by_d[dig].append(lm)
        real_by_sd[(spk, dig)].append(lm)

    digit_centroids = {d: torch.stack([mel_summary(lm) for lm in lms]).mean(0) for d, lms in real_by_d.items()}
    sd_centroids = {k: torch.stack([mel_summary(lm) for lm in lms]).mean(0) for k, lms in real_by_sd.items()}

    specs = [(spk, d) for spk in (('george', 'lucas') if use_speaker else (None,)) for d in range(10)]
    prefix = [('order', tensor([0, 1]))] if with_order else []
    outs = model.sample_many(
        [prefix + [encode_text(format_label(spk, d))] for spk, d in specs],
        max_length = MAX_FRAMES + 16,
        modality_steps = modality_steps,
        text_temperature = 0.,
        cfg_scale = cfg_scale,
        return_without_prompt = True,
    )

    rt_items, spec_pairs, dur_errs = [], [], []
    nn_d = nn_sd = 0

    for (spk, d), out in zip(specs, outs):
        lm = extract_decoded_speech(out)
        if not exists(lm) or lm.shape[0] < 4:
            continue

        wav = logmel_to_wav(lm)
        rt_items.append((format_label(spk, d), d, spk or '', wav_to_logmel(wav, trim = False)))

        feat = mel_summary(lm)
        nn_d += int(min(digit_centroids, key = lambda k: (feat - digit_centroids[k]).pow(2).mean().item()) == d)
        ref_lms = real_by_sd[(spk, d)] if exists(spk) else real_by_d[d]
        if exists(spk):
            nn_sd += int(min(sd_centroids, key = lambda k: (feat - sd_centroids[k]).pow(2).mean().item()) == (spk, d))
        dur_errs.append(abs(lm.shape[0] - sum(r.shape[0] for r in ref_lms) / len(ref_lms)))

        if with_order:
            save_wav(wav, out_dir / (f'tts_{spk}_{DIGIT_WORDS[d]}.wav' if spk else f'tts_{DIGIT_WORDS[d]}.wav'))
            if spk in (None, 'george'):
                spec_pairs.append((ref_lms[0], lm))

    rt = eval_stt(model, rt_items, use_speaker, with_order = True, eval_batch = eval_batch, show = 6 if with_order else 0)
    tag = 'order=[0,1]' if with_order else 'unprefixed '
    nv = max(len(rt_items), 1)
    sd_s = f' 60-way_mel_NN={nn_sd}/{len(specs)}' if use_speaker else ''
    rt_spk = f' rt_spk={100. * rt["speaker"]:.0f}%' if use_speaker else ''
    print(
        f'[eval:TTS {tag}] valid={len(rt_items)}/{len(specs)} dur_MAE={sum(dur_errs) / nv:.1f}f | '
        f'10-way_mel_NN={nn_d}/{len(specs)}{sd_s} | wav->STT word={100. * rt["word"]:.0f}%{rt_spk}',
        flush = True
    )
    if with_order and spec_pairs:
        save_spectrogram_grid(spec_pairs, out_dir / 'tts_spectrograms.png')

@torch.no_grad()
def evaluate(
    model: Transfusion,
    test_ds: SpokenDigitsDataset,
    out_dir: Path,
    cfg_scale: float = 2.0,
    modality_steps: int = 32,
    eval_batch: int = 60,
):
    model.eval()
    out_dir.mkdir(parents = True, exist_ok = True)
    use_speaker = test_ds.use_speaker

    snorm = model.modality_normalizers[model.continuous_key_to_id['speech']]
    print(f'[welford] speech log-mel: mean={snorm.mean.mean().item():.2f} std={snorm.std.mean().item():.2f}', flush = True)

    # 1. order-controlled free decode

    for perm, name in (((0, 1), 'text -> speech'), ((1, 0), 'speech -> text')):
        outs = model.sample_many(
            [[('order', tensor(perm))] for _ in range(10)],
            max_length = 96, modality_steps = 16, text_temperature = 0.7, cfg_scale = 1., return_without_prompt = False,
        )
        hits = sum(int(extract_decoded_order(o) == perm) for o in outs)
        print(f'[eval:order] {perm} ({name:14s}): {hits}/10 ({100. * hits / 10:.0f}%)', flush = True)

    # 2. held-out STT (order-prefixed and order-free) + blindfold control

    for tag, with_order in (('order=[1,0]', True), ('unprefixed ', False)):
        m = eval_stt(model, test_ds.items, use_speaker, with_order = with_order, eval_batch = eval_batch, show = 6 if with_order else 0)
        spk_s = f' spk={100. * m["speaker"]:5.1f}%' if use_speaker else ''
        print(f'[eval:STT {tag}] exact={100. * m["exact"]:5.1f}% word={100. * m["word"]:5.1f}%{spk_s} CER={100. * m["cer"]:4.1f}% (n={len(test_ds)})', flush = True)

    gen = torch.Generator().manual_seed(123)
    mean_v, std_v = snorm.mean.detach().cpu(), snorm.std.detach().cpu()
    blind_items = [(lbl, dig, spk, torch.randn(lm.shape, generator = gen) * std_v + mean_v) for lbl, dig, spk, lm in test_ds.items[:60]]
    mb = eval_stt(model, blind_items, use_speaker, with_order = True, eval_batch = eval_batch)
    print(f'[eval:STT blindfold ] word={100. * mb["word"]:5.1f}% (chance=10.0%)', flush = True)

    # 3. free variable-length TTS (order-prefixed and order-free) + wav -> STT round-trip

    for with_order in (True, False):
        eval_tts(model, test_ds, out_dir, with_order, cfg_scale, modality_steps, eval_batch)

    print(f'[eval] saved wavs & spectrogram grid -> {out_dir}', flush = True)

# train

def make_mixed_batch(items, step: int, prob_order_prefix: float):
    # mix TTS ([0, 1]) and STT ([1, 0]) — plus order-prefixed and order-free items — in one batch
    batch = []
    for idx, item in enumerate(items):
        perm = PERMS[(step + idx) & 1]
        prefix = [('order', tensor(perm))] if random.random() < prob_order_prefix else []
        batch.append(prefix + [item[i] for i in perm])
    return batch

def train(
    steps: int = 4000,
    batch_size: int = 64,
    lr: float = 1e-3,
    dim: int = 256,
    depth: int = 6,
    heads: int = 4,
    attn_res_heads: int = 4,
    dropout: float = 0.1,
    modality_experts: bool = False,
    use_speaker: bool = True,
    prob_order_prefix: float = 0.5,
    flash: bool = True,
    amp: bool = True,
    cfg_scale: float = 2.0,
    seed: int = 42,
    out_dir: str = 'results/tts_stt',
):
    torch.manual_seed(seed)
    random.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    amp_dtype = torch.bfloat16 if device.type == 'cuda' else torch.float16
    amp_ctx = (lambda: torch.amp.autocast(device.type, dtype = amp_dtype)) if (amp and device.type in ('cuda', 'mps')) else nullcontext

    train_ds = SpokenDigitsDataset(train = True, use_speaker = use_speaker)
    test_ds = SpokenDigitsDataset(train = False, use_speaker = use_speaker)

    model = build_model(
        dim = dim,
        depth = depth,
        heads = heads,
        attn_res_heads = attn_res_heads,
        dropout = dropout,
        modality_experts = modality_experts,
        flash = flash,
    ).to(device)

    ema = model.create_ema(beta = 0.99, update_after_step = min(300, max(steps // 10, 1)), update_every = 1)
    params = list(model.parameters())
    iter_dl = cycle(model.create_dataloader(train_ds, batch_size = batch_size, shuffle = True))
    opt = AdamW(params, lr = lr, weight_decay = 1e-2)
    sched = CosineAnnealingLR(opt, T_max = steps, eta_min = 5e-5)

    print(
        f'[train] device={device} flash={flash} (attn={model.transformer.attn_backend}) amp={amp} '
        f'experts={model.expert_keys} attn_res_heads={attn_res_heads} speaker={use_speaker} '
        f'train={len(train_ds)} test={len(test_ds)} params={sum(p.numel() for p in params) / 1e6:.2f}M steps={steps}',
        flush = True
    )
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad()

        batch = make_mixed_batch(next(iter_dl), step, prob_order_prefix)

        with amp_ctx():
            loss = model(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        ema.update()

        if step == 1 or divisible_by(step, 500):
            print(f'[train] step {step:4d}/{steps} | loss={loss.item():.4f} | {time.perf_counter() - t0:.1f}s', flush = True)

    train_s = time.perf_counter() - t0
    print(f'[train] finished {steps} steps in {train_s:.1f}s ({train_s * 1000 / steps:.2f} ms/step)', flush = True)
    evaluate(ema.ema_model, test_ds, Path(out_dir), cfg_scale = cfg_scale)

if __name__ == '__main__':
    fire.Fire(train)
