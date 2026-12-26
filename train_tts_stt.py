# joint TTS + STT in a single Transfusion model on Free Spoken Digit Dataset (FSDD)
#
#   order:  2-token discrete permutation of {0: text, 1: speech}
#             [0, 1] -> TTS (text -> speech)
#             [1, 0] -> STT (speech -> text)
#   text:   character-level transcript, e.g. "george: seven" (or "seven" with --use_speaker=False)
#   speech: variable-length 64-bin log-mel spectrogram (8 kHz, hop 128), synthesized to .wav via
#           non-negative mel inversion + Fast Griffin-Lim (pure PyTorch, no torchaudio / librosa)
#
# every training batch mixes both TTS and STT samples (and order-prefixed / order-free samples)
# together in a single forward pass; Transfusion's modality processor handles the mixed layouts.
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
from contextlib import nullcontext
from pathlib import Path

import fire
import numpy as np
import torch
from PIL import Image
from torch import Tensor, tensor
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
MAX_FRAMES = 64
MIN_FRAMES = 8

DIGIT_WORDS = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine')
VOCAB = ' abcdefghijklmnopqrstuvwxyz:'
CHAR_TO_ID = {c: i for i, c in enumerate(VOCAB)}
PERMS = ((0, 1), (1, 0)) # (0, 1) = TTS, (1, 0) = STT

# helpers

def divisible_by(num: int, den: int) -> bool:
    return (num % den) == 0

def cycle(dl):
    while True:
        yield from dl

def encode_text(text: str) -> Tensor:
    return tensor([CHAR_TO_ID[c] for c in text], dtype = torch.long)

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

def _make_mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = 40.0,
    fmax: float = 4000.0
) -> Tensor:
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    hz_pts = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(fft_freqs)), dtype = np.float32)

    for i in range(n_mels):
        lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        fb[i] = np.maximum(0.0, np.minimum((fft_freqs - lo) / max(mid - lo, 1e-8), (hi - fft_freqs) / max(hi - mid, 1e-8)))

    fb *= 2.0 / np.maximum(hz_pts[2:] - hz_pts[:-2], 1e-8)[:, None]
    return torch.from_numpy(fb)

MEL_FB = _make_mel_filterbank()
HANN_WIN = torch.hann_window(WIN_LENGTH)

def wav_to_logmel(wav: Tensor, trim: bool = True) -> Tensor:
    wav = wav.float()
    wav = wav / wav.abs().max().clamp(min = 1e-6) * 0.9
    spec = torch.stft(wav, N_FFT, hop_length = HOP_LENGTH, win_length = WIN_LENGTH, window = HANN_WIN, return_complex = True).abs()
    logmel = (MEL_FB @ spec).clamp(min = 1e-5).log().T # (frames, n_mels)

    if trim and logmel.shape[0] > MIN_FRAMES:
        energy = logmel.amax(dim = -1)
        active = torch.nonzero(energy > (energy.max() - 4.0), as_tuple = False).squeeze(-1)
        if active.numel() > 0:
            s = max(0, int(active[0].item()) - 1)
            e = min(logmel.shape[0], int(active[-1].item()) + 2)
            if e - s >= MIN_FRAMES:
                logmel = logmel[s:e]

    return logmel[:MAX_FRAMES].contiguous()

def logmel_to_wav(logmel: Tensor, n_iter: int = 64) -> Tensor:
    mel = logmel.detach().cpu().float().T.clamp(-12.0, 4.0).exp().clamp(min = 1e-5) # (n_mels, frames)
    fb_t = MEL_FB.T
    mag = (fb_t @ mel).clamp(min = 1e-6)

    # Lee-Seung non-negative mel inversion avoids negative-sidelobe ringing
    for _ in range(30):
        mag = mag * ((fb_t @ mel) / (fb_t @ (MEL_FB @ mag)).clamp(min = 1e-8))

    # Fast Griffin-Lim phase reconstruction (momentum = 0.99)
    length = max(WIN_LENGTH, (mel.shape[-1] - 1) * HOP_LENGTH)
    gen = torch.Generator().manual_seed(0)
    angles = torch.exp(2j * math.pi * torch.rand(mag.shape, generator = gen))
    prev = cur = mag * angles

    for _ in range(n_iter):
        y = torch.istft(prev, N_FFT, hop_length = HOP_LENGTH, win_length = WIN_LENGTH, window = HANN_WIN, length = length)
        stft = torch.stft(y, N_FFT, hop_length = HOP_LENGTH, win_length = WIN_LENGTH, window = HANN_WIN, return_complex = True)
        cur = mag * torch.exp(1j * stft.angle())
        prev = cur + 0.99 * (cur - prev)

    y = torch.istft(cur, N_FFT, hop_length = HOP_LENGTH, win_length = WIN_LENGTH, window = HANN_WIN, length = length)
    return y / y.abs().max().clamp(min = 1e-6) * 0.9

def save_wav(waveform: Tensor, path: Path, sample_rate: int = SAMPLE_RATE):
    pcm = (waveform.detach().cpu().clamp(-1.0, 1.0) * 32767).to(torch.int16).numpy()
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(pcm.tobytes())

def save_spectrogram_grid(pairs: list[tuple[Tensor, Tensor]], path: Path):
    # render real (top row) vs generated (bottom row) log-mel spectrograms side by side
    h, w, pad = N_MELS, 48, 4
    n = len(pairs)
    canvas = np.full((2 * h + 3 * pad, n * w + (n + 1) * pad, 3), 24, dtype = np.uint8)

    def to_rgb(lm: Tensor) -> np.ndarray:
        t = lm.detach().cpu().float().T.flip(0) # high freq on top
        t = torch.nn.functional.interpolate(t[None, None], size = (h, w), mode = 'bilinear', align_corners = False)[0, 0]
        v = ((t + 10.0) / 10.5).clamp(0.0, 1.0).numpy()
        # simple inferno-ish colormap
        r = np.clip(255 * np.power(v, 0.7), 0, 255)
        g = np.clip(255 * np.power(np.maximum(v - 0.25, 0.0) / 0.75, 1.2), 0, 255)
        b = np.clip(255 * np.sin(np.pi * v) * 0.85, 0, 255)
        return np.stack((r, g, b), axis = -1).astype(np.uint8)

    for i, (real_lm, gen_lm) in enumerate(pairs):
        x0 = pad + i * (w + pad)
        canvas[pad : pad + h, x0 : x0 + w] = to_rgb(real_lm)
        canvas[2 * pad + h : 2 * pad + 2 * h, x0 : x0 + w] = to_rgb(gen_lm)

    Image.fromarray(canvas).save(path)

# dataset (FSDD: 3,000 real human recordings, 6 speakers x 10 digits; idx < 5 = held-out test split)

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
                is_test = int(idx_s) < 5
                if train == is_test:
                    continue
                digit = int(digit_s)
                with wave.open(io.BytesIO(zf.read(name)), 'rb') as wf:
                    raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype = np.int16).astype(np.float32) / 32768.0
                lm = wav_to_logmel(torch.from_numpy(raw), trim = True)
                label = f'{speaker}: {DIGIT_WORDS[digit]}' if use_speaker else DIGIT_WORDS[digit]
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
        elif torch.is_tensor(item) and any(0 <= int(tok) < len(VOCAB) for tok in item.reshape(-1).tolist()):
            order.append(0)
    return tuple(order)

def extract_decoded_text_after_speech(items) -> str:
    seen_speech = False
    for item in items:
        if getattr(item, 'modality_type', None) == 'speech':
            seen_speech = True
        elif seen_speech and torch.is_tensor(item):
            return decode_text(item.reshape(-1).tolist()).strip()
    return ''

def extract_decoded_speech(items) -> Tensor | None:
    for item in items:
        if getattr(item, 'modality_type', None) == 'speech':
            return item.tensor.detach().cpu()
    return None

def parse_label(text: str, use_speaker: bool) -> tuple[str | None, str]:
    if use_speaker and ':' in text:
        spk, word = text.split(':', 1)
        return spk.strip(), word.strip()
    return None, text.strip()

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

def _mel_summary(lm: Tensor) -> Tensor:
    # 8-segment temporal mean-pooled log-mel descriptor for non-circular TTS retrieval check
    t = lm.detach().cpu().float().T[None] # (1, n_mels, frames)
    return torch.nn.functional.adaptive_avg_pool1d(t, 8).flatten()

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

    # 1. order-controlled free decode ([0, 1] -> TTS, [1, 0] -> STT)

    for perm, name in (((0, 1), 'text -> speech'), ((1, 0), 'speech -> text')):
        prompts = [[('order', tensor(perm, dtype = torch.long))] for _ in range(10)]
        outs = model.sample_many(
            prompts, max_length = 96, modality_steps = 16,
            text_temperature = 0.7, cfg_scale = 1.0, return_without_prompt = False,
        )
        hits = sum(int(extract_decoded_order(o) == perm) for o in outs)
        print(f'[eval:order] {perm} ({name:14s}): {hits}/10 ({100. * hits / 10:.0f}%)', flush = True)

    # 2. STT on ALL 300 held-out test recordings (both order-prefixed and order-free)

    def run_stt(items_subset: list[tuple[str, int, str, Tensor]], with_order: bool, show_samples: int = 0) -> dict[str, float]:
        exact = word_ok = spk_ok = ed_sum = char_sum = 0
        shown = 0
        for start in range(0, len(items_subset), eval_batch):
            chunk = items_subset[start : start + eval_batch]
            prompts = [
                ([('order', tensor([1, 0], dtype = torch.long))] if with_order else []) + [('speech', lm)]
                for _, _, _, lm in chunk
            ]
            outs = model.sample_many(
                prompts, max_length = 24, text_temperature = 0., cfg_scale = 1.0, return_without_prompt = False,
            )
            for (ref_label, digit, spk, _), out in zip(chunk, outs):
                pred = extract_decoded_text_after_speech(out)
                pred_spk, pred_word = parse_label(pred, use_speaker)
                exact += int(pred == ref_label)
                word_ok += int(pred_word == DIGIT_WORDS[digit])
                spk_ok += int(pred_spk == spk) if use_speaker else 0
                ed_sum += edit_distance(pred, ref_label)
                char_sum += len(ref_label)
                if shown < show_samples:
                    print(f'  [STT sample] ref={ref_label!r:18s} pred={pred!r:18s}', flush = True)
                    shown += 1
        n = len(items_subset)
        return dict(exact = exact / n, word = word_ok / n, speaker = spk_ok / n, cer = ed_sum / max(char_sum, 1))

    for tag, with_order in (('order=[1,0]', True), ('unprefixed ', False)):
        m = run_stt(test_ds.items, with_order = with_order, show_samples = 6 if with_order else 0)
        spk_s = f' spk={100.*m["speaker"]:5.1f}%' if use_speaker else ''
        print(f'[eval:STT {tag}] exact={100.*m["exact"]:5.1f}% word={100.*m["word"]:5.1f}%{spk_s} CER={100.*m["cer"]:4.1f}% (n={len(test_ds)})', flush = True)

    # 3. blindfold falsification control (replace audio with matched-stats noise -> must drop to ~chance)

    g = torch.Generator().manual_seed(123)
    mean_v, std_v = snorm.mean.detach().cpu(), snorm.std.detach().cpu()
    blind_items = [
        (lbl, dig, spk, torch.randn(lm.shape, generator = g) * std_v + mean_v)
        for lbl, dig, spk, lm in test_ds.items[:60]
    ]
    mb = run_stt(blind_items, with_order = True)
    print(f'[eval:STT blindfold ] word={100.*mb["word"]:5.1f}% (chance=10.0%)', flush = True)

    # 4. TTS: free variable-length synthesis (no forced length) across speakers & all 10 digits

    # build non-circular real test-set centroids per (speaker, digit) and per digit
    real_by_sd: dict[tuple[str, int], list[Tensor]] = {}
    real_by_d: dict[int, list[Tensor]] = {}
    for _, dig, spk, lm in test_ds.items:
        real_by_sd.setdefault((spk, dig), []).append(lm)
        real_by_d.setdefault(dig, []).append(lm)
    digit_centroids = {d: torch.stack([_mel_summary(lm) for lm in lms]).mean(dim = 0) for d, lms in real_by_d.items()}
    sd_centroids = {k: torch.stack([_mel_summary(lm) for lm in lms]).mean(dim = 0) for k, lms in real_by_sd.items()}

    tts_speakers = ('george', 'lucas') if use_speaker else (None,)
    tts_specs = [(spk, d) for spk in tts_speakers for d in range(10)]

    for tag, with_order in (('order=[0,1]', True), ('unprefixed ', False)):
        prompts = [
            ([('order', tensor([0, 1], dtype = torch.long))] if with_order else [])
            + [encode_text(f'{spk}: {DIGIT_WORDS[d]}' if spk else DIGIT_WORDS[d])]
            for spk, d in tts_specs
        ]
        outs = model.sample_many(
            prompts, max_length = MAX_FRAMES + 16, modality_steps = modality_steps,
            text_temperature = 0., cfg_scale = cfg_scale, return_without_prompt = True,
        )

        gen_mels, valid_specs, spec_pairs, dur_errs = [], [], [], []
        nn_digit_ok = nn_sd_ok = 0

        for (spk, d), out in zip(tts_specs, outs):
            lm = extract_decoded_speech(out)
            if lm is None or lm.shape[0] < 4:
                continue
            wav = logmel_to_wav(lm)
            lm_rt = wav_to_logmel(wav, trim = False)
            gen_mels.append(lm_rt)
            valid_specs.append((spk, d))

            # non-circular nearest-centroid match on real held-out test spectrograms
            feat = _mel_summary(lm)
            pred_d = min(digit_centroids, key = lambda k: (feat - digit_centroids[k]).pow(2).mean().item())
            nn_digit_ok += int(pred_d == d)
            if spk is not None:
                pred_sd = min(sd_centroids, key = lambda k: (feat - sd_centroids[k]).pow(2).mean().item())
                nn_sd_ok += int(pred_sd == (spk, d))
                ref_lms = real_by_sd[(spk, d)]
            else:
                ref_lms = real_by_d[d]
            dur_errs.append(abs(lm.shape[0] - sum(r.shape[0] for r in ref_lms) / len(ref_lms)))

            if with_order:
                fname = f'tts_{spk}_{DIGIT_WORDS[d]}.wav' if spk else f'tts_{DIGIT_WORDS[d]}.wav'
                save_wav(wav, out_dir / fname)
                if spk in (None, 'george'):
                    spec_pairs.append((ref_lms[0], lm))

        # full waveform round-trip: synthesized .wav -> re-computed log-mel -> same model's STT
        rt_items = [
            (f'{spk}: {DIGIT_WORDS[d]}' if spk else DIGIT_WORDS[d], d, spk or '', lm_rt)
            for (spk, d), lm_rt in zip(valid_specs, gen_mels)
        ]
        rt = run_stt(rt_items, with_order = True, show_samples = 6 if with_order else 0) if rt_items else dict(exact = 0., word = 0., speaker = 0., cer = 1.)
        nv = max(len(valid_specs), 1)
        sd_s = f' 60-way_mel_NN={nn_sd_ok}/{len(tts_specs)}' if use_speaker else ''
        rt_spk = f' rt_spk={100.*rt["speaker"]:.0f}%' if use_speaker else ''
        print(
            f'[eval:TTS {tag}] valid={len(valid_specs)}/{len(tts_specs)} '
            f'dur_MAE={sum(dur_errs)/nv:.1f}f | 10-way_mel_NN={nn_digit_ok}/{len(tts_specs)}{sd_s} | '
            f'wav->STT word={100.*rt["word"]:.0f}%{rt_spk}',
            flush = True
        )
        if with_order and spec_pairs:
            save_spectrogram_grid(spec_pairs, out_dir / 'tts_spectrograms.png')

    print(f'[eval] saved wavs & spectrogram grid -> {out_dir}', flush = True)

# train

def make_mixed_batch(items, step: int, prob_order_prefix: float):
    # mix TTS ([0, 1]) and STT ([1, 0]) — plus order-prefixed and order-free items — in the same batch
    batch = []
    for idx, item in enumerate(items):
        perm = PERMS[(step + idx) & 1]
        prefix = [('order', tensor(perm, dtype = torch.long))] if random.random() < prob_order_prefix else []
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
        f'train={len(train_ds)} test={len(test_ds)} params={sum(p.numel() for p in params)/1e6:.2f}M steps={steps}',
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
