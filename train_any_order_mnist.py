# any-order multimodal MNIST: order? | subset & permutation of {text, audio, image}
#
#   order: 2- or 3-token discrete permutation of {0: text, 1: audio, 2: image}
#   text:  discrete digit token (0..9)
#   audio: 16-frame pitch contour in raw Hz (~260..1320 Hz, decoded to .wav)
#   image: 28x28 MNIST digit in raw [0, 255] scale (4x4 patches -> 7x7 grid)
#
# audio and image each use an independent WelfordNormalizer (`normalize_latent = True`).
#
# usage:
#   uv run --extra examples train_any_order_mnist.py
#   uv run --extra examples train_any_order_mnist.py --self_flow=image
#   uv run --extra examples train_any_order_mnist.py --self_flow=audio,image
#   uv run --extra examples train_any_order_mnist.py --self_flow='{"image": 0.25, "audio": 0.5}'

from __future__ import annotations

from contextlib import nullcontext
import itertools
import random
import time
import wave
from pathlib import Path

import fire
import torch
from torch import Tensor, nn, tensor
from torch.distributions import Beta
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset
from einops import rearrange
import torchvision
import torchvision.transforms as T
from torchvision.utils import save_image

from transfusion_pytorch import Modality, SelfMaskedRepTraining, Transfusion

# constants

SAMPLE_RATE = 8000
AUDIO_SAMPLES = 2400
AUDIO_FRAMES = 16

DIGIT_FREQS = (261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25, 587.33, 659.25)
MODALITY_NAMES = ('text', 'audio', 'image')
ALL_PERMUTATIONS = tuple(itertools.permutations((0, 1, 2)))
PAIR_PERMUTATIONS = tuple(itertools.permutations((0, 1, 2), 2))

# helpers

def divisible_by(num, den):
    return (num % den) == 0

def cycle(dl):
    while True:
        yield from dl

def digit_to_audio(digit: int, jitter_hz: float = 0.) -> Tensor:
    f0 = DIGIT_FREQS[digit] + (random.uniform(-jitter_hz, jitter_hz) if jitter_hz > 0 else 0.)
    vibrato = 2. * torch.sin(2. * torch.pi * torch.linspace(0., 1., AUDIO_FRAMES))
    return torch.stack((f0 + vibrato, 2. * f0 + vibrato), dim = -1)

def save_contour_wav(contour_hz: Tensor, path: Path):
    f0 = float(contour_hz[:, 0].mean().clamp(100., 2000.))
    f1 = float(contour_hz[:, 1].mean().clamp(200., 3500.))
    t = torch.arange(AUDIO_SAMPLES, dtype = torch.float32) / SAMPLE_RATE
    env = torch.ones(AUDIO_SAMPLES)
    env[:128] = torch.linspace(0., 1., 128)
    env[-128:] = torch.linspace(1., 0., 128)
    sig = (0.65 * torch.sin(2. * torch.pi * f0 * t) + 0.30 * torch.sin(2. * torch.pi * f1 * t)) * env * 0.7

    pcm = (sig.clamp(-1., 1.) * 32767).to(torch.int16).cpu().numpy()
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(pcm.tobytes())

def nearest_digit(freq_hz: float) -> int:
    return min(range(10), key = lambda d: abs(DIGIT_FREQS[d] - freq_hz))

def extract_decoded_order(items) -> tuple[int, ...]:
    seen_order, order = False, []
    for item in items:
        mtype = getattr(item, 'modality_type', None)
        if mtype == 'order':
            seen_order = True
        elif not seen_order:
            continue
        elif mtype == 'audio':
            order.append(1)
        elif mtype == 'image':
            order.append(2)
        elif torch.is_tensor(item) and any(0 <= int(tok) < 10 for tok in item.reshape(-1).tolist()):
            order.append(0)
    return tuple(order)

def extract_tail_digit(items) -> int:
    last = items[-1]
    toks = (last if torch.is_tensor(last) else last.tensor).reshape(-1).tolist()
    # skip leading [eom] delimiter attached to the previous modality
    return next((int(tok) for tok in toks[1:] if 0 <= int(tok) < 10), -1)

def parse_self_flow_config(spec, mask_ratio: float) -> dict | None:
    if not spec or spec == 'none':
        return None
    if isinstance(spec, dict):
        return dict(dual_timestep_mask_ratio = spec)
    if spec is True or spec == 'all':
        return dict(modalities = None, dual_timestep_mask_ratio = mask_ratio)
    if isinstance(spec, str) and ',' in spec:
        spec = tuple(k.strip() for k in spec.split(',') if k.strip())
    return dict(modalities = spec, dual_timestep_mask_ratio = mask_ratio)

# encoders & dataset

class ImagePatchEncoder(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return rearrange(x, 'b 1 (h p1) (w p2) -> b (p1 p2) h w', p1 = 4, p2 = 4)

class ImagePatchDecoder(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return (rearrange(x, 'b (p1 p2) h w -> b 1 (h p1) (w p2)', p1 = 4, p2 = 4) / 255.).clamp(0., 1.)

class AnyOrderMnistDataset(Dataset):
    def __init__(self, root: str = './data/mnist', train: bool = True):
        self.mnist = torchvision.datasets.MNIST(root, train = train, download = True)
        self.train = train

    def __len__(self) -> int:
        return len(self.mnist)

    def __getitem__(self, idx: int):
        pil, label = self.mnist[idx]
        return [
            tensor([label], dtype = torch.long),
            ('audio', digit_to_audio(label, jitter_hz = 2. if self.train else 0.)),
            ('image', T.PILToTensor()(pil).float()),
        ]

def build_model(
    dim: int = 128,
    depth: int = 6,
    heads: int = 4,
    attn_res_heads: int = 1,
    modality_experts: bool | tuple[str, ...] | list[str] | dict = False,
    model_output_clean: bool = False,
    xm_candidates: int = 1,
    xm_antithetic_noise: bool = True,
    flash: bool = True,
) -> Transfusion:
    return Transfusion(
        num_text_tokens = 10,
        block_causal = True,
        model_output_clean = model_output_clean,
        xm_candidates = xm_candidates,
        xm_antithetic_noise = xm_antithetic_noise,
        flash = flash,
        prob_uncond = 0.1,
        text_loss_weight = 2.0,
        modality_experts = modality_experts,
        modalities = dict(
            order = Modality(num_tokens = 3, default_shape = (3,), num_dim = 1),
            audio = Modality(
                dim_latent = 2,
                default_shape = (AUDIO_FRAMES,),
                num_dim = 1,
                add_pos_emb = True,
                normalize_latent = True,
                time_dist = Beta(0.7, 2.0),
            ),
            image = Modality(
                dim_latent = 16,
                channel_first = True,
                default_shape = (7, 7),
                num_dim = 2,
                add_pos_emb = True,
                encoder = ImagePatchEncoder(),
                decoder = ImagePatchDecoder(),
                normalize_latent = True,
            ),
        ),
        transformer = dict(dim = dim, depth = depth, heads = heads, dim_head = dim // heads, attn_res_heads = attn_res_heads),
    )

# eval

@torch.no_grad()
def evaluate(model: Transfusion, test_ds: AnyOrderMnistDataset, out_dir: Path, num_eval: int = 40):
    model.eval()
    out_dir.mkdir(parents = True, exist_ok = True)

    audio_norm = model.modality_normalizers[model.continuous_key_to_id['audio']]
    image_norm = model.modality_normalizers[model.continuous_key_to_id['image']]
    print(f'[welford] audio (Hz):     mean={audio_norm.mean.squeeze(0).round(decimals = 1).tolist()} std={audio_norm.std.squeeze(0).round(decimals = 1).tolist()}')
    print(f'[welford] image (0..255): mean={image_norm.mean.mean().item():.1f} std={image_norm.std.mean().item():.1f}')

    # 1. order-controlled free decoding across all 6 triple permutations and all 6 pair permutations

    for label, perms, trials in (('triples', ALL_PERMUTATIONS, 3), ('pairs', PAIR_PERMUTATIONS, 2)):
        order_hits, total = 0, len(perms) * trials
        for perm in perms:
            hits = 0
            for trial in range(trials):
                out = model.sample_one(
                    [('order', tensor(perm, dtype = torch.long))],
                    max_length = 128,
                    text_temperature = 0.7 if trial > 0 else 0.,
                    modality_steps = 16,
                    cfg_scale = 1.0,
                    cache_kv = True,
                    return_without_prompt = False,
                )
                hits += int(extract_decoded_order(out) == perm)
            order_hits += hits
            names = ' -> '.join(MODALITY_NAMES[i] for i in perm)
            print(f'[order:{label:7s}] {str(perm):9s} ({names:24s}): {hits}/{trials}')

        print(f'[eval] order-controlled free decode ({label}): {order_hits}/{total} ({100. * order_hits / total:.0f}%)')

    # 2. text -> {image, audio} and audio -> {text, image}

    t2i_imgs, a2i_imgs, a2i_pair_imgs = [], [], []
    t2a_hits, a2t_hits, t2a_err = 0, 0, []

    for d in range(10):
        t2i = model.sample_one(
            [('order', tensor([0, 2, 1])), tensor([d], dtype = torch.long)],
            force_modality_at_start = ('image', (7, 7)),
            max_length = 49, modality_steps = 16, cfg_scale = 2.0, cache_kv = True, return_without_prompt = True,
        )[0].tensor.cpu()
        t2i_imgs.append(t2i)

        aud = model.sample_one(
            [('order', tensor([0, 1, 2])), tensor([d], dtype = torch.long)],
            force_modality_at_start = ('audio', (AUDIO_FRAMES,)),
            max_length = AUDIO_FRAMES, modality_steps = 16, cfg_scale = 2.0, cache_kv = True, return_without_prompt = True,
        )[0].tensor.cpu()
        hz = float(aud[:, 0].mean())
        t2a_hits += int(nearest_digit(hz) == d)
        t2a_err.append(abs(hz - DIGIT_FREQS[d]))
        save_contour_wav(aud, out_dir / f'text_to_audio_{d}.wav')

        aud_prompt = ('audio', digit_to_audio(d))
        out = model.sample_one(
            [('order', tensor([1, 0, 2])), aud_prompt],
            max_length = 1, text_temperature = 0., cache_kv = True, return_without_prompt = False,
        )
        a2t_hits += int(extract_tail_digit(out) == d)

        for order_perm, dest in (([1, 2, 0], a2i_imgs), ([1, 2], a2i_pair_imgs)):
            a2i = model.sample_one(
                [('order', tensor(order_perm)), aud_prompt],
                force_modality_at_start = ('image', (7, 7)),
                max_length = 49, modality_steps = 16, cfg_scale = 1.0, cache_kv = True, return_without_prompt = True,
            )[0].tensor.cpu()
            dest.append(a2i)

    save_image(torch.stack(t2i_imgs), out_dir / 'text_to_image.png', nrow = 10)
    save_image(torch.stack((*a2i_imgs, *a2i_pair_imgs)), out_dir / 'audio_to_image.png', nrow = 10)

    # 3. image -> {text, audio} and order-free (audio + image) -> text

    i2t_hits = i2a_hits = ai2t_hits = 0
    i2a_err = []

    for i in range(num_eval):
        label_t, (_, raw_aud), (_, raw_img) = test_ds[i]
        d = int(label_t.item())

        out = model.sample_one(
            [('order', tensor([2, 0, 1])), ('image', raw_img)],
            max_length = 1, text_temperature = 0., cache_kv = True, return_without_prompt = False,
        )
        i2t_hits += int(extract_tail_digit(out) == d)

        aud = model.sample_one(
            [('order', tensor([2, 1, 0])), ('image', raw_img)],
            force_modality_at_start = ('audio', (AUDIO_FRAMES,)),
            max_length = AUDIO_FRAMES, modality_steps = 16, cfg_scale = 1.0, cache_kv = True, return_without_prompt = True,
        )[0].tensor.cpu()
        hz = float(aud[:, 0].mean())
        i2a_hits += int(nearest_digit(hz) == d)
        i2a_err.append(abs(hz - DIGIT_FREQS[d]))

        prompt = [('audio', raw_aud), ('image', raw_img)] if divisible_by(i, 2) else [('image', raw_img), ('audio', raw_aud)]
        out = model.sample_one(prompt, max_length = 1, text_temperature = 0., cache_kv = True, return_without_prompt = False)
        ai2t_hits += int(extract_tail_digit(out) == d)

    print(f'[eval] text  -> audio:      {t2a_hits}/10 ({sum(t2a_err) / len(t2a_err):.1f} Hz MAE)')
    print(f'[eval] audio -> text:       {a2t_hits}/10')
    print(f'[eval] image -> text:       {i2t_hits}/{num_eval} ({100. * i2t_hits / num_eval:.0f}%)')
    print(f'[eval] image -> audio:      {i2a_hits}/{num_eval} ({100. * i2a_hits / num_eval:.0f}%, {sum(i2a_err) / len(i2a_err):.1f} Hz MAE)')
    print(f'[eval] audio+image -> text: {ai2t_hits}/{num_eval} ({100. * ai2t_hits / num_eval:.0f}%)')
    print(f'[eval] saved grids & wavs -> {out_dir}')

# train

def train(
    steps: int = 4000,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    dim: int = 128,
    depth: int = 6,
    heads: int = 4,
    attn_res_heads: int = 1,
    prob_order_prefix: float = 0.5,
    prob_pair_subset: float = 0.35,
    modality_experts: bool | tuple[str, ...] | list[str] | dict = False,
    model_output_clean: bool = False,
    xm_candidates: int = 1,
    xm_antithetic_noise: bool = True,
    self_flow: bool | str | tuple[str, ...] | list[str] | dict[str, float] = False,
    self_flow_mask_ratio: float = 0.25,
    self_flow_weight: float = 0.8,
    flash: bool = True,
    amp: bool = False,
    seed: int = 42,
    eval_every: int = 0,
    out_dir: str = 'results/any_order_mnist',
):
    torch.manual_seed(seed)
    random.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    amp_dtype = torch.bfloat16 if device.type == 'cuda' else torch.float16
    amp_ctx = (lambda: torch.amp.autocast(device.type, dtype = amp_dtype)) if (amp and device.type in ('cuda', 'mps')) else nullcontext

    train_ds = AnyOrderMnistDataset(train = True)
    test_ds = AnyOrderMnistDataset(train = False)
    model = build_model(
        dim = dim,
        depth = depth,
        heads = heads,
        attn_res_heads = attn_res_heads,
        modality_experts = modality_experts,
        model_output_clean = model_output_clean,
        xm_candidates = xm_candidates,
        xm_antithetic_noise = xm_antithetic_noise,
        flash = flash,
    ).to(device)

    sf_cfg = parse_self_flow_config(self_flow, self_flow_mask_ratio)
    wrapper = SelfMaskedRepTraining(
        model,
        rep_loss_weight = self_flow_weight,
        ema_beta = 0.99,
        **sf_cfg,
    ).to(device) if sf_cfg else None

    ema = wrapper.teacher if wrapper else model.create_ema(beta = 0.99, update_after_step = 300, update_every = 1)
    train_params = list((wrapper or model).parameters())

    iter_dl = cycle(model.create_dataloader(train_ds, batch_size = batch_size, shuffle = True))
    opt = AdamW(train_params, lr = lr, weight_decay = 1e-4)
    sched = CosineAnnealingLR(opt, T_max = steps, eta_min = 1e-4)

    print(f'[train] device={device} flash={flash} (attn={model.transformer.attn_backend}) attn_res_heads={attn_res_heads} amp={amp} experts={model.expert_keys} xm={xm_candidates} (anti={xm_antithetic_noise}) self_flow={self_flow} pair_prob={prob_pair_subset} params={sum(p.numel() for p in train_params) / 1e6:.2f}M steps={steps}', flush = True)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad()

        perm = random.choice(PAIR_PERMUTATIONS if random.random() < prob_pair_subset else ALL_PERMUTATIONS)
        prefix = [('order', tensor(perm, dtype = torch.long))] if random.random() < prob_order_prefix else []
        batch = [prefix + [item[i] for i in perm] for item in next(iter_dl)]

        with amp_ctx():
            loss, extra_losses = wrapper(batch) if wrapper else (model(batch), None)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.)
        opt.step()
        sched.step()
        ema.update()

        if step == 1 or divisible_by(step, 400):
            extra = f' (base={extra_losses[0].item():.4f} rep={extra_losses[1].item():.4f})' if extra_losses else ''
            print(f'[train] step {step:4d}/{steps} | loss={loss.item():.4f}{extra} | {time.perf_counter() - t0:.1f}s', flush = True)

        if eval_every > 0 and step < steps and divisible_by(step, eval_every):
            evaluate(ema.ema_model, test_ds, Path(out_dir) / f'step_{step}')

    evaluate(ema.ema_model, test_ds, Path(out_dir))

if __name__ == '__main__':
    fire.Fire(train)
