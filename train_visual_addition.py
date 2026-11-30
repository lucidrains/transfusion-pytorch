# toy multimodal visual addition using handwritten MNIST digits (0..9 + 0..9 = 0..18)
#
# given two MNIST digit images and a mode token (`<text>` or `<image>`),
# a single Transfusion model learns to answer in either modality:
#
#   [mnist(a)] + [mnist(b)] = <text>  ->  digits of (a + b) + eos   (1 or 2 tokens)
#   [mnist(a)] + [mnist(b)] = <image> ->  [mnist(a + b)]            (16x16 for 0..9, 16x32 for 10..18)
#
# trained on MNIST train digits, evaluated on held-out MNIST test digits.
# converges to >90% held-out text accuracy in a few minutes on mps/cuda (zero extra deps).

import gzip
import random
import struct
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import tensor
from torch.nn import Module
from torch.utils.data import Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import rearrange
from loguru import logger

from transfusion_pytorch import Transfusion

logger.disable('transfusion_pytorch')  # quiet per-sample logs during batched eval

# constants

IMAGE_SIZE = 16
PATCH_SIZE = 4
LATENT_GRID = IMAGE_SIZE // PATCH_SIZE  # 4x4 tokens for 1-digit (16x16), 4x8 for 2-digit (16x32)

NUM_TRAIN_STEPS = 3_000
EVAL_EVERY = 500
BATCH_SIZE = 64
LEARNING_RATE = 1.5e-3
NUM_EVAL_SAMPLES = 100

# vocabulary: digits 0..9, plus four special tokens

PLUS_ID, EQ_ID, TEXT_ID, IMAGE_ID = 10, 11, 12, 13
NUM_TEXT_TOKENS = 14

MNIST_URL = 'https://ossci-datasets.s3.amazonaws.com/mnist/'
SHADES = ' ░▒▓█'

# helpers

def divisible_by(num, den):
    return (num % den) == 0

def cycle(dl):
    while True:
        yield from dl

def random_digit(bank, d: int):
    imgs = bank[d]
    return imgs[random.randrange(len(imgs))]

def number_to_tokens(n: int):
    return tensor([int(c) for c in str(n)], dtype = torch.long)

def number_to_image(bank, n: int):
    # 0..9 -> (1, 16, 16); 10..18 -> two MNIST digits side-by-side (1, 16, 32)
    return torch.cat([random_digit(bank, int(c)) for c in str(n)], dim = -1)

def make_prompt(img_a, img_b, mode_id: int):
    return [img_a, tensor([PLUS_ID]), img_b, tensor([EQ_ID, mode_id])]

def generated_tokens(sample):
    tail = sample[-1].tolist() if torch.is_tensor(sample[-1]) else []
    return tail[tail.index(TEXT_ID) + 1:] if TEXT_ID in tail else []

# mnist loading (reads ./data/MNIST/raw directly so torchvision is not required)

def load_idx(path: Path):
    raw = path.with_suffix('')
    if raw.exists():
        data = raw.read_bytes()
    else:
        with gzip.open(path, 'rb') as f:
            data = f.read()

    ndim = data[3]
    shape = struct.unpack(f'>{ndim}I', data[4 : 4 + 4 * ndim])
    return torch.frombuffer(bytearray(data[4 + 4 * ndim:]), dtype = torch.uint8).reshape(shape)

def load_mnist_by_digit(root = Path('./data/MNIST/raw'), train = True):
    root.mkdir(parents = True, exist_ok = True)
    prefix = 'train' if train else 't10k'

    files = [root / f'{prefix}-{kind}-idx{dim}-ubyte.gz' for kind, dim in (('images', 3), ('labels', 1))]
    for path in files:
        if not path.exists() and not path.with_suffix('').exists():
            print(f'downloading {path.name}...')
            urllib.request.urlretrieve(MNIST_URL + path.name, path)

    images = load_idx(files[0]).float().unsqueeze(1) / 255.
    images = F.interpolate(images, size = (IMAGE_SIZE, IMAGE_SIZE), mode = 'bilinear', align_corners = False)
    labels = load_idx(files[1]).long()

    return {d: images[labels == d] for d in range(10)}

# dataset

class MnistAdditionDataset(Dataset):
    def __init__(self, bank, num_items = 300_000):
        self.bank = bank
        self.num_items = num_items

    def __len__(self):
        return self.num_items

    def __getitem__(self, idx):
        a, b = random.randint(0, 9), random.randint(0, 9)
        want_image = random.random() < 0.5

        img_a = random_digit(self.bank, a)
        img_b = random_digit(self.bank, b)
        mode = IMAGE_ID if want_image else TEXT_ID
        answer = number_to_image(self.bank, a + b) if want_image else number_to_tokens(a + b)

        # (item, 0.) keeps prompt items clean and attended, with loss only on the answer

        return [
            (img_a, 0.),
            (tensor([PLUS_ID]), 0.),
            (img_b, 0.),
            (tensor([EQ_ID, mode]), 0.),
            answer,
        ]

# 4x4 patch encoder / decoder (1x16x16 <-> 16x4x4, and 1x16x32 <-> 16x4x8)

class PatchEncoder(Module):
    def forward(self, x):
        return rearrange(x, 'b 1 (h p1) (w p2) -> b (p1 p2) h w', p1 = PATCH_SIZE, p2 = PATCH_SIZE) * 2. - 1.

class PatchDecoder(Module):
    def forward(self, x):
        return ((rearrange(x, 'b (p1 p2) h w -> b 1 (h p1) (w p2)', p1 = PATCH_SIZE, p2 = PATCH_SIZE) + 1.) * 0.5).clamp(0., 1.)

# model

device = torch.device(
    'cuda' if torch.cuda.is_available() else
    'mps'  if torch.backends.mps.is_available() else
    'cpu'
)

model = Transfusion(
    num_text_tokens = NUM_TEXT_TOKENS,
    dim_latent = PATCH_SIZE ** 2,
    modality_default_shape = (LATENT_GRID, LATENT_GRID),
    modality_encoder = PatchEncoder(),
    modality_decoder = PatchDecoder(),
    channel_first_latent = True,
    add_pos_emb = True,
    modality_num_dim = 2,
    fallback_to_default_shape_if_invalid = True,
    text_loss_weight = 40.,   # balance 1-2 text answer tokens against 16x16 / 16x32 image flow targets
    prob_uncond = 0.,
    transformer = dict(
        dim = 128,
        depth = 4,
        dim_head = 32,
        heads = 4,
    )
).to(device)

ema_model = model.create_ema(update_every = 1)

# data & optimizer

train_bank = load_mnist_by_digit(train = True)
test_bank  = load_mnist_by_digit(train = False)

dataloader = model.create_dataloader(MnistAdditionDataset(train_bank), batch_size = BATCH_SIZE, shuffle = True)
iter_dl = cycle(dataloader)

optimizer = AdamW(model.parameters(), lr = LEARNING_RATE, weight_decay = 1e-2)
scheduler = CosineAnnealingLR(optimizer, NUM_TRAIN_STEPS, eta_min = 1e-4)

# held-out MNIST test sets for reproducible eval

rng = random.Random(42)

eval_items = [
    (a, b, test_bank[a][rng.randrange(len(test_bank[a]))], test_bank[b][rng.randrange(len(test_bank[b]))])
    for a, b in ((rng.randint(0, 9), rng.randint(0, 9)) for _ in range(NUM_EVAL_SAMPLES))
]

showcase_items = [
    (a, b, test_bank[a][i], test_bank[b][i])
    for i, (a, b) in enumerate(((1, 2), (3, 4), (7, 8), (9, 9)))
]

# evaluation

def to_ascii(img):
    idx = (img.squeeze(0).clamp(0., 1.) * (len(SHADES) - 1)).round().long()
    return '\n'.join(''.join(SHADES[i] * 2 for i in row) for row in idx.tolist())

@torch.no_grad()
def evaluate(step):
    # 1. text answers: exact [digits..., eos] match on held-out MNIST test digits

    text_prompts = [make_prompt(img_a, img_b, TEXT_ID) for _, _, img_a, img_b in eval_items]
    text_samples = ema_model.sample_many(text_prompts, max_length = 4, text_temperature = 0., cfg_scale = 1.)

    answers = [generated_tokens(s) for s in text_samples]
    targets = [[*number_to_tokens(a + b).tolist(), model.eos_id] for a, b, *_ in eval_items]

    correct_1d = [ans == tgt for (a, b, *_), ans, tgt in zip(eval_items, answers, targets) if a + b < 10]
    correct_2d = [ans == tgt for (a, b, *_), ans, tgt in zip(eval_items, answers, targets) if a + b >= 10]
    has_eos    = [ans[-1:] == [model.eos_id] for ans in answers]

    print(
        f'\n=== step {step} | held-out MNIST text: {sum(correct_1d) + sum(correct_2d)}/{len(eval_items)}'
        f' (1-digit: {sum(correct_1d)}/{len(correct_1d)},'
        f' 2-digit: {sum(correct_2d)}/{len(correct_2d)},'
        f' eos: {sum(has_eos)}/{len(eval_items)}) ==='
    )

    # 2. image answers: 1-digit (16x16) and 2-digit (16x32) decoded together in one batch

    image_prompts = [make_prompt(img_a, img_b, IMAGE_ID) for _, _, img_a, img_b in showcase_items]
    image_samples = ema_model.sample_many(
        image_prompts,
        max_length = 48,
        modality_steps = 24,
        text_temperature = 0.,
        cfg_scale = 1.,
        return_without_prompt = True,
    )

    sep = torch.full((1, IMAGE_SIZE, 1), 0.25)

    for (a, b, img_a, img_b), items in zip(showcase_items, image_samples):
        if not items:
            print(f'  {a} + {b} = {a + b}  (no image)')
            continue

        gen_img = items[0].tensor.cpu()
        strip = torch.cat((img_a, sep, img_b, sep, gen_img), dim = -1) if gen_img.shape[-2] == IMAGE_SIZE else gen_img

        print(f'\n  {a} + {b} = {a + b}  (image output, {gen_img.shape[-2]}x{gen_img.shape[-1]})')
        print(to_ascii(strip))

    print()

# train loop

print(f'training MNIST visual addition (0..9 + 0..9 = 0..18) on {device}...')

for step in range(1, NUM_TRAIN_STEPS + 1):
    loss = model(next(iter_dl))
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad()
    scheduler.step()
    ema_model.update()

    if divisible_by(step, 100):
        print(f'step {step:4d} | loss {loss.item():.3f}')

    if divisible_by(step, EVAL_EVERY):
        evaluate(step)
