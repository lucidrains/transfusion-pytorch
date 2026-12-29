from shutil import rmtree
from pathlib import Path

import torch
from torch import tensor, nn
from torch.nn import Module
from torch.utils.data import Dataset
from torch.optim import Adam

from einops import rearrange

import torchvision

from transfusion_pytorch import Generate, ImageCodec, Modality, ModalitySample, TextCodec, Transfusion

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

rmtree('./results', ignore_errors = True)
results_folder = Path('./results')
results_folder.mkdir(exist_ok = True, parents = True)

# constants

IMAGE_AFTER_TEXT = False
NUM_TRAIN_STEPS = 20_000
SAMPLE_EVERY = 500

# functions

def divisible_by(num, den):
    return (num % den) == 0

# encoder / decoder

class Encoder(Module):
    def forward(self, x):
        x = rearrange(x, '... 1 (h p1) (w p2) -> ... (p1 p2) h w', p1 = 2, p2 = 2)
        return x * 2 - 1

class Decoder(Module):
    def forward(self, x):
        x = rearrange(x, '... (p1 p2) h w -> ... 1 (h p1) (w p2)', p1 = 2, p2 = 2, h = 14)
        return ((x + 1) * 0.5).clamp(min = 0., max = 1.)

model = Transfusion(
    text_codec = TextCodec(encode = lambda s: [int(s)], decode = lambda t: ''.join(map(str, t.tolist())), num_tokens = 10),
    modalities = dict(
        image = Modality(
            dim_latent = 4,
            channel_first = True,
            default_shape = (14, 14),
            num_dim = 2,
            encoder = Encoder(),
            decoder = Decoder(),
            pre_post_enc_dec = (
                nn.Conv2d(4, 64, 3, 2, 1),
                nn.ConvTranspose2d(64, 4, 3, 2, 1, output_padding = 1),
            ),
            add_pos_emb = True,
            codec = ImageCodec(mode = 'L'),
        )
    ),
    transformer = dict(
        dim = 64,
        depth = 4,
        dim_head = 32,
        heads = 8,
    )
).to(device)

ema_model = model.create_ema()

class MnistDataset(Dataset):
    def __init__(self):
        self.mnist = torchvision.datasets.MNIST(
            './data/mnist',
            download = True
        )

    def __len__(self):
        return len(self.mnist)

    def __getitem__(self, idx):
        pil, label = self.mnist[idx]
        img = model.encode(pil)
        return ModalitySample.of(tensor(label), ('image', img)) if IMAGE_AFTER_TEXT else ModalitySample.of(('image', img), tensor(label))

def cycle(iter_dl):
    while True:
        for batch in iter_dl:
            yield batch

dataset = MnistDataset()
dataloader = model.create_dataloader(dataset, batch_size = 16, shuffle = True)

iter_dl = cycle(dataloader)

optimizer = Adam(model.parameters(), lr = 3e-4)

# train loop

for step in range(1, NUM_TRAIN_STEPS + 1):
    model.train()

    loss = model(next(iter_dl))
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)

    optimizer.step()
    optimizer.zero_grad()

    ema_model.update()

    print(f'{step}: {loss.item():.3f}')

    # eval

    if divisible_by(step, SAMPLE_EVERY):
        one_digit = Generate('text', min_tokens = 1, max_tokens = 1)
        if IMAGE_AFTER_TEXT:
            label, img = ema_model.sample(output_modality = [one_digit, 'image'])
        else:
            img, label = ema_model.sample(output_modality = ['image', one_digit])
        img.save(results_folder / f'{step}.{label}.png')
