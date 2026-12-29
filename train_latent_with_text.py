from shutil import rmtree
from pathlib import Path

import torch
from torch import nn
from torch.nn import Module
from torch.utils.data import Dataset
from torch.optim import Adam

from transfusion_pytorch import ImageCodec, TextCodec, Transfusion, print_modality_sample

# hf related

from datasets import load_dataset
from diffusers.models import AutoencoderKL

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

vae = AutoencoderKL.from_pretrained("./path/to/your/autoencoder", subfolder = "vae")

class Encoder(Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, image):
        with torch.no_grad():
            latent = self.vae.encode(image * 2 - 1)

        return 0.18215 * latent.latent_dist.sample()

class Decoder(Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, latents):
        latents = (1 / 0.18215) * latents

        with torch.no_grad():
            image = self.vae.decode(latents).sample

        return (image / 2 + 0.5).clamp(0, 1)

# results folder

rmtree('./results', ignore_errors = True)
results_folder = Path('./results')
results_folder.mkdir(exist_ok = True, parents = True)

# constants

SAMPLE_EVERY = 100

with open("./data/flowers/labels.txt", "r") as file:
    content = file.read()

LABELS_TEXT = content.split('\n')

# functions

def divisible_by(num, den):
    return (num % den) == 0

def safe_filename(text: str) -> str:
    return ''.join(c if c.isprintable() and c not in '/\\' else '_' for c in text).strip() or 'uncond'

# encoder / decoder

model = Transfusion(
    num_text_tokens = 256,
    dim_latent = 4,
    channel_first_latent = True,
    modality_default_shape = (8, 8),
    modality_encoder = Encoder(vae),
    modality_decoder = Decoder(vae),
    pre_post_transformer_enc_dec = (
        nn.Conv2d(4, 128, 3, 2, 1),
        nn.ConvTranspose2d(128, 4, 3, 2, 1, output_padding = 1),
    ),
    add_pos_emb = False,
    modality_num_dim = 2,
    reconstruction_loss_weight = 0.1,
    transformer = dict(
        dim = 128,
        depth = 8,
        dim_head = 64,
        heads = 8,
    )
).to(device)

ema_model = model.create_ema(0.9)

schema = model.sample_schema(
    codecs = {
        'text': TextCodec(num_tokens = 256),
        0: ImageCodec(size = (128, 128))
    }
)

class FlowersDataset(Dataset):
    def __init__(self):
        self.ds = load_dataset("nelorth/oxford-flowers")['train']

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        row = self.ds[idx]
        return schema.from_dict({'text': LABELS_TEXT[row['label']], 0: row['image']})

def cycle(iter_dl):
    while True:
        for batch in iter_dl:
            yield batch

dataset = FlowersDataset()

dataloader = model.create_dataloader(dataset, batch_size = 4, shuffle = True)

iter_dl = cycle(dataloader)

optimizer = Adam(model.parameters(), lr = 8e-4)

# train loop

for step in range(1, 100_000 + 1):

    for _ in range(4):
        loss = model.forward(next(iter_dl))
        (loss / 4).backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)

    optimizer.step()
    optimizer.zero_grad()

    ema_model.update()

    print(f'{step}: {loss.item():.3f}')

    if divisible_by(step, SAMPLE_EVERY):
        sample = ema_model.sample()
        print_modality_sample(sample)

        image = sample.first(0, default = None)
        if image is None:
            continue

        text = safe_filename(schema.fields['text'].decode(sample.text))
        schema.fields[0].save_file(image, results_folder / f'{step}.{text}.png')
