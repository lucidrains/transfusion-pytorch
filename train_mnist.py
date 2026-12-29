import random
from shutil import rmtree
from pathlib import Path

from torch import tensor
from torch.nn import Module
from torch.utils.data import Dataset
from torch.optim import Adam

from einops import rearrange

import torchvision

from transfusion_pytorch import Generate, ImageCodec, Modality, ModalitySample, TextCodec, Transfusion

from accelerate import Accelerator

rmtree('./results', ignore_errors = True)
results_folder = Path('./results')
results_folder.mkdir(exist_ok = True, parents = True)

# constants

IMAGE_AFTER_TEXT = True   # False for captioning, True for text-to-image
USE_PROMPT = False        # whether to use prompting, or synthesize from start token
NUM_TRAIN_STEPS = 20_000
SAMPLE_EVERY = 500
CHANNEL_FIRST = True

# functions

def divisible_by(num, den):
    return (num % den) == 0

# encoder / decoder

class Encoder(Module):
    def forward(self, x):
        x = rearrange(x, '... 1 (h p1) (w p2) -> ... h w (p1 p2)', p1 = 2, p2 = 2)

        if CHANNEL_FIRST:
            x = rearrange(x, 'b ... d -> b d ...')

        return x * 2 - 1

class Decoder(Module):
    def forward(self, x):

        if CHANNEL_FIRST:
            x = rearrange(x, 'b d ... -> b ... d')

        x = rearrange(x, '... h w (p1 p2) -> ... 1 (h p1) (w p2)', p1 = 2, p2 = 2)
        return ((x + 1) * 0.5).clamp(min = 0., max = 1.)

model = Transfusion(
    text_codec = TextCodec(encode = lambda s: [int(s)], decode = lambda t: ''.join(map(str, t.tolist())), num_tokens = 10),
    modalities = dict(
        image = Modality(
            dim_latent = 4,
            channel_first = CHANNEL_FIRST,
            default_shape = (14, 14),
            num_dim = 2,
            encoder = Encoder(),
            decoder = Decoder(),
            add_pos_emb = True,
            codec = ImageCodec(mode = 'L'),
        )
    ),
    prob_uncond = 0.1,
    transformer = dict(
        dim = 64,
        depth = 4,
        dim_head = 32,
        heads = 8,
    )
)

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

optimizer = Adam(model.parameters(), lr = 3e-4)

accelerator = Accelerator()

model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

iter_dl = cycle(dataloader)

ema_model.to(accelerator.device)

# train loop

for step in range(1, NUM_TRAIN_STEPS + 1):
    model.train()

    loss = model(next(iter_dl))
    accelerator.backward(loss)

    accelerator.clip_grad_norm_(model.parameters(), 0.5)

    optimizer.step()
    optimizer.zero_grad()

    ema_model.update()

    accelerator.print(f'{step}: {loss.item():.3f}')

    # eval

    if divisible_by(step, SAMPLE_EVERY) and accelerator.is_main_process:
        GUIDANCE_SCALE = 3.0
        one_digit = Generate('text', min_tokens = 1, max_tokens = 1)

        if not USE_PROMPT:
            if IMAGE_AFTER_TEXT:
                label, img = ema_model.sample(output_modality = [one_digit, 'image'], cfg_scale = GUIDANCE_SCALE)
            else:
                img, label = ema_model.sample(output_modality = ['image', one_digit], cfg_scale = GUIDANCE_SCALE)
            img.save(results_folder / f'{step}.{label}.png')
        elif IMAGE_AFTER_TEXT:
            label = str(random.randrange(10))
            ema_model.sample(label, save_to = results_folder / f'{step}.{label}.png', cfg_scale = GUIDANCE_SCALE)
        else:
            rand_image = next(iter_dl)[0].only('image')
            label = ema_model.sample(rand_image, output_modality = one_digit, cfg_scale = GUIDANCE_SCALE)
            ema_model.save(rand_image, results_folder / f'{step}.{label}.png')
