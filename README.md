<img src="./transfusion.png" width="400px"></img>

## Transfusion - Pytorch

Pytorch implementation of [Transfusion](https://www.arxiv.org/abs/2408.11039), "Predict the Next Token and Diffuse Images with One Multi-Modal Model", from MetaAI.

In this repo, we will substitute diffusion with flow matching given the success of Flux from Black Forest Labs (but will keep the original paper title given Transflow does not have the same ring). This repository will also attempt to extend to any number of modalities.

## Appreciation

- [Pranoy](https://github.com/pranoyr) for adding classifier free guidance!

## Install

```bash
$ pip install transfusion-pytorch
```

## Usage

One modality, say images

```python
from torch import randint, randn
from transfusion_pytorch import Transfusion

model = Transfusion(
    num_text_tokens = 256,
    dim_latent = 384,
    modality_default_shape = (4,),  # fallback, in the case the language model did not produce a valid modality shape
    transformer = dict(
        dim = 512,
        depth = 8
    )
)

# any torch.long is text, torch.float is modalities

text_and_images = [
    [randint(0, 256, (16,)), randn(4, 384), randint(0, 256, (8,)), randn(6, 384)],
    [randint(0, 256, (16,)), randn(7, 384), randint(0, 256, (5,)), randn(2, 384), randint(0, 256, (9,))]
]

loss = model(text_and_images)

loss.backward()

# after much training

one_multimodal_sample = model.sample()
```

Multiple different modalities

```python
from torch import randint, randn
from transfusion_pytorch import Transfusion

model = Transfusion(
    num_text_tokens = 256,
    dim_latent = (384, 192),                 # specify multiple latent dimensions
    modality_default_shape = ((4,), (2,)),   # default shapes for first and second modality
    transformer = dict(
        dim = 512,
        depth = 8
    )
)

# then for the Tensors of type float, you can pass a tuple[int, Tensor] and specify the modality index in the first position

# any torch.long is text, torch.float is modalities

text_images_and_audio = [
    [randint(0, 256, (16,)), (0, randn(4, 384)), randint(0, 256, (8,)), (1, randn(6, 192))],
    [randint(0, 256, (16,)), randn(7, 384), randint(0, 256, (5,)), (1, randn(2, 192)), randint(0, 256, (9,))]
]

loss = model(text_images_and_audio)

loss.backward()

# after much training

one_multimodal_sample = model.sample()
```

Automatically taking care of encoding and decoding of images

```python
import torch
from torch import nn, randint, randn
from transfusion_pytorch import Transfusion, print_modality_sample

mock_encoder = nn.Conv2d(3, 384, 3, padding = 1)
mock_decoder = nn.Conv2d(384, 3, 3, padding = 1)

model = Transfusion(
    num_text_tokens = 12,
    dim_latent = 384,
    channel_first_latent = True,
    modality_default_shape = (4, 4),
    modality_encoder = mock_encoder,
    modality_decoder = mock_decoder,
    transformer = dict(
        dim = 512,
        depth = 8
    )
)

text_and_images = [
    [
        randint(0, 12, (16,)),  # 16 text tokens
        randn(3, 8, 8),         # (8 x 8) 3 channeled image
        randint(0, 12, (8,)),   # 8 text tokens
        randn(3, 7, 7)          # (7 x 7) 3 channeled image
    ],
    [
        randint(0, 12, (16,)),  # 16 text tokens
        randn(3, 8, 5),         # (8 x 5) 3 channeled image
        randint(0, 12, (5,)),   # 5 text tokens
        randn(3, 2, 16),        # (2 x 16) 3 channeled image
        randint(0, 12, (9,))    # 9 text tokens
    ]
]

loss = model(text_and_images)

loss.backward()

# after much training

one_multimodal_sample = model.sample()

print_modality_sample(one_multimodal_sample)
```

Sampling a batch of interleaved text + modality samples in parallel, with `sample_many`

`sample_many` decodes an entire batch of samples concurrently: all samples currently decoding text
share a single kv-cached forward pass, and all samples currently decoding a modality share a single
joint `odeint` trajectory (one forward pass per ode evaluation, with each sample keeping its own
shape, length and modality type). `sample_one` walks each sample through the same state machine
serially - `sample_many` is the batched equivalent.

```python
import torch
from transfusion_pytorch import Transfusion

model = Transfusion(
    num_text_tokens = 256,
    dim_latent = 384,
    modality_default_shape = (4,),
    transformer = dict(
        dim = 512,
        depth = 8
    )
)

# a batch is a list of prompts, each taking the same form as the `prompt` of `sample_one` -
# a list of text tensors / (modality_type, tensor) tuples, a raw tensor or tuple, or `None`

prompts = [
    torch.randint(0, 256, (16,)),                                   # raw text prompt
    (0, torch.randn(4, 384)),                                       # raw modality prompt
    None,                                                           # empty prompt
    [torch.randint(0, 256, (8,)), (0, torch.randn(6, 384))],        # interleaved text + modality
]

samples = model.sample_many(prompts, max_length = 2048, cfg_scale = 3.)
```

the samples come back as a list of `ModalitySample`s, one per prompt. the kv cache is always used
(the `cache_kv = True` code path of `sample_one`), and each sample keeps its own max length budget,
so one sample finishing early does not hold up the rest of the batch.

To pretrain on language first, just pass in your text as type `Int['batch seq']`

```python
import torch
from transfusion_pytorch import Transfusion

model = Transfusion(
    num_text_tokens = 256,
    dim_latent = 384,
    transformer = dict(
        dim = 512,
        depth = 8,
    )
).cuda()

text = torch.randint(0, 256, (2, 1024)).cuda()

loss = model(text)
loss.backward()

# after much training

sampled = model.generate_text_only(text[:, :1], 1024)
```

For variable-length text batches, right-pad with `model.ignore_index` (default `-1`). Choose an ignore index that never occurs as a real text token.

```python
from torch.nn.utils.rnn import pad_sequence

texts = [torch.tensor([0, 1, 2]), torch.tensor([3, 4, 5, 6, 7])]
text = pad_sequence(texts, batch_first = True, padding_value = model.ignore_index).to(model.device)

loss = model(text)
loss.backward()
```

The text-only path shifts inputs and targets by one without adding BOS/EOS tokens. Include any tokenizer BOS/EOS IDs from the text vocabulary before padding. The first token supplies context, and every later real token, including the final one, is a target. The batch needs at least one such target.

`ignore_index` excludes padding targets from the loss but does not mask padding keys in attention. With right padding, causal attention keeps real tokens from seeing later padding. Left padding can change their logits, so use right padding for this path.

### `ModalitySample` and `ModalityBatch`

`sample` / `sample_one` / `sample_many` / `sample_next` return first-class `ModalitySample` objects (backwards-compatible with indexing, slicing, iteration, and `ModalityItem` tuples), while raw lists continue to work everywhere on input. `ModalitySample` and `ModalityBatch` eagerly validate keys, dtypes, shapes, `loss_weight`s, and `Chunk` rules with informative assertions:

```python
from torch import randint, randn
from transfusion_pytorch import Transfusion, Modality, ModalitySample, ModalityBatch

model = Transfusion(
    num_text_tokens = 256,
    modalities = dict(
        video = Modality(dim_latent = 32, channel_first = True, default_shape = (2, 4, 4), num_dim = 3),
        actions = Modality(dim_latent = 8, default_shape = (16,), num_dim = 1)
    ),
    transformer = dict(
        dim = 512,
        depth = 8
    )
)

sample = (
    ModalitySample()
    .add('text', randint(0, 256, (16,)))
    .add('video', randn(32, 2, 4, 4), loss_weight = 0.5)
    .add('actions', randn(16, 8))
).validate(model)

# explicit batched container (use list[ModalitySample] for variable-length batches)

batch = ModalityBatch.stack([sample, sample])
loss = model(batch)
loss.backward()

# clean extraction on sampled outputs (framing tokens stripped on `.text`, `.order`, `.as_input()`)

sampled = model.sample(
    sample.as_context(),
    force_modality_at_start = ('actions', (16,)),
    max_length = 32,
    cache_kv = True
)

actions = sampled.generated.only('actions')
assert actions.shape == (16, 8)

clean_text = sampled.text

# feed a sampled output safely back into training (passing unstripped `sampled` raises a guard)

loss = model([sampled.as_input()])
```

### Defining your own modality

Define a custom modality with a `FieldCodec` and pass it straight into `Transfusion`:

```python
from pathlib import Path
from torch import tensor, long
from transfusion_pytorch import Transfusion, FieldCodec, TextCodec

AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'

fasta = FieldCodec(
    num_tokens = len(AMINO_ACIDS),
    encode = lambda s: tensor([AMINO_ACIDS.index(c) for c in s.strip().upper()], dtype = long),
    decode = lambda t: ''.join(AMINO_ACIDS[i] for i in t.tolist()),
    file_ext = ('.fasta', '.fa'),
    load = lambda p: ''.join(l.strip() for l in p.read_text().splitlines() if l.strip() and not l.startswith('>')),
    save = lambda s, p: p.write_text(f'>seq\n{s}\n'),
)

model = Transfusion(
    text_codec = TextCodec(),
    modalities = dict(protein = fasta),
    transformer = dict(dim = 512, depth = 8)
)

schema = model.sample_schema()
sample = schema.from_dict(dict(text = 'helix', protein = Path('./peptide.fasta')))

loss = model([sample])
loss.backward()

sampled = model.sample(schema.from_dict(dict(text = 'helix')), force_modality_at_start = 'protein')
seq = sampled.generated.decode().only('protein')
```

See [train_fasta.py](./train_fasta.py) for a runnable short-sequence example.

### `SampleSchema` (files, images, audio, and structured fields)

To convert between external representations (files, strings, PIL images, numpy arrays, `.wav` audio, dicts / dataclasses) and model-ready `ModalitySample`s, attach `FieldCodec`s to a `SampleSchema`:

```python
from pathlib import Path
from torch import randn
from transfusion_pytorch import (
    Transfusion,
    Modality,
    TextCodec,
    ImageCodec,
    AudioCodec,
    StructCodec
)

model = Transfusion(
    num_text_tokens = 256,
    modalities = dict(
        image = Modality(dim_latent = 3, channel_first = True, default_shape = (16, 16), num_dim = 2),
        audio = Modality(dim_latent = 1, default_shape = (256,), num_dim = 1),
        actions = Modality(dim_latent = 8, default_shape = (16,), num_dim = 1)
    ),
    transformer = dict(
        dim = 512,
        depth = 8
    )
)

schema = model.sample_schema(
    codecs = dict(
        text = TextCodec(num_tokens = 256),
        image = ImageCodec(size = (16, 16)),
        audio = AudioCodec(sample_rate = 16000),
        actions = StructCodec(dict(xyz = 3, rot = 3, grip = 2))
    )
)

sample = schema.from_dict(
    dict(
        text = 'pick up the red block',
        image = Path('./obs.png'),              # also accepts PIL.Image or np.ndarray
        audio = Path('./instruction.wav'),      # 16-bit PCM .wav <-> waveform tensor
        actions = dict(
            xyz = randn(16, 3),
            rot = randn(16, 3),
            grip = randn(16, 2)
        )
    )
)

loss = model([sample])
loss.backward()

# decode back into strings, PIL images, waveforms, and dicts

decoded = schema.to_dict(sample)
assert decoded['text'] == 'pick up the red block'
assert decoded['image'].size == (16, 16)
assert decoded['audio'].ndim == 1
assert decoded['actions']['xyz'].shape == (16, 3)

# save & reload a sample as a directory bundle (manifest.json + .txt / .png / .wav / .json)

sample.save(Path('./rollouts/ep_0'), schema)
reloaded = schema.load(Path('./rollouts/ep_0'))
```

## Examples

To run any of the examples `train_{example_name}.py` in the project root, simply install dependencies first as so

```bash
$ pip install .[examples]
```

If you run into some weird error with `safetensors`, run this too

```bash
$ pip install -U diffusers transformers accelerate scipy ftfy safetensors
```

### Forcing a modality at the start of generation

To force the first generated thing to be a specific modality - skipping text decoding at the start -
pass `force_modality_at_start` to `sample` / `sample_many` with the modality type, or a
`(modality_type, shape)` tuple to also force its shape. for example, prompt with some text, then a
video (modality 0, channel first 3d latent), and force a 1d action of chunk length 32 (modality 1):

```python
import torch
from transfusion_pytorch import Transfusion

model = Transfusion(
    num_text_tokens = 256,
    dim_latent = (16, 8),
    modality_default_shape = ((4, 4, 4), (16,)),  # (video, action)
    channel_first_latent = (True, False),
    transformer = dict(
        dim = 512,
        depth = 8
    )
)

# ICL for human to robot - a human demonstrates the task on video, then the robot actions are generated in-context, no finetuning

text = torch.randint(0, 256, (16,))                                 # some text prompt
human_demo_video = torch.randn(16, 4, 4, 4)                         # channel first video latent - (latent dim, frames, height, width)

samples = model.sample_many(
    [[text, (0, human_demo_video)]],                                # one prompt: text, then the human demonstration video
    force_modality_at_start = (1, (32,)),                           # force a 1d robot action chunk of length 32
    return_without_prompt = True,                                   # just the decoded modalities, no prompt
    cfg_scale = 3.,
)

# modality items come back with named attributes - `.modality_type`, `.tensor`, `.loss_weight`

robot_actions = samples[0][0].tensor                                # the forced robot actions, of shape (32, 8)
```

the batch can mix prompts of different text and video lengths - each sample still gets its forced
action in the same shape.

forcing only the modality type (`force_modality_at_start = 1`) falls back to the modality's default
shape (or `fixed_modality_shape`).

### In-Context Dexterity

Prefill demonstration video(s) into a reusable KV cache once with `model.prefill(...)`, then sample action chunks conditioned on live frames:

```python
demo_ctx = model.prefill([text, ('video', human_demo_video)], cache_uncond = True)

samples = model.sample(
    [('obs', curr_robot_frame)],
    prefilled = demo_ctx,
    force_modality_at_start = ('actions', (32,)),
    return_without_prompt = True
)

robot_actions = samples[0].tensor
```

To train the MuJoCo tabletop example ([train_in_context_dexterity.py](./train_in_context_dexterity.py)) and launch the demo UI ([video](./assets/in_context_dexterity.mp4)):

<img src="./assets/studio.png" width="800px"></img>

```bash
$ uv run --extra studio train_in_context_dexterity.py
```

### Multimodal Mnist

Trains a single model across text, audio, and image MNIST digits in any order, with an optional discrete `order` modality to pick the decoding order at inference:

```bash
$ uv run --extra examples train_any_order_mnist.py
```

### Joint TTS and STT

Trains a single model for both text-to-speech and speech-to-text (mixed inside the same batch, with optional `order` conditioning) on the [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset):

```bash
$ uv run --extra examples train_tts_stt.py
```

### Multiple discrete modalities

In addition to language (the default causal discrete stream), you can register any mix of causal discrete (`num_tokens`) and continuous flow (`dim_latent`) modalities via `modalities` using `Modality` - each with its own optional `encoder` / `decoder`:

```python
from torch import nn, randint, randn
from transfusion_pytorch import Transfusion, Modality, print_modality_sample

class MockDiscreteEncoder(nn.Module):
    def __init__(self, dim_in, num_tokens):
        super().__init__()
        self.to_logits = nn.Linear(dim_in, num_tokens)

    def forward(self, x):
        return self.to_logits(x).argmax(dim = -1)

class MockDiscreteDecoder(nn.Module):
    def __init__(self, num_tokens, dim_out):
        super().__init__()
        self.embed = nn.Embedding(num_tokens, dim_out)

    def forward(self, ids):
        return self.embed(ids)

model = Transfusion(
    num_text_tokens = 256,
    modalities = dict(
        vision = Modality(
            num_tokens = 512,                        # shaped discrete
            encoder = MockDiscreteEncoder(16, 512),
            decoder = MockDiscreteDecoder(512, 16),
            default_shape = (4,)
        ),
        actions = Modality(
            num_tokens = 128,                        # variable-length discrete
            encoder = MockDiscreteEncoder(7, 128),
            decoder = MockDiscreteDecoder(128, 7)
        ),
        video = Modality(
            dim_latent = 32,                         # continuous flow matching
            channel_first = True,
            default_shape = (2, 4, 4)
        ),
        audio = Modality(
            dim_latent = 16,                         # continuous flow matching
            default_shape = (8,)
        )
    ),
    transformer = dict(
        dim = 512,
        depth = 8
    )
)

# mix text with discrete and continuous modalities in any order via (name, tensor) tuples

batch = [
    [randint(0, 256, (16,)), ('vision', randn(4, 16)), ('video', randn(32, 2, 4, 4)), ('actions', randn(8, 7)), ('audio', randn(8, 16))],
    [randint(0, 256, (12,)), ('vision', randn(4, 16)), randint(0, 256, (6,)), ('actions', randn(5, 7))]
]

loss = model(batch)
loss.backward()

# after much training

sampled = model.sample(
    [randint(0, 256, (8,)), ('vision', randn(4, 16))],
    force_modality_at_start = 'actions',
    max_length = 32,
    cache_kv = True
)

print_modality_sample(sampled)
```

`modalities` also accepts a positional `list[Modality]` (indexed as `(0, x)`, `(1, x)`, ...), and omitting `modalities` preserves the backwards-compatible default (language + continuous modalities via `dim_latent`, `modality_encoder`, etc.). For an end-to-end runnable training script with held-out evaluation, see `train_multi_discrete.py`.

## Research

### Returning intermediates

Pass `return_intermediates = True` on forward to get per-layer hidden states in the exact same structure you passed in, with every modality (`int`, `float`, or `tuple[str, Tensor]`) substituted in-place with its `float` hidden tensor (framing and padding stripped). Under `block_causal = True`, clean and noisy streams live explicitly on `.clean` and `.noisy` (non-diffused or withheld slots are `None` in `.noisy` so indices align 1-to-1).

Block-causal strictly omits the diagonal (each noisy block only attends to strictly preceding clean blocks, never its own clean copy, and `forward_modality` is noisy-only with no clean stream); by default `.clean` still runs the final modality for `<eom> -> <eos>` and last-modality alignment—pass `block_causal_keep_last_clean = False` to omit it (returning `None` in that `.clean` slot) and save compute.

You can pass either a flat list of batched modalities `[text, ('video', video), ...]` or per-sample `list[list[...]]`. Whenever the batch is uniform (including batched lists, or variable-length text with `pad_text_intermediates = True` and `.masks`), the batch dimension is kept; when sequences differ across the batch—or when overridden with `separate_intermediates = True`—each layer returns a per-sample `list[list[Tensor]]` without a batch dimension:

```python
import torch.nn.functional as F
from torch import randint, randn
from transfusion_pytorch import Transfusion, Modality, to_shapes

model = Transfusion(
    num_text_tokens = 256,
    modalities = dict(
        video = Modality(dim_latent = 32, channel_first = True, default_shape = (2, 4, 4)),
        actions = Modality(dim_latent = 8, default_shape = (16,)),
        audio = Modality(dim_latent = 12, default_shape = (8,))
    ),
    transformer = dict(
        dim = 512,
        depth = 8
    )
)

# 1. list of batched modalities (or uniform list[list[...]]) — keeps batch dim, 1-to-1 mirror

batched_modalities = [
    randint(0, 256, (2, 16)),
    ('video', randn(2, 32, 2, 4, 4)),
    ('actions', randn(2, 16, 8)),
    ('actions', randn(2, 16, 8))
]

loss, intermediates = model(batched_modalities, return_intermediates = True)

assert to_shapes(intermediates.clean.layer(6)) == [
    (2, 16, 512),
    (2, 32, 512),
    (2, 16, 512),
    (2, 16, 512)
]

assert to_shapes(intermediates.noisy.layer(3)) == [
    None,
    (2, 32, 512),
    (2, 16, 512),
    (2, 16, 512)
]

clean_text, clean_video, clean_first_actions, clean_second_actions = intermediates.clean.layer(6)
_, noisy_video, noisy_first_actions, noisy_second_actions = intermediates.noisy.layer(3)

alignment_loss = (1. - F.cosine_similarity(noisy_video, clean_video.detach(), dim = -1)).mean()
(loss + 0.5 * alignment_loss).backward()

# override to per-sample lists even when passing batched modalities

_, separated = model(batched_modalities, return_intermediates = True, separate_intermediates = True)

assert separated.clean.shape == [
    [(16, 512), (32, 512), (16, 512), (16, 512)],
    [(16, 512), (32, 512), (16, 512), (16, 512)]
]

# variable-length text with matching non-text: pad text with .masks to keep batch dim

variable_text_batch = [
    [randint(0, 256, (16,)), ('video', randn(32, 2, 4, 4))],
    [randint(0, 256, (9,)),  ('video', randn(32, 2, 4, 4))]
]

_, intermediates = model(variable_text_batch, return_intermediates = True, pad_text_intermediates = True)

assert intermediates.clean.shape == [(2, 16, 512), (2, 32, 512)]
assert to_shapes(intermediates.clean.masks) == [(2, 16), None]

# 2. variable / interspersed batch — exact nested mirror of batch

variable_batch = [
    [
        randint(0, 256, (16,)),
        ('video', randn(32, 2, 4, 4)),
        ('actions', randn(16, 8)),
        ('video', randn(32, 2, 4, 4))
    ],
    [
        ('actions', randn(16, 8)),
        randint(0, 256, (9,)),
        ('audio', randn(8, 12))
    ]
]

_, intermediates = model(variable_batch, return_intermediates = True)

assert to_shapes(intermediates.clean.layer(6)) == [
    [
        (16, 512),
        (32, 512),
        (16, 512),
        (32, 512)
    ],
    [
        (16, 512),
        (9, 512),
        (8, 512)
    ]
]

assert to_shapes(intermediates.noisy.layer(3)) == [
    [
        None,
        (32, 512),
        (16, 512),
        (32, 512)
    ],
    [
        (16, 512),
        None,
        (8, 512)
    ]
]

# 3. researcher helpers layered on top: .select(), .iter_clean_noisy(), .stack_hiddens(), .map()

_, intermediates = model(batched_modalities, return_intermediates = True)

video = intermediates.select('video')
assert video.clean.shape == (2, 32, 512)
assert video.noisy.shape == (2, 32, 512)
assert video.clean.stack_hiddens(dim = 1).shape == (2, 8, 32, 512)

actions = intermediates.clean.select('actions')
assert actions.shape == (2, 2, 16, 512)
assert actions.cat().shape == (2, 32, 512)
assert to_shapes(actions.unbind(dim = 1)) == [(2, 16, 512), (2, 16, 512)]

# 1-to-1 clean/noisy pairing works identically on uniform, interspersed, and withheld batches

_, intermediates = model(variable_batch, return_intermediates = True)

alignment_loss = 0.
for clean_hidden, noisy_hidden in intermediates.iter_clean_noisy(clean_layer = 6, noisy_layer = 3, modality = 'video'):
    alignment_loss = alignment_loss + (1. - F.cosine_similarity(noisy_hidden, clean_hidden.detach(), dim = -1)).mean()

# pack all occurrences of a modality across a variable batch via select(..., combine = 'cat')

packed_video = intermediates.select('video', combine = 'cat')
assert packed_video.clean.shape == (64, 512)
assert packed_video.noisy.shape == (64, 512)

# apply any transform across every tensor leaf in the tree

pooled = intermediates.clean.map(lambda hidden: hidden.mean(dim = -2))
assert pooled.shape == [[(512,), (512,), (512,), (512,)], [(512,), (512,), (512,)]]
```

## Citations

```bibtex
@inproceedings{Zhou2024TransfusionPT,
    title  = {Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model},
    author = {Chunting Zhou and Lili Yu and Arun Babu and Kushal Tirumala and Michihiro Yasunaga and Leonid Shamis and Jacob Kahn and Xuezhe Ma and Luke Zettlemoyer and Omer Levy},
    year   = {2024},
    url    = {https://api.semanticscholar.org/CorpusID:271909855}
}
```

```bibtex
@misc{Rubin2024,
    author  = {Ohad Rubin},
    url     = {https://medium.com/@ohadrubin/exploring-weight-decay-in-layer-normalization-challenges-and-a-reparameterization-solution-ad4d12c24950}
}
```

```bibtex
@article{Nguyen2024MinPS,
    title   = {Min P Sampling: Balancing Creativity and Coherence at High Temperature},
    author  = {Minh Nguyen and Andrew Baker and Andreas Kirsch and Clement Neo},
    journal = {ArXiv},
    year    = {2024},
    volume  = {abs/2407.01082},
    url     = {https://api.semanticscholar.org/CorpusID:270870613}
}
```

```bibtex
@article{Bao2022AllAW,
    title   = {All are Worth Words: A ViT Backbone for Diffusion Models},
    author  = {Fan Bao and Shen Nie and Kaiwen Xue and Yue Cao and Chongxuan Li and Hang Su and Jun Zhu},
    journal = {2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year    = {2022},
    pages   = {22669-22679},
    url     = {https://api.semanticscholar.org/CorpusID:253581703}
}
```

```bibtex
@inproceedings{Zhao2024MonoFormerOT,
    title     = {MonoFormer: One Transformer for Both Diffusion and Autoregression},
    author    = {Chuyang Zhao and Yuxing Song and Wenhao Wang and Haocheng Feng and Errui Ding and Yifan Sun and Xinyan Xiao and Jingdong Wang},
    year      = {2024},
    url       = {https://api.semanticscholar.org/CorpusID:272832492}
}
```

```bibtex
@article{Yang2024ConsistencyFM,
    title   = {Consistency Flow Matching: Defining Straight Flows with Velocity Consistency},
    author  = {Ling Yang and Zixiang Zhang and Zhilong Zhang and Xingchao Liu and Minkai Xu and Wentao Zhang and Chenlin Meng and Stefano Ermon and Bin Cui},
    journal = {ArXiv},
    year    = {2024},
    volume  = {abs/2407.02398},
    url     = {https://api.semanticscholar.org/CorpusID:270878436}
}
```

```bibtex
@inproceedings{Zhou2024ValueRL,
    title   = {Value Residual Learning For Alleviating Attention Concentration In Transformers},
    author  = {Zhanchao Zhou and Tianyi Wu and Zhiyun Jiang and Zhenzhong Lan},
    year    = {2024},
    url     = {https://api.semanticscholar.org/CorpusID:273532030}
}
```

```bibtex
@inproceedings{Duvvuri2024LASERAW,
    title   = {LASER: Attention with Exponential Transformation},
    author  = {Sai Surya Duvvuri and Inderjit S. Dhillon},
    year    = {2024},
    url     = {https://api.semanticscholar.org/CorpusID:273849947}
}
```

```bibtex
@inproceedings{Dong2024HymbaAH,
    title   = {Hymba: A Hybrid-head Architecture for Small Language Models},
    author  = {Xin Dong and Y. Fu and Shizhe Diao and Wonmin Byeon and Zijia Chen and Ameya Mahabaleshwarkar and Shih-Yang Liu and Matthijs Van Keirsbilck and Min-Hung Chen and Yoshi Suhara and Yingyan Lin and Jan Kautz and Pavlo Molchanov},
    year    = {2024},
    url     = {https://api.semanticscholar.org/CorpusID:274166163}
```

```bibtex
@article{Zhu2024HyperConnections,
    title   = {Hyper-Connections},
    author  = {Defa Zhu and Hongzhi Huang and Zihao Huang and Yutao Zeng and Yunyao Mao and Banggu Wu and Qiyang Min and Xun Zhou},
    journal = {ArXiv},
    year    = {2024},
    volume  = {abs/2409.19606},
    url     = {https://api.semanticscholar.org/CorpusID:272987528}
}
```

```bibtex
@article{Zhu2025FracConnectionsFE,
    title   = {Frac-Connections: Fractional Extension of Hyper-Connections},
    author  = {Defa Zhu and Hongzhi Huang and Jundong Zhou and Zihao Huang and Yutao Zeng and Banggu Wu and Qiyang Min and Xun Zhou},
    journal = {ArXiv},
    year    = {2025},
    volume  = {abs/2503.14125},
    url     = {https://api.semanticscholar.org/CorpusID:277104144}
}
```

```bibtex
@misc{li2025basicsletdenoisinggenerative,
    title   = {Back to Basics: Let Denoising Generative Models Denoise},
    author  = {Tianhong Li and Kaiming He},
    year    = {2025},
    eprint  = {2511.13720},
    archivePrefix = {arXiv},
    primaryClass = {cs.CV},
    url     = {https://arxiv.org/abs/2511.13720},
}
```

```bibtex
@misc{chefer2026self,
    title   = {Self-Supervised Flow Matching for Scalable Multi-Modal Synthesis},
    author  = {Hila Chefer and Patrick Esser and Dominik Lorenz and Dustin Podell and Vikash Raja and Vinh Tong and Antonio Torralba and Robin Rombach},
    year    = {2026},
    url     = {https://bfl.ai/research/self-flow},
    note    = {Preprint}
}
```

```bibtex
@misc{kimiteam2026attentionresiduals,
    title   = {Attention Residuals},
    author  = {Kimi Team and Guangyu Chen and Yu Zhang and Jianlin Su and Weixin Xu and Siyuan Pan and Yaoyu Wang and Yucheng Wang and Guanduo Chen and Bohong Yin and Yutian Chen and Junjie Yan and Ming Wei and Y. Zhang and Fanqing Meng and Chao Hong and Xiaotong Xie and Shaowei Liu and Enzhe Lu and Yunpeng Tai and Yanru Chen and Xin Men and Haiqing Guo and Y. Charles and Haoyu Lu and Lin Sui and Jinguo Zhu and Zaida Zhou and Weiran He and Weixiao Huang and Xinran Xu and Yuzhi Wang and Guokun Lai and Yulun Du and Yuxin Wu and Zhilin Yang and Xinyu Zhou},
    year    = {2026},
    eprint  = {2603.15031},
    archivePrefix = {arXiv},
    primaryClass = {cs.CL},
    url     = {https://arxiv.org/abs/2603.15031},
}
```

```bibtex
@misc{luo2026multiheadattentionresiduals,
    title   = {Multi-Head Attention Residuals},
    author  = {Cheng Luo and Zefan Cai and Junjie Hu},
    year    = {2026},
    eprint  = {2607.27230},
    archivePrefix = {arXiv},
    primaryClass = {cs.AI},
    url     = {https://arxiv.org/abs/2607.27230},
}
```

```bibtex
@misc{gladstone2026explorativemodelingunlockingpretraining,
    title   = {Explorative Modeling: Unlocking a Third Pretraining Axis and End-to-End Generation},
    author  = {Alexi Gladstone and Heng Ji and Yilun Du},
    year    = {2026},
    eprint  = {2607.27372},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2607.27372},
}
```

```bibtex
@misc{jia2025antitheticnoisediffusionmodels,
    title   = {Antithetic Noise in Diffusion Models},
    author  = {Jing Jia and Sifan Liu and Bowen Song and Wei Yuan and Liyue Shen and Guanyang Wang},
    year    = {2025},
    eprint  = {2506.06185},
    archivePrefix = {arXiv},
    primaryClass = {stat.ML},
    url     = {https://arxiv.org/abs/2506.06185},
}
```
