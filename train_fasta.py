import random
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import Tensor, tensor
from torch.optim import AdamW

from loguru import logger
from transfusion_pytorch import FieldCodec, TextCodec, Transfusion

logger.disable('transfusion_pytorch')

# constants

NUM_STEPS = 200
BATCH_SIZE = 16
LR = 3e-3

AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
AA_TO_ID = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

MOTIFS = {
    'helix': ('AEAAKAEAAK',  'ALEAKALEAK',  'AAELKAAELK',  'AEALKAEALK'),
    'sheet': ('VTVTVTVT',    'VIVIVIVI',    'VSVSVSVS',    'ITITITIT'),
    'turn':  ('GPGNGPGN',    'GPGSGPGS',    'GPDNGPDN',    'GPGDGPGD'),
    'zinc':  ('CKACGFKHVTH', 'CPACGLKHLTH', 'CSACGYKHKTH', 'CTACGFKHMTH'),
}

# helpers

def divisible_by(num, den):
    return (num % den) == 0

# custom FASTA modality

def load_fasta(path: Path) -> str:
    lines = [line.strip() for line in path.read_text(encoding = 'utf-8').splitlines() if line.strip()]
    headers = [line for line in lines if line.startswith('>')]
    assert len(headers) == 1, f'expected 1 FASTA record in {path}, found {len(headers)}'
    return ''.join(line for line in lines if not line.startswith('>')).upper()

def save_fasta(seq: str, path: Path, header: str = 'seq'):
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(f'>{header}\n{seq}\n', encoding = 'utf-8')

def encode_protein(seq: str) -> Tensor:
    clean = seq.strip().upper()
    assert clean and all(c in AA_TO_ID for c in clean), f'invalid amino acid sequence: {seq!r}'
    return tensor([AA_TO_ID[c] for c in clean], dtype = torch.long)

def decode_protein(ids: Tensor) -> str:
    return ''.join(AMINO_ACIDS[i] for i in ids.tolist())

fasta_codec = FieldCodec(
    num_tokens = len(AMINO_ACIDS),
    encode = encode_protein,
    decode = decode_protein,
    file_ext = ('.fasta', '.fa', '.faa', '.fna'),
    load = load_fasta,
    save = save_fasta,
)

# model

torch.manual_seed(42)
random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

model = Transfusion(
    text_codec = TextCodec(),
    modalities = dict(protein = fasta_codec),
    prob_uncond = 0.,
    transformer = dict(
        dim = 64,
        depth = 2,
        dim_head = 16,
        heads = 4
    )
).to(device)

optimizer = AdamW(model.parameters(), lr = LR)

# train directly on strings & .fasta files, then sample, continue, and round-trip back to .fasta

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    dataset = []

    for label, seqs in MOTIFS.items():
        for i, seq in enumerate(seqs):
            path = root / 'in' / f'{label}_{i}.fasta'
            save_fasta(seq, path, header = f'{label}_{i}')
            # pre-encode once for fast training (raw tuples/paths also work directly in `model(...)`)
            dataset.append([model.encode(label), ('protein', model.encode(path))])

    for step in range(1, NUM_STEPS + 1):
        loss = model([random.choice(dataset) for _ in range(BATCH_SIZE)])
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()

        if step == 1 or divisible_by(step, 50):
            print(f'step {step:3d} | loss {loss.item():.4f}')

    # sample directly into decoded FASTA strings & save straight to .fasta

    hits = 0

    for label, valid in MOTIFS.items():
        out_path = root / 'out' / f'{label}.fasta'
        seq = model.sample(
            label,
            save_to = out_path,
            max_length = 24,
            text_temperature = 0.,
            cfg_scale = 1.,
            show_pbar = False
        )

        matched = seq in valid
        hits += int(matched)
        assert load_fasta(out_path) == seq

        print(f'{label:5s} -> {seq:12s} | match: {matched}')

    # partial text -> complete text -> force protein (modality sequence)

    rest_text, seq = model.sample(
        'hel',
        output_modality = ['text', 'protein'],
        max_length = 24,
        text_temperature = 0.,
        cfg_scale = 1.,
        show_pbar = False
    )
    print(f'sequence ("hel" -> [text, protein]): {rest_text!r} -> {seq}')
    print(f'exact motif match: {hits}/{len(MOTIFS)}')
