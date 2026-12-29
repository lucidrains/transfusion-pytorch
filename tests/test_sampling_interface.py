from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import Tensor, nn, randn, tensor
from torch.optim import AdamW

from transfusion_pytorch import (
    AudioCodec,
    FieldCodec,
    Generate,
    ImageCodec,
    Modality,
    ModalitySample,
    StructCodec,
    TextCodec,
    Transfusion,
)

TINY_TF = dict(dim = 32, depth = 2, heads = 4, dim_head = 8, flash = False)
AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
AA_TO_ID = {c: i for i, c in enumerate(AMINO_ACIDS)}

def make_fasta_codec() -> FieldCodec:
    def load_fasta(path: Path) -> str:
        lines = [l.strip() for l in path.read_text(encoding = 'utf-8').splitlines() if l.strip() and not l.startswith('>')]
        return ''.join(lines).upper()

    def save_fasta(seq: str, path: Path) -> None:
        path.write_text(f'>seq\n{seq}\n', encoding = 'utf-8')

    return FieldCodec(
        num_tokens = len(AMINO_ACIDS),
        encode = lambda s: tensor([AA_TO_ID[c] for c in s.strip().upper()], dtype = torch.long),
        decode = lambda t: ''.join(AMINO_ACIDS[i] for i in t.tolist()),
        file_ext = ('.fasta', '.fa'),
        load = load_fasta,
        save = save_fasta,
    )

def make_multimodal_model(*, include_learned: bool = False) -> Transfusion:
    torch.manual_seed(0)
    mods: dict[str, FieldCodec | Modality] = dict(
        protein = make_fasta_codec(),
        image = ImageCodec(size = 4),
        audio = AudioCodec(sample_rate = 8000, default_shape = 8),
        actions = StructCodec(dict(xyz = 3, grip = 1), default_shape = 2),
        raw_vec = Modality(dim_latent = 4, default_shape = 3),
    )
    if include_learned:
        mods['cls'] = Modality(num_learned_tokens = 1)

    return Transfusion(
        text_codec = TextCodec(),
        modalities = mods,
        prob_uncond = 0.1,
        transformer = TINY_TF,
    ).eval()

# 1. 85% single input -> single output, files, streams, string paths, bare shorthands, formats & save_to

def test_single_input_to_output_files_streams_and_formats(tmp_path: Path):
    model = make_multimodal_model(include_learned = True)

    # bare ImageCodec / AudioCodec / StructCodec / FieldCodec inferred default_shape + contract automatically
    assert model.get_modality_info('image').default_shape == (4, 4)
    assert model.get_modality_info('audio').dim_latent == 1
    assert model.get_modality_info('audio').default_shape == (8,)

    # prepare real files on disk
    fasta_path = tmp_path / 'in.fasta'
    fasta_path.write_text('>p0\nAEAAK\n', encoding = 'utf-8')

    img_path = tmp_path / 'in.png'
    Image.new('RGB', (4, 4), color = (120, 40, 200)).save(img_path)

    wav_path = tmp_path / 'in.wav'
    model.save(('audio', torch.linspace(-0.5, 0.5, 8)), wav_path)

    # text -> protein (str) + save_to .fasta
    out_fasta = tmp_path / 'out.fasta'
    seq = model.sample(
        ('text', 'helix'),
        output_modality = 'protein',
        save_to = out_fasta,
        max_length = 6,
        cfg_scale = 1.,
        show_pbar = False,
    )
    assert isinstance(seq, str) and len(seq) >= 1 and all(c in AMINO_ACIDS for c in seq)
    assert out_fasta.exists() and out_fasta.read_text(encoding = 'utf-8') == f'>seq\n{seq}\n'

    # protein Path -> text (str)
    txt = model.sample(
        ('protein', fasta_path),
        output_modality = 'text',
        max_length = 6,
        cfg_scale = 1.,
        show_pbar = False,
    )
    assert isinstance(txt, str)

    # open file handles (binary + text) and BytesIO — caller handle must NOT be closed
    with open(fasta_path, 'r', encoding = 'utf-8') as f:
        txt_from_handle = model.sample(('protein', f), output_modality = 'text', max_length = 4, cfg_scale = 1., show_pbar = False)
        assert not f.closed
        assert isinstance(txt_from_handle, str)

    with open(img_path, 'rb') as f:
        txt_from_img_handle = model.sample(('image', f), output_modality = 'text', max_length = 4, cfg_scale = 1., show_pbar = False)
        assert not f.closed
        assert isinstance(txt_from_img_handle, str)

    buf = io.BytesIO(img_path.read_bytes())
    txt_from_buf = model.sample(('image', buf), output_modality = 'text', max_length = 4, cfg_scale = 1., show_pbar = False)
    assert isinstance(txt_from_buf, str)

    # unambiguous plain string paths on non-string codecs (image, audio)
    img_out = model.sample(
        ('image', str(img_path)),
        output_modality = 'image',
        modality_steps = 2,
        cfg_scale = 1.,
        show_pbar = False,
    )
    assert isinstance(img_out, Image.Image) and img_out.size == (4, 4)

    txt_from_wav_str = model.sample(('audio', str(wav_path)), output_modality = 'text', max_length = 4, cfg_scale = 1., show_pbar = False)
    assert isinstance(txt_from_wav_str, str)

    # bare shorthands: bare str -> text, bare Path -> inferred modality; bare learned token key ('cls') still stays learned!
    seq_bare_str = model.sample('helix', output_modality = 'protein', max_length = 5, cfg_scale = 1., show_pbar = False)
    assert isinstance(seq_bare_str, str) and len(seq_bare_str) >= 1

    txt_bare_path = model.sample(fasta_path, output_modality = 'text', max_length = 4, cfg_scale = 1., show_pbar = False)
    assert isinstance(txt_bare_path, str)

    seq_with_cls = model.sample(['cls', ('text', 'helix')], output_modality = 'protein', max_length = 5, cfg_scale = 1., show_pbar = False)
    assert isinstance(seq_with_cls, str) and len(seq_with_cls) >= 1

    # dict prompt
    act = model.sample(dict(text = 'pick up', image = img_path), output_modality = 'actions', modality_steps = 2, cfg_scale = 1., show_pbar = False)
    assert isinstance(act, dict) and act['xyz'].shape == (2, 3) and act['grip'].shape == (2, 1)

    # no codec attached -> raw Tensor returned directly
    vec = model.sample(('text', 'go'), output_modality = 'raw_vec', modality_steps = 2, cfg_scale = 1., show_pbar = False)
    assert torch.is_tensor(vec) and vec.shape == (3, 4)

    # output_format conversions: tensor, numpy, '.png', '.wav', '.fasta', 'sample'
    arr = model.sample('cat', output_modality = 'image', output_format = 'numpy', modality_steps = 2, cfg_scale = 1., show_pbar = False)
    assert isinstance(arr, np.ndarray) and arr.shape == (4, 4, 3)

    raw_t = model.sample('cat', output_modality = 'image', output_format = 'tensor', modality_steps = 2, cfg_scale = 1., show_pbar = False)
    assert torch.is_tensor(raw_t) and raw_t.shape == (3, 4, 4)

    png_bytes = model.sample('cat', output_modality = 'image', output_format = '.png', modality_steps = 2, cfg_scale = 1., show_pbar = False)
    assert isinstance(png_bytes, bytes) and png_bytes.startswith(b'\x89PNG')

    wav_bytes = model.sample('hi', output_modality = 'audio', output_format = '.wav', modality_steps = 2, cfg_scale = 1., show_pbar = False)
    assert isinstance(wav_bytes, bytes) and wav_bytes.startswith(b'RIFF')

    fa_bytes = model.sample('helix', output_modality = 'protein', output_format = '.fasta', max_length = 5, cfg_scale = 1., show_pbar = False)
    assert isinstance(fa_bytes, bytes) and fa_bytes.startswith(b'>seq\n')

    sample_bundle = tmp_path / 'as_sample_bundle'
    as_sample = model.sample('helix', output_modality = 'protein', output_format = 'sample', save_to = sample_bundle, max_length = 5, cfg_scale = 1., show_pbar = False)
    assert isinstance(as_sample, ModalitySample) and 'protein' in as_sample and (sample_bundle / 'manifest.json').exists()

    # post-hoc model codec helpers: encode, decode, convert, save
    assert torch.equal(model.encode(('protein', fasta_path)), tensor([0, 3, 0, 0, 8]))
    assert model.decode('protein', tensor([0, 3])) == 'AE'
    assert model.convert(('protein', 'AEAAK'), to = '.fasta') == b'>seq\nAEAAK\n'
    saved_p = model.save(('protein', seq), tmp_path / 'posthoc.fasta')
    assert saved_p.read_text(encoding = 'utf-8') == f'>seq\n{seq}\n'

    # free-form sample with save_to (directory bundle)
    bundle_dir = tmp_path / 'free_bundle'
    free_s = model.sample(('text', 'helix'), max_length = 4, cache_kv = True, save_to = bundle_dir, show_pbar = False)
    assert isinstance(free_s, ModalitySample) and (bundle_dir / 'manifest.json').exists()

    # helpful hint if user passes a .fasta string path to a string-valued codec
    with pytest.raises((AssertionError, KeyError), match = r"Path\('missing\.fasta'\)"):
        model.encode('protein', 'missing.fasta')

def test_ambiguous_bare_path_fails_loudly(tmp_path: Path):
    model = Transfusion(
        text_codec = TextCodec(),
        modalities = dict(rgb = ImageCodec(size = 4), depth = ImageCodec(size = 4)),
        transformer = TINY_TF,
    ).eval()
    p = tmp_path / 'x.png'
    Image.new('RGB', (4, 4)).save(p)

    with pytest.raises(AssertionError, match = 'ambiguous file extension'):
        model.sample(p, output_modality = 'text', max_length = 4, show_pbar = False)

    # explicit tuple disambiguates cleanly
    out = model.sample(('rgb', p), output_modality = 'text', max_length = 4, show_pbar = False)
    assert isinstance(out, str)

# 2. Continuation: pure text (strict masking), causal discrete (open [eod]), shaped discrete + neural decoder, prepend_sos=False

def test_text_continuation_strict_masking_and_include_prompt():
    model = make_multimodal_model()

    # bias logits heavily toward non-text openers ([sod_protein], [som_image], [meta]) —
    # strict text continuation (`output_modality = 'text'`) must ignore all of them and stay in text!
    with torch.no_grad():
        bias = torch.full((model.to_text_logits.out_features,), -10.0)
        bias[ord('a')] = 5.0
        bias[model.sod_ids['protein']] = 100.0
        bias[model.som_ids[model.continuous_key_to_id['image']]] = 100.0
        bias[model.meta_id] = 100.0
        model.to_text_logits.weight.zero_()
        model.to_text_logits.bias = nn.Parameter(bias)

    cont = model.sample(
        ('text', 'Once upon '),
        output_modality = 'text',
        max_length = 5,
        text_temperature = 0.,
        show_pbar = False,
    )
    assert cont == 'aaaaa'

    full = model.sample(
        ('text', 'Once upon '),
        output_modality = 'text',
        max_length = 5,
        include_prompt = True,
        text_temperature = 0.,
        show_pbar = False,
    )
    assert full == 'Once upon aaaaa'

def test_discrete_continuation_open_vs_closed_and_free_form(tmp_path: Path):
    model = make_multimodal_model()

    # inspect prefill directly: open_last_discrete=True omits [eod], False includes [eod]
    ctx_open = model.prefill(('protein', 'AEAAK'), open_last_discrete = True)
    ctx_closed = model.prefill(('protein', 'AEAAK'), open_last_discrete = False)
    assert ctx_open.open_discrete == ('protein', None, 5)
    assert ctx_closed.open_discrete is None
    assert ctx_closed.seq_len == ctx_open.seq_len + 1

    # train a tiny model strictly on single causal protein sequence 'ACDEFGHIKL' (plus text prefix)
    torch.manual_seed(11)
    p_model = Transfusion(
        text_codec = TextCodec(),
        modalities = dict(protein = make_fasta_codec()),
        prob_uncond = 0.,
        transformer = dict(dim = 48, depth = 2, heads = 4, dim_head = 12, flash = False),
    )
    opt = AdamW(p_model.parameters(), lr = 1e-2)
    for _ in range(120):
        loss = p_model([[('protein', 'ACDEFGHIKL')]] * 4)
        loss.backward()
        opt.step()
        opt.zero_grad()

    p_model.eval()

    # auto-continue from prefix 'ACDEF' -> suffix 'GHIKL', and full 'ACDEFGHIKL' with include_prompt=True
    suffix = p_model.sample(('protein', 'ACDEF'), output_modality = 'protein', max_length = 12, text_temperature = 0., show_pbar = False)
    assert suffix == 'GHIKL'

    completed_path = tmp_path / 'completed.fasta'
    full = p_model.sample(
        ('protein', 'ACDEF'),
        output_modality = 'protein',
        include_prompt = True,
        save_to = completed_path,
        max_length = 12,
        text_temperature = 0.,
        show_pbar = False,
    )
    assert full == 'ACDEFGHIKL'
    assert completed_path.read_text(encoding = 'utf-8') == '>seq\nACDEFGHIKL\n'

    # continue_modality = False closes [eod] and starts a fresh [sod] (new protein!)
    fresh, ctx_fresh = p_model.sample(
        ('protein', 'ACDEF'),
        output_modality = 'protein',
        continue_modality = False,
        return_prefilled = True,
        max_length = 12,
        text_temperature = 0.,
        show_pbar = False,
    )
    assert isinstance(fresh, str) and len(fresh) >= 1
    # verify ctx_fresh.sample has TWO distinct protein items (closed prompt + new generated protein)
    prot_items = [it for it in ctx_fresh.sample if isinstance(it, tuple) and it[0] == 'protein']
    assert len(prot_items) == 2

    # free-form continuation with continue_modality = True finishes open protein and returns ModalitySample
    free_out = p_model.sample(('protein', 'ACDEF'), continue_modality = True, max_length = 12, text_temperature = 0., show_pbar = False)
    assert isinstance(free_out, ModalitySample)
    assert free_out.decode().only('protein') == 'ACDEFGHIKL'

def test_shaped_discrete_partial_continuation_with_neural_decoder():
    class MockDiscreteDecoder(nn.Module):
        def __init__(self, num_tokens: int, dim_out: int):
            super().__init__()
            self.embed = nn.Embedding(num_tokens, dim_out)

        def forward(self, ids: Tensor) -> Tensor:
            # requires full 2D shape (B, 2, 2)
            assert ids.ndim == 3 and ids.shape[1:] == (2, 2), f'expected (B, 2, 2), got {tuple(ids.shape)}'
            return self.embed(ids)

    torch.manual_seed(3)
    model = Transfusion(
        num_text_tokens = 16,
        modalities = dict(
            vision = Modality(num_tokens = 8, default_shape = (2, 2), num_dim = 2, decoder = MockDiscreteDecoder(8, 5)),
        ),
        transformer = TINY_TF,
    ).eval()

    # partial 2-token prefix of a (2, 2) = 4-token block -> auto-completes remaining 2 tokens and stitches (2, 2) before neural decode!
    full_decoded = model.sample(
        ('vision', tensor([1, 2])),
        output_modality = 'vision',
        include_prompt = True,
        text_temperature = 0.,
        show_pbar = False,
    )
    assert full_decoded.shape == (2, 2, 5)

    # already-full (2, 2) prompt -> auto starts a FRESH (2, 2) block instead of continuing
    fresh_decoded = model.sample(
        ('vision', tensor([[1, 2], [3, 4]])),
        output_modality = 'vision',
        text_temperature = 0.,
        show_pbar = False,
    )
    assert fresh_decoded.shape == (2, 2, 5)

def test_prepend_sos_false_for_single_modality_pretraining():
    torch.manual_seed(4)
    model = Transfusion(
        text_codec = TextCodec(),
        modalities = dict(protein = make_fasta_codec()),
        transformer = TINY_TF,
    ).eval()

    ctx_with_sos = model.prefill(('text', 'abc'), prepend_sos = True)
    ctx_no_sos = model.prefill(('text', 'abc'), prepend_sos = False)
    assert ctx_with_sos.seq_len == 4 # [sos] + 3 bytes
    assert ctx_no_sos.seq_len == 3   # 3 bytes only

    cont = model.sample(('text', 'abc'), output_modality = 'text', prepend_sos = False, max_length = 4, show_pbar = False)
    assert isinstance(cont, str)

# 3. Specific modality sequences: [eos] interception, natural opener handoff, min_tokens, 4-hop + CFG, stop strings, predict_shape

def test_modality_sequence_eos_interception_and_natural_handoff():
    model = make_multimodal_model()
    sod_prot = model.sod_ids['protein']
    dmod = model.get_discrete_modality_info('protein')

    # Case A: model strongly predicts [eos] -> step 0 MUST emit >= 1 text token (min_tokens=1),
    # then intercept [eos] (WITHOUT putting [eos] in KV cache!) and force [sod_protein] -> decode protein!
    with torch.no_grad():
        bias = torch.full((model.to_text_logits.out_features,), -20.0)
        bias[ord('X')] = 5.0
        bias[model.eos_id] = 50.0
        bias[dmod.token_offset + AA_TO_ID['A']] = 5.0
        bias[dmod.eod_id] = 50.0
        model.to_text_logits.weight.zero_()
        model.to_text_logits.bias = nn.Parameter(bias)

    (txt, seq), ctx = model.sample(
        ('text', 'Prompt: '),
        output_modality = ['text', 'protein'],
        return_prefilled = True,
        text_temperature = 0.,
        max_length = 10,
        show_pbar = False,
    )
    assert txt == 'X' # min_tokens=1 forced 1 text token, then [eos] intercepted on token 2!
    assert seq == 'A' # min_tokens=1 forced 1 amino acid, then [eod] closed it!
    # verify [eos] was NEVER committed into ctx.sample!
    for it in ctx.sample:
        if torch.is_tensor(it) and it.dtype == torch.long:
            assert not bool((it == model.eos_id).any())

    # Case B: model strongly predicts [sod_protein] naturally after text -> natural handoff with NO duplicate [sod_protein]!
    with torch.no_grad():
        bias.fill_(-20.0)
        bias[ord('Y')] = 5.0
        bias[sod_prot] = 50.0
        bias[dmod.token_offset + AA_TO_ID['G']] = 5.0
        bias[dmod.eod_id] = 50.0
        model.to_text_logits.bias = nn.Parameter(bias)

    (txt2, seq2), ctx2 = model.sample(
        ('text', 'Prompt: '),
        output_modality = ['text', 'protein'],
        return_prefilled = True,
        text_temperature = 0.,
        max_length = 10,
        show_pbar = False,
    )
    assert txt2 == 'Y'
    assert seq2 == 'G'
    # count [sod_protein] occurrences in ctx2.sample — must be exactly 1 (no duplicate!)
    sod_count = sum(int((it == sod_prot).sum().item()) for it in ctx2.sample if torch.is_tensor(it) and it.dtype == torch.long)
    assert sod_count == 1

def test_four_hop_sequence_and_protein_continue_to_cfg_image():
    model = make_multimodal_model()

    # 4-hop: continue text -> force protein -> force image (with CFG!) -> force text
    t0, prot, img, t1 = model.sample(
        ('text', 'Design: '),
        output_modality = [
            Generate('text', max_tokens = 4),
            Generate('protein', max_tokens = 5),
            Generate('image', shape = (4, 4), steps = 2, cfg_scale = 2.0),
            Generate('text', max_tokens = 4),
        ],
        show_pbar = False,
    )
    assert isinstance(t0, str) and len(t0) >= 1
    assert isinstance(prot, str) and len(prot) >= 1 and all(c in AMINO_ACIDS for c in prot)
    assert isinstance(img, Image.Image) and img.size == (4, 4)
    assert isinstance(t1, str)

    # continue protein -> continuous image with CFG -> text (exercises merged discrete history in uncond_history!)
    p_rest, img2, t2 = model.sample(
        ('protein', 'AEAA'),
        output_modality = [
            Generate('protein', max_tokens = 4),
            Generate('image', shape = (4, 4), steps = 2, cfg_scale = 2.0),
            Generate('text', max_tokens = 4),
        ],
        show_pbar = False,
    )
    assert isinstance(p_rest, str) and all(c in AMINO_ACIDS for c in p_rest)
    assert isinstance(img2, Image.Image) and img2.size == (4, 4)
    assert isinstance(t2, str)

def test_stop_strings_and_predict_shape_continuous():
    model = make_multimodal_model()

    # stop on single-char '\n' (token-ID fast path) and multi-char 'END'
    with torch.no_grad():
        model.to_text_logits.weight.zero_()
        # emit 'a' then '\n' by using a stateful hook
        seq_ids = [ord('h'), ord('i'), ord('\n'), ord('x')]
        step = {'i': 0}
        orig_forward = model.to_text_logits.forward

        def fake_logits(x):
            idx = seq_ids[min(step['i'], len(seq_ids) - 1)]
            step['i'] += 1
            out = torch.full((*x.shape[:-1], model.to_text_logits.out_features), -50.0, device = x.device, dtype = x.dtype)
            out[..., idx] = 50.0
            return out

        model.to_text_logits.forward = fake_logits
        try:
            out = model.sample(
                ('text', 'go: '),
                output_modality = Generate('text', max_tokens = 10, stop = '\n'),
                text_temperature = 0.,
                show_pbar = False,
            )
            assert out == 'hi'

            # multi-char stop string 'END'
            seq_ids = [ord(c) for c in 'okENDmore']
            step['i'] = 0
            out2 = model.sample(
                ('text', 'go: '),
                output_modality = Generate('text', max_tokens = 12, stop = 'END'),
                text_temperature = 0.,
                show_pbar = False,
            )
            assert out2 == 'ok'
        finally:
            model.to_text_logits.forward = orig_forward

    # predict_shape = True on variable-length continuous audio (predicted '6' -> 6-sample waveform; garbage -> safe fallback to 8)
    aud_som = model.som_ids[model.continuous_key_to_id['audio']]
    char_6 = int(model.char_tokenizer('6')[0].item())
    with torch.no_grad():
        # call 0: prefill('say six'), call 1: extend([meta]) -> '6', call 2: after '6' -> [som_audio]
        seq_ids = [0, char_6, aud_som]
        step = {'i': 0}
        orig_forward = model.to_text_logits.forward

        def fake_meta_logits(x):
            idx = seq_ids[min(step['i'], len(seq_ids) - 1)]
            step['i'] += 1
            out = torch.full((*x.shape[:-1], model.to_text_logits.out_features), -50.0, device = x.device, dtype = x.dtype)
            out[..., idx] = 50.0
            return out

        model.to_text_logits.forward = fake_meta_logits
        try:
            wav6 = model.sample(
                ('text', 'say six'),
                output_modality = Generate('audio', predict_shape = True, steps = 2, cfg_scale = 1.),
                text_temperature = 0.,
                show_pbar = False,
            )
            assert torch.is_tensor(wav6) and wav6.shape == (6,)
        finally:
            model.to_text_logits.forward = orig_forward

    # untrained fallback safety (never OOMs even if random digits exceed max_length)
    wav_fb = model.sample(
        ('text', 'say default'),
        output_modality = Generate('audio', predict_shape = True, steps = 2, cfg_scale = 1.),
        max_length = 16,
        show_pbar = False,
    )
    assert torch.is_tensor(wav_fb) and wav_fb.ndim == 1 and 1 <= wav_fb.shape[0] <= 16

# 4. Inline Generate(...) templates, batched sample_many, sample_next, EMA, raw forward, continuous-only, and VAE+codec

def test_inline_template_and_batched_sample_many_and_ema(tmp_path: Path):
    model = make_multimodal_model()
    fasta_in = tmp_path / 'target.fasta'
    fasta_in.write_text('>t\nAEAAK\n', encoding = 'utf-8')
    binder_out = tmp_path / 'binder.fasta'

    # Level 4 inline template: fixed + Generate + fixed + Generate + fixed + Generate
    sampled, ctx = model.sample(
        [
            ('text', 'Target: '),
            ('protein', fasta_in),
            ('text', '\nReasoning: '),
            Generate('text', max_tokens = 4),
            ('text', '\nBinder: '),
            Generate('protein', max_tokens = 5, save_to = binder_out),
            ('text', '\nPreview: '),
            Generate('image', shape = (4, 4), steps = 2, cfg_scale = 1.),
        ],
        return_prefilled = True,
        show_pbar = False,
    )
    assert isinstance(sampled, ModalitySample)
    assert sampled.count('protein') == 2
    assert sampled.count('image') == 1
    assert binder_out.exists()
    decoded = sampled.decode()
    assert isinstance(decoded.only('image'), Image.Image)

    # unconditional modality sequence (prompt = None)
    u_txt, u_seq = model.sample(output_modality = [Generate('text', max_tokens = 4), Generate('protein', max_tokens = 5)], show_pbar = False)
    assert isinstance(u_txt, str) and isinstance(u_seq, str)

    # batched sample_many with single output + multi-hop sequence (including mixed natural opener vs intercepted [eos])
    batch_seqs = model.sample_many(
        [('text', 'helix'), ('text', 'sheet'), ('protein', fasta_in)],
        output_modality = Generate('protein', max_tokens = 5),
        cfg_scale = 1.,
        show_pbar = False,
    )
    assert len(batch_seqs) == 3 and all(isinstance(s, str) and len(s) >= 1 for s in batch_seqs)

    batch_chains = model.sample_many(
        [('text', 'a'), ('text', 'b')],
        output_modality = [Generate('text', max_tokens = 3), Generate('protein', max_tokens = 4), Generate('image', shape = (4, 4), steps = 2, cfg_scale = 1.)],
        show_pbar = False,
    )
    assert len(batch_chains) == 2
    for row in batch_chains:
        assert isinstance(row[0], str) and isinstance(row[1], str) and isinstance(row[2], Image.Image)

    # heterogeneous inline templates in sample_many (full + return_only_generated)
    het = model.sample_many(
        [
            [('text', 'hi'), Generate('protein', max_tokens = 4)],
            [('protein', fasta_in), Generate('text', max_tokens = 4)],
        ],
        show_pbar = False,
    )
    assert len(het) == 2 and all(isinstance(s, ModalitySample) and len(s) == 2 for s in het)

    het_gen = model.sample_many(
        [
            [('text', 'hi'), Generate('protein', max_tokens = 4)],
            [('protein', fasta_in), Generate('text', max_tokens = 4)],
        ],
        return_only_generated = True,
        show_pbar = False,
    )
    assert len(het_gen) == 2 and all(isinstance(s, ModalitySample) and len(s) == 1 for s in het_gen)
    assert het_gen[0].count('protein') == 1 and het_gen[1].count('text') == 1

    # prefill + sample_next closed-loop with output_modality
    ctx0 = model.prefill(('text', 'helix'), cache_uncond = True)
    seq1, ctx1 = model.sample_next(prefilled = ctx0, output_modality = Generate('protein', max_tokens = 4), cfg_scale = 1.)
    img1, ctx2 = model.sample_next(prefilled = ctx1, output_modality = Generate('image', shape = (4, 4), steps = 2, cfg_scale = 2.))
    assert isinstance(seq1, str) and isinstance(img1, Image.Image)

    # EMA forwarding works on sample, sample_next, save
    ema = model.create_ema(beta = 0.9)
    ema_seq = ema.sample(('text', 'helix'), output_modality = Generate('protein', max_tokens = 4), cfg_scale = 1., show_pbar = False)
    assert isinstance(ema_seq, str)
    ema_seq2, _ = ema.sample_next(('text', 'helix'), output_modality = Generate('protein', max_tokens = 4), cfg_scale = 1.)
    assert isinstance(ema_seq2, str)

    # raw auto-encoding inside model.forward() (lists of tuples + dicts + raw ModalitySample)
    model.train()
    loss = model([
        [('text', 'helix'), ('protein', fasta_in)],
        dict(text = 'sheet', protein = 'VTVT'),
        ModalitySample([('text', 'turn'), ('protein', 'GPGN')], allow_raw = True),
    ])
    assert torch.isfinite(loss)
    loss.backward()

def test_vae_unprocessed_and_register_codec_and_continuous_only(tmp_path: Path):
    # VAE encoder/decoder + ImageCodec: normal returns PIL.Image, return_unprocessed_modalities returns latent Tensor
    enc = nn.Conv2d(3, 4, 1)
    dec = nn.Conv2d(4, 3, 1)
    model = Transfusion(
        text_codec = TextCodec(),
        modalities = dict(
            image = Modality(dim_latent = 4, channel_first = True, encoder = enc, decoder = dec, default_shape = (4, 4), codec = ImageCodec(size = 4)),
        ),
        transformer = TINY_TF,
    ).eval()

    img = model.sample(('text', 'cube'), output_modality = 'image', modality_steps = 2, cfg_scale = 1., show_pbar = False)
    assert isinstance(img, Image.Image) and img.size == (4, 4)

    lat = model.sample(('text', 'cube'), output_modality = 'image', return_unprocessed_modalities = True, modality_steps = 2, cfg_scale = 1., show_pbar = False)
    assert torch.is_tensor(lat) and lat.shape == (4, 4, 4)

    # register_codec post-init (checkpoint loading workflow)
    bare_model = Transfusion(
        num_text_tokens = 256,
        modalities = dict(protein = Modality(num_tokens = len(AMINO_ACIDS))),
        transformer = TINY_TF,
    ).eval()
    bare_model.register_codec('text', TextCodec()).register_codec('protein', make_fasta_codec())
    seq = bare_model.sample(('text', 'helix'), output_modality = 'protein', max_length = 4, cfg_scale = 1., show_pbar = False)
    assert isinstance(seq, str)

    # continuous-only model (num_text_tokens = 0) with ImageCodec
    cont_only = Transfusion(
        num_text_tokens = 0,
        modalities = dict(image = ImageCodec(size = 4)),
        transformer = TINY_TF,
    ).eval()
    out_img = cont_only.sample(output_modality = 'image', modality_steps = 2, show_pbar = False)
    assert isinstance(out_img, Image.Image) and out_img.size == (4, 4)

# 5. End-to-end mini-training behavioral test: causal text + protein continuation AND text -> protein sequence

def test_end_to_end_trained_text_and_protein_continuation_and_sequence(tmp_path: Path):
    torch.manual_seed(42)
    model = Transfusion(
        text_codec = TextCodec(),
        modalities = dict(protein = make_fasta_codec()),
        prob_uncond = 0.,
        transformer = dict(dim = 64, depth = 2, heads = 4, dim_head = 16, flash = False),
    )
    opt = AdamW(model.parameters(), lr = 8e-3)

    # train jointly on: text -> protein, protein -> text, so one model learns both continuation and switching
    pairs = [
        ('alpha helix', 'AEAAKAEAAK'),
        ('beta sheet',  'VTVTVTVT'),
    ]
    for _ in range(180):
        batch = []
        for label, seq in pairs:
            batch.append([('text', label), ('protein', seq)])
            batch.append([('protein', seq), ('text', label)])
        loss = model(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()

    model.eval()

    # 1) partial text -> complete text -> force protein!
    rest_text, seq = model.sample(
        ('text', 'alpha '),
        output_modality = ['text', 'protein'],
        max_length = 24,
        text_temperature = 0.,
        cfg_scale = 1.,
        show_pbar = False,
    )
    assert rest_text == 'helix'
    assert seq == 'AEAAKAEAAK'

    # 2) protein file -> text label
    fa = tmp_path / 'sheet.fasta'
    fa.write_text('>sheet\nVTVTVTVT\n', encoding = 'utf-8')
    label = model.sample(
        ('protein', fa),
        output_modality = 'text',
        max_length = 24,
        text_temperature = 0.,
        cfg_scale = 1.,
        show_pbar = False,
    )
    assert label == 'beta sheet'

    # 3) partial protein -> continue protein -> explain in text!
    p_rest, desc = model.sample(
        ('protein', 'VTVT'),
        output_modality = ['protein', 'text'],
        max_length = 24,
        text_temperature = 0.,
        cfg_scale = 1.,
        show_pbar = False,
    )
    assert p_rest == 'VTVT'
    assert desc == 'beta sheet'

def test_batched_mixed_eos_vs_natural_opener_and_error_guards():
    model = make_multimodal_model(include_learned = True)
    sod_prot = model.sod_ids['protein']
    dmod = model.get_discrete_modality_info('protein')

    # in one batch of 2: row 0 emits [sod_protein] naturally after 1 text char, while row 1 emits [eos] (intercepted) ->
    # both reconcile cleanly at the hop boundary with no duplicate [sod_protein] and no [eos] in KV cache!
    with torch.no_grad():
        batch_calls = {'n': 0}
        single_calls = {'n': 0}
        orig_forward = model.to_text_logits.forward

        def mixed_logits(x):
            out = torch.full((*x.shape[:-1], model.to_text_logits.out_features), -50.0, device = x.device, dtype = x.dtype)
            if x.shape[0] == 2:
                n = batch_calls['n']
                batch_calls['n'] += 1
                if n == 0: # prefill logits -> both emit 1 text char ('A', 'B')
                    out[0, ..., ord('A')] = 50.0
                    out[1, ..., ord('B')] = 50.0
                elif n == 1: # step 1 in text hop -> row 0 naturally emits [sod_protein], row 1 emits [eos]
                    out[0, ..., sod_prot] = 50.0
                    out[1, ..., model.eos_id] = 50.0
                else: # discrete step 1 (after first amino acid) -> emit [eod] for both
                    out[..., dmod.eod_id] = 50.0
            else:
                # single-element call 0: commit row 0's natural [sod_protein] -> first amino acid 'C'
                # single-element call 1: extend row 1 with forced [sod_protein] -> first amino acid 'D'
                s = single_calls['n']
                single_calls['n'] += 1
                aa = 'C' if s == 0 else 'D'
                out[..., dmod.token_offset + AA_TO_ID[aa]] = 50.0
            return out

        model.to_text_logits.forward = mixed_logits
        try:
            rows, ctxs = model.sample_many(
                [('text', 'p0'), ('text', 'p1')],
                output_modality = ['text', 'protein'],
                return_prefilled = True,
                text_temperature = 0.,
                max_length = 8,
                show_pbar = False,
            )
        finally:
            model.to_text_logits.forward = orig_forward

    assert rows == [['A', 'C'], ['B', 'D']]
    for ctx in ctxs:
        sod_count = sum(int((it == sod_prot).sum().item()) for it in ctx.sample if torch.is_tensor(it) and it.dtype == torch.long)
        assert sod_count == 1
        for it in ctx.sample:
            if torch.is_tensor(it) and it.dtype == torch.long:
                assert not bool((it == model.eos_id).any())

    # validation & conflict guards
    for fn, match in (
        (lambda: model.sample('hi', output_modality = 'protein', force_modality_at_start = 'protein'), 'both'),
        (lambda: model.sample(['hi', Generate('protein')], output_modality = 'protein'), 'inline'),
        (lambda: model.sample('hi', output_modality = ['text', 'text']), 'consecutive'),
        (lambda: model.sample('hi', output_modality = 'cls'), 'learned'),
        (lambda: model.sample('hi', output_modality = 'image', continue_modality = True), 'only supported for text and discrete'),
        (lambda: model.sample('hi', output_modality = []), 'cannot be empty'),
        (lambda: model.sample('hi', output_modality = 'protein', return_unprocessed_modalities = True, save_to = 'x.fasta'), 'return_unprocessed_modalities'),
    ):
        with pytest.raises(AssertionError, match = match):
            fn()

def test_dogfooded_upgrades_list_encoding_allow_eos_batched_save_and_prefilled_uncond(tmp_path: Path):
    # 1. AudioCodec with `from_features` only (no `to_features`) works with dim_latent = 2 (train_any_order_mnist pattern)
    #    + Python list/int auto-encoding for `order` and `text` + batched `save_to = [p0, p1]`
    torch.manual_seed(0)
    aud_codec = AudioCodec(sample_rate = 8000, from_features = lambda feat: feat[:, 0].clamp(-1., 1.))
    m_ao = Transfusion(
        num_text_tokens = 10,
        modalities = dict(
            order = Modality(num_tokens = 3, default_shape = (3,), num_dim = 1),
            audio = Modality(dim_latent = 2, default_shape = (6,), num_dim = 1, codec = aud_codec),
        ),
        transformer = TINY_TF,
    ).eval()

    wav_paths = [tmp_path / f'batch_{i}.wav' for i in range(2)]
    auds = m_ao.sample_many(
        [[('order', [0, 1, 2]), ('text', 3)], [('order', (0, 1, 2)), ('text', 7)]],
        output_modality = 'audio',
        output_format = 'tensor',
        save_to = wav_paths,
        modality_steps = 2,
        cfg_scale = 1.,
        show_pbar = False,
    )
    assert len(auds) == 2 and all(a.shape == (6, 2) for a in auds)
    assert all(p.exists() and p.read_bytes().startswith(b'RIFF') for p in wav_paths)

    # 2. allow_eos = False prevents premature stop even when eos_id logit is sky-high (train_text_only pattern)
    m_txt = Transfusion(text_codec = TextCodec(), transformer = TINY_TF).eval()
    with torch.no_grad():
        bias = torch.full((m_txt.to_text_logits.out_features,), -10.0)
        bias[ord('z')] = 5.0
        bias[m_txt.eos_id] = 100.0
        m_txt.to_text_logits.weight.zero_()
        m_txt.to_text_logits.bias = nn.Parameter(bias)

    cont = m_txt.sample(
        ('text', 'hi'),
        output_modality = Generate('text', max_tokens = 5, allow_eos = False),
        prepend_sos = False,
        text_temperature = 0.,
        show_pbar = False,
    )
    assert cont == 'zzzzz'

    # 3. prefilled + prompts + uncond_prompts + output_modality (train_lunar_adv_flow CFG RL pattern)
    torch.manual_seed(1)
    m_rl = Transfusion(
        num_text_tokens = 2,
        modalities = dict(
            state = Modality(dim_latent = 4, default_shape = (1,)),
            adv = Modality(dim_latent = 1, default_shape = (1,)),
            action = Modality(dim_latent = 2, default_shape = (1,)),
        ),
        transformer = TINY_TF,
    ).eval()
    s_ctx = m_rl.prefill_many([[('state', randn(1, 4))], [('state', randn(1, 4))]])
    noise = randn(1, 2)
    act_nocfg = m_rl.sample_many(
        [[('adv', torch.ones(1, 1))], [('adv', torch.ones(1, 1))]],
        prefilled = s_ctx,
        output_modality = ('action', (1,)),
        init_modality_noise = noise,
        modality_steps = 2,
        cfg_scale = 1.0,
        return_unprocessed_modalities = True,
        show_pbar = False,
    )
    act_cfg = m_rl.sample_many(
        [[('adv', torch.ones(1, 1))], [('adv', torch.ones(1, 1))]],
        prefilled = s_ctx,
        output_modality = ('action', (1,)),
        init_modality_noise = noise,
        modality_steps = 2,
        cfg_scale = 3.0,
        uncond_prompts = [[('adv', -torch.ones(1, 1))], [('adv', -torch.ones(1, 1))]],
        return_unprocessed_modalities = True,
        show_pbar = False,
    )
    assert len(act_cfg) == 2 and act_cfg[0].shape == (1, 2)
    # verify uncond_prompts actually participated in CFG (outputs differ from cfg_scale=1.0)
    assert not torch.allclose(act_nocfg[0], act_cfg[0], atol = 1e-5)

    # 4. fallback_to_default_shape_if_invalid=True auto-predicts variable shape on single continuous modality
    m_var = Transfusion(
        text_codec = TextCodec(),
        fallback_to_default_shape_if_invalid = True,
        modalities = dict(speech = Modality(dim_latent = 4, default_shape = (8,), num_dim = 1)),
        transformer = TINY_TF,
    ).eval()
    som_id = m_var.som_ids[0]
    char_5 = int(m_var.char_tokenizer('5')[0].item())
    with torch.no_grad():
        seq_ids = [0, char_5, som_id]
        step = {'i': 0}
        orig_fwd = m_var.to_text_logits.forward

        def fake_var(x):
            idx = seq_ids[min(step['i'], len(seq_ids) - 1)]
            step['i'] += 1
            out = torch.full((*x.shape[:-1], m_var.to_text_logits.out_features), -50.0, device = x.device, dtype = x.dtype)
            out[..., idx] = 50.0
            return out

        m_var.to_text_logits.forward = fake_var
        try:
            out_sp = m_var.sample(('text', 'five'), output_modality = 'speech', modality_steps = 2, cfg_scale = 1., text_temperature = 0., show_pbar = False)
            assert out_sp.shape == (5, 4)
        finally:
            m_var.to_text_logits.forward = orig_fwd

# 6. Automagic modality inference (inputs, outputs, codec helpers) & clear ambiguity guidance

def test_automagic_modality_inference_and_disambiguation_errors(tmp_path: Path):
    from dataclasses import dataclass

    @dataclass
    class ActionStruct:
        xyz: Tensor
        grip: Tensor

    class CustomMol:
        def __init__(self, smiles: str):
            self.smiles = smiles

    mol_codec = FieldCodec(
        num_tokens = 16,
        encode = lambda m: tensor([ord(c) % 16 for c in m.smiles], dtype = torch.long),
        decode = lambda t: CustomMol(''.join(chr(65 + i) for i in t.tolist())),
        raw_repr = 'mol',
    ).register_type(CustomMol, 'mol')

    torch.manual_seed(0)
    model = Transfusion(
        text_codec = TextCodec(),
        modalities = dict(
            protein = make_fasta_codec(),
            image = ImageCodec(size = 4),
            audio = AudioCodec(sample_rate = 8000, default_shape = 8),
            actions = StructCodec(dict(xyz = 3, grip = 1), dataclass_type = ActionStruct, default_shape = 2),
            mol = mol_codec,
        ),
        transformer = TINY_TF,
    ).eval()

    img_path = tmp_path / 'cat.png'
    pil_in = Image.new('RGB', (4, 4), color = (10, 200, 30))
    pil_in.save(img_path)

    fasta_path = tmp_path / 'pep.fasta'
    fasta_path.write_text('>p\nAEAAK\n', encoding = 'utf-8')

    # 1. Bare rich inputs: PIL.Image round-trip, existing string paths, np.ndarray, StructCodec dict & dataclass, custom type, bare float tensor
    img = model.sample('a cat', save_to = tmp_path / 'gen.png', modality_steps = 2, cfg_scale = 1., show_pbar = False)
    assert isinstance(img, Image.Image) and (tmp_path / 'gen.png').exists()

    cap_from_pil = model.sample(img, output_modality = 'text', max_length = 4, cfg_scale = 1., show_pbar = False)
    assert isinstance(cap_from_pil, str)

    cap_from_str_path = model.sample(str(img_path), output_modality = 'text', max_length = 4, cfg_scale = 1., show_pbar = False)
    assert isinstance(cap_from_str_path, str)

    cap_from_fasta_str = model.sample(str(fasta_path), output_modality = 'text', max_length = 4, cfg_scale = 1., show_pbar = False)
    assert isinstance(cap_from_fasta_str, str)

    np_img = np.zeros((4, 4, 3), dtype = np.uint8)
    cap_from_np = model.sample(np_img, output_modality = 'text', max_length = 4, cfg_scale = 1., show_pbar = False)
    assert isinstance(cap_from_np, str)

    act_dict = dict(xyz = torch.zeros(2, 3), grip = torch.zeros(2, 1))
    cap_from_struct_dict = model.sample(act_dict, output_modality = 'text', max_length = 4, cfg_scale = 1., show_pbar = False)
    assert isinstance(cap_from_struct_dict, str)

    act_dc = ActionStruct(xyz = torch.zeros(2, 3), grip = torch.zeros(2, 1))
    cap_from_dc = model.sample(act_dc, output_modality = 'text', max_length = 4, cfg_scale = 1., show_pbar = False)
    assert isinstance(cap_from_dc, str)

    cap_from_custom = model.sample(CustomMol('CCO'), output_modality = 'text', max_length = 4, cfg_scale = 1., show_pbar = False)
    assert isinstance(cap_from_custom, str)

    # bare float tensor with unique continuous shape (3, 4, 4) -> 'image', (8, 1) -> 'audio'
    cap_from_img_tensor = model.sample(torch.rand(3, 4, 4), output_modality = 'text', max_length = 4, cfg_scale = 1., show_pbar = False)
    cap_from_aud_tensor = model.sample(torch.rand(8, 1), output_modality = 'text', max_length = 4, cfg_scale = 1., show_pbar = False)
    assert isinstance(cap_from_img_tensor, str) and isinstance(cap_from_aud_tensor, str)

    # bare objects directly in training forward()
    model.train()
    loss = model([[pil_in, 'a green square'], [act_dc, 'push']])
    assert torch.isfinite(loss)
    loss.backward()
    model.eval()

    # 2. Output auto-inference from save_to extension & output_format & output_modality = 'auto'
    seq_from_save = model.sample('helix', save_to = tmp_path / 'inferred.fasta', max_length = 5, cfg_scale = 1., show_pbar = False)
    assert isinstance(seq_from_save, str) and (tmp_path / 'inferred.fasta').exists()

    png_bytes = model.sample('cat', output_format = '.png', modality_steps = 2, cfg_scale = 1., show_pbar = False)
    assert isinstance(png_bytes, bytes) and png_bytes.startswith(b'\x89PNG')

    pil_from_fmt = model.sample('cat', output_format = 'pil', modality_steps = 2, cfg_scale = 1., show_pbar = False)
    assert isinstance(pil_from_fmt, Image.Image)

    # directory path with a dot (not a known codec ext) still stays a free-form ModalitySample bundle!
    dot_dir = tmp_path / 'run_v1.0'
    free_s = model.sample('helix', save_to = dot_dir, max_length = 3, cache_kv = True, show_pbar = False)
    assert isinstance(free_s, ModalitySample) and (dot_dir / 'manifest.json').exists()

    # output_modality = 'auto' on a 2-modality model picks the other modality; errors on >2 modalities!
    m2 = Transfusion(text_codec = TextCodec(), modalities = dict(protein = make_fasta_codec()), transformer = TINY_TF).eval()
    assert isinstance(m2.sample('helix', output_modality = 'auto', max_length = 4, show_pbar = False), str)
    assert isinstance(m2.sample(fasta_path, output_modality = 'auto', max_length = 4, show_pbar = False), str)
    with pytest.raises(AssertionError, match = r"cannot unambiguously infer `output_modality = 'auto'`"):
        model.sample('helix', output_modality = 'auto', max_length = 4, show_pbar = False)

    # 3. Bare model.encode / decode / convert / save without modality key
    assert model.encode(pil_in).shape == (3, 4, 4)
    assert model.encode(fasta_path).shape == (5,)
    assert isinstance(model.decode(torch.rand(3, 4, 4)), Image.Image)
    assert model.convert('AEAAK', to = '.fasta') == b'>seq\nAEAAK\n'
    assert isinstance(model.convert(pil_in, to = 'numpy'), np.ndarray)
    saved_img = model.save(pil_in, tmp_path / 'saved_auto.png')
    saved_fa = model.save('AEAAK', tmp_path / 'saved_auto.fasta')
    assert saved_img.exists() and saved_fa.read_text(encoding = 'utf-8') == '>seq\nAEAAK\n'

    # 4. Ambiguity errors guide the researcher with exact disambiguation syntax
    m_ambig = Transfusion(
        text_codec = TextCodec(),
        modalities = dict(
            rgb = ImageCodec(size = 4),
            depth = ImageCodec(size = 4),
            obs = Modality(dim_latent = 4, num_dim = 1, default_shape = (2,)),
            act = Modality(dim_latent = 4, num_dim = 1, default_shape = (2,)),
        ),
        transformer = TINY_TF,
    ).eval()

    with pytest.raises(AssertionError, match = r"ambiguous.*'rgb'.*'depth'.*\('rgb', value\) or \('depth', value\)"):
        m_ambig.sample(pil_in, output_modality = 'text', max_length = 4, show_pbar = False)

    with pytest.raises(AssertionError, match = r"ambiguous.*'rgb'.*'depth'"):
        m_ambig.sample(str(img_path), output_modality = 'text', max_length = 4, show_pbar = False)

    with pytest.raises(AssertionError, match = r"ambiguous.*output_modality = 'rgb' or output_modality = 'depth'"):
        m_ambig.sample('cat', save_to = tmp_path / 'ambig.png', modality_steps = 2, show_pbar = False)

    with pytest.raises(AssertionError, match = r"ambiguous.*'obs'.*'act'.*\('obs', value\) or \('act', value\)"):
        m_ambig.sample(torch.rand(2, 4), output_modality = 'text', max_length = 4, show_pbar = False)

    with pytest.raises(AssertionError, match = r"ambiguous.*model\.save\('rgb', value"):
        m_ambig.save(pil_in, tmp_path / 'ambig_save.png')

    with pytest.raises(AssertionError, match = r"cannot infer modality for dict\(keys=\['bogus'\]\)"):
        model.sample(dict(bogus = 1), output_modality = 'text', max_length = 4, show_pbar = False)



