from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
param = pytest.mark.parametrize

import torch
from torch import nn, randint, randn, tensor
from einops.layers.torch import Rearrange

from transfusion_pytorch import (
    AudioCodec,
    Chunk,
    FieldCodec,
    ImageCodec,
    Modality,
    ModalityBatch,
    ModalityItem,
    ModalitySample,
    NumpyCodec,
    SampleSchema,
    SelfMaskedRepTraining,
    StructCodec,
    TensorCodec,
    TextCodec,
    Transfusion,
    create_dataloader,
    print_modality_sample,
    to_shapes,
)
from transfusion_pytorch.modality_processing import (
    normalize_item_spec,
    parse_modality_item,
    validate_modality,
)
from transfusion_pytorch.transfusion import apply_fn_modality_type

# helpers

def make_model(*, dim = 32, depth = 2, include_learned = True):
    modalities = dict(
        image = Modality(dim_latent = 4, channel_first = True, default_shape = (2, 2), num_dim = 2),
        audio = Modality(dim_latent = 6, default_shape = 3, num_dim = 1),
        code = Modality(num_tokens = 8, default_shape = 2, num_dim = 1),
    )

    if include_learned:
        modalities['q'] = Modality(
            num_learned_tokens = 2,
            attend_to = ('text', 'image', 'audio'),
            head = nn.Linear(dim, 1),
        )

    return Transfusion(
        num_text_tokens = 16,
        block_causal = True,
        prob_uncond = 0.,
        modalities = modalities,
        transformer = dict(dim = dim, depth = depth, heads = 4, dim_head = dim // 4, flash = False),
    )

def make_sample():
    return ModalitySample([
        tensor([1, 2, 3]),
        ('image', randn(4, 2, 2)),
        ('code', tensor([2, 5])),
        ('audio', randn(3, 6), 0.5),
        'q',
    ])

# modality item

def test_modality_item():
    x = randn(4, 2, 2)
    item = ModalityItem('image', x, 0.5)

    assert isinstance(item, tuple)
    assert item[0] == 'image'
    assert torch.equal(item[1], x)
    assert item[2] == 0.5
    assert item.key == 'image' and item.modality_type == 'image'
    assert torch.equal(item.value, x) and torch.equal(item.tensor, x)
    assert item.shape == (4, 2, 2) and item.dtype == x.dtype and not item.is_raw
    assert 'image' in repr(item) and 'loss_weight=0.5' in repr(item)

    updated = item.with_loss_weight(0.25).with_key('obs')
    assert updated.key == 'obs' and updated.loss_weight == 0.25

    assert item.to(dtype = torch.float64).dtype == torch.float64
    assert ModalityItem('code', tensor([1, 2])).to(dtype = torch.float16).dtype == torch.long
    assert torch.equal(item.clone().detach().cpu().tensor, x)

    raw = ModalityItem('image', Path('obs.png'), allow_raw = True)
    assert raw.is_raw and raw.value == Path('obs.png') and raw.shape is None

@param('make_bad,match', [
    (lambda x: ModalityItem(True, x), 'bool'),
    (lambda x: ModalityItem('', x), 'empty'),
    (lambda x: ModalityItem(-1, x), 'non-negative'),
    (lambda x: ModalityItem('image', None), 'cannot be None'),
    (lambda x: ModalityItem('image', 'not_a_tensor'), 'allow_raw'),
    (lambda x: ModalityItem('text', randn(4)), 'int32 or torch.int64'),
    (lambda x: ModalityItem('image', x, -0.1), '>= 0'),
    (lambda x: ModalityItem('image', x, float('nan')), 'finite'),
    (lambda x: ModalityItem('image', x, float('inf')), 'finite'),
    (lambda x: ModalityItem('image', x, tensor([1, 2], dtype = torch.long)), 'Bool or Float'),
    (lambda x: ModalityItem('image', x, tensor([-1., 1.])), '>= 0'),
    (lambda x: ModalityItem('image', x, []), 'empty'),
])
def test_modality_item_guards(make_bad, match):
    with pytest.raises(AssertionError, match = match):
        make_bad(randn(4, 2, 2))

# modality sample

def test_modality_sample_queries_and_slicing():
    t1, t2 = tensor([1, 2, 3]), tensor([4, 5])
    img1, img2, aud = randn(4, 2, 2), randn(4, 2, 2), randn(3, 6)

    sample = (
        ModalitySample()
        .add('text', t1)
        .add('image', img1, loss_weight = 0.5)
        .add('text', t2)
        .add('image', img2, tag = 'second_img')
        .add('audio', aud)
        .add('q')
    )

    assert len(sample) == 6
    assert sample.keys == ('text', 'image', 'text', 'image', 'audio', 'q')
    assert sample.modality_keys == ('text', 'image', 'audio', 'q')
    assert sample.order == sample.keys
    assert 'image' in sample and 'audio' in sample and 'video' not in sample
    assert sample.count('image') == 2 and sample.count('audio') == 1
    assert to_shapes(sample) == [
        ('text', (3,)), ('image', (4, 2, 2)), ('text', (2,)), ('image', (4, 2, 2)), ('audio', (3, 6)), ('q', None)
    ]

    # sequence / list backwards compatibility

    assert torch.is_tensor(sample[0]) and torch.equal(sample[0], t1)
    assert isinstance(sample[1], ModalityItem) and sample[1].modality_type == 'image'
    assert isinstance(sample[3], Chunk) and sample[3].tag == 'second_img'
    assert sample[5] == 'q'
    assert isinstance(sample[1:4], ModalitySample) and len(sample[1:4]) == 3
    assert ModalitySample() == [] and sample == list(sample)

    # extraction & slicing

    assert torch.equal(sample.only('audio'), aud)
    assert torch.equal(sample.first('image'), img1)
    assert torch.equal(sample.last('image'), img2)
    assert sample.first('missing', default = None) is None
    assert sample.last('missing', default = 'fallback') == 'fallback'

    assert torch.equal(sample.text, tensor([1, 2, 3, 4, 5]))
    assert ModalitySample([tensor(7)]).text.shape == (1,)
    assert len(sample.texts) == 2

    assert sample.stack('image').shape == (2, 4, 2, 2)
    assert sample.cat('image', dim = -1).shape == (4, 2, 4)
    assert sample.select('image', 'audio').keys == ('image', 'image', 'audio')
    assert sample.drop('q', 'text').keys == ('image', 'image', 'audio')
    assert sample.modalities.keys == ('image', 'image', 'audio', 'q')
    assert list(sample.by_modality().keys()) == ['text', 'image', 'audio', 'q']
    assert sample.after('image', occurrence = 0).keys == ('text', 'image', 'audio', 'q')
    assert sample.after('image', occurrence = 1).keys == ('audio', 'q')
    assert sample.before('audio').keys == ('text', 'image', 'text', 'image')

def test_modality_sample_transforms():
    t1, t2 = tensor([1, 2, 3]), tensor([4, 5])
    img, aud = randn(4, 2, 2), randn(3, 6)

    sample = (
        ModalitySample()
        .add('text', t1)
        .add('image', img, loss_weight = 0.5, tag = 'obs')
        .add('audio', aud)
        .add('q')
    )

    combined = ModalitySample.of(t1) + ModalitySample.of(t2, ('audio', aud))
    merged = combined.concat_contiguous_text()
    assert len(combined) == 3 and len(merged) == 2
    assert torch.equal(merged[0], tensor([1, 2, 3, 4, 5]))

    ctx = sample.as_context()
    assert ctx[0][1] == 0.0 and ctx[1].loss_weight == 0.0 and ctx[3] == 'q'
    assert sample.with_loss_weight('audio', 2.0)[2].loss_weight == 2.0

    mapped = sample.map(lambda x: x * 2., modality = 'audio')
    assert torch.allclose(mapped.only('audio'), aud * 2.)
    assert torch.equal(mapped.only('image'), img)

    casted = sample.to(dtype = torch.float64)
    assert casted[0].dtype == torch.long and casted.only('audio').dtype == torch.float64

    replaced = sample.replace(0, tensor([9]))
    assert torch.equal(replaced[0], tensor([9]))
    assert 'ModalitySample([' in repr(sample) and "tag='obs'" in repr(sample)
    print_modality_sample(sample)

def test_modality_sample_query_and_immutability_guards():
    sample = ModalitySample([('image', randn(4, 2, 2)), ('image', randn(4, 3, 3))])

    with pytest.raises(TypeError, match = 'immutable'):
        sample[0] = tensor([0])

    for fn, match in (
        (lambda: sample.only('image'), 'expected exactly 1'),
        (lambda: sample.only('missing'), 'not found'),
        (lambda: sample.first('missing'), 'not found'),
        (lambda: sample.after('missing'), 'not found'),
        (lambda: sample['image'], 'ModalitySample indices must be int or slice'),
        (lambda: sample.stack('image'), 'mismatched shapes'),
        (lambda: sample.cat('image', dim = 1), 'incompatible shapes'),
    ):
        with pytest.raises(AssertionError, match = match):
            fn()

@param('make_bad,match', [
    (lambda: ModalitySample(tensor([1, 2])), 'iterable of items'),
    (lambda: ModalitySample({'text': tensor([1, 2])}), 'from_dict'),
    (lambda: ModalitySample([None]), 'cannot be None'),
    (lambda: ModalitySample([[tensor([1, 2])]]), 'nested list'),
    (lambda: ModalitySample([ModalitySample([tensor([1, 2])])]), 'nested ModalitySample'),
    (lambda: ModalitySample([()]), 'empty tuple'),
    (lambda: ModalitySample([('image', randn(4, 2, 2), 0.5, 'extra')]), '2 or 3 elements'),
    (lambda: ModalitySample([(tensor([1, 2]), 0.5, 'extra')]), '2 elements'),
    (lambda: ModalitySample([tensor([1, 2], dtype = torch.uint8)]), 'int32/int64'),
    (lambda: ModalitySample([tensor(1.5)]), '0D scalar'),
    (lambda: ModalitySample([randint(0, 8, (2, 3))]), '0D or 1D'),
    (lambda: ModalitySample([(True, randn(4, 2, 2))]), 'bool'),
    (lambda: ModalitySample().add('text'), 'requires a text'),
    (lambda: ModalitySample().add('image', None), 'cannot be None'),
])
def test_modality_sample_construction_guards(make_bad, match):
    with pytest.raises(AssertionError, match = match):
        make_bad()

# modality batch & model integration

def test_modality_batch_stack_and_unbind():
    model = make_model().eval()
    s0, s1 = make_sample(), make_sample()

    s0.validate(model, check_finite = True)
    batch = ModalityBatch.stack([s0, s1]).validate(model, check_finite = True)

    assert batch.batch_size == 2
    assert batch.keys == ('text', 'image', 'code', 'audio', 'q')
    assert batch.only('image').shape == (2, 4, 2, 2)
    assert torch.equal(batch.last('image'), batch.first('image'))
    assert batch.to(dtype = torch.float64)[0].dtype == torch.long
    print_modality_sample(batch)

    unbound = batch.unbind()
    assert unbound[0] == s0 and unbound[1] == s1

    for fn, match in (
        (lambda: batch['image'], 'ModalityBatch indices must be int or slice'),
        (lambda: ModalityBatch.stack([s0, ModalitySample([tensor([1, 2, 3]), ('audio', randn(3, 6))])]), 'differing modality layouts'),
        (lambda: ModalityBatch.stack([ModalitySample([tensor([1, 2])]), ModalitySample([tensor([1, 2, 3])])]), 'mismatched shapes'),
        (lambda: ModalityBatch([randint(0, 16, (2, 3)), ('image', randn(3, 4, 2, 2))]), 'mismatched batch size'),
    ):
        with pytest.raises(AssertionError, match = match):
            fn()

def test_forward_parity_and_integrations():
    torch.manual_seed(0)
    model = make_model().eval()
    s0, s1 = make_sample(), make_sample()
    batch = ModalityBatch.stack([s0, s1])

    # exact numerical parity: ModalityBatch == list[ModalitySample] == raw list[list]

    fixed_times = tensor([[0.25, 0.75], [0.4, 0.6]])

    torch.manual_seed(11)
    loss_batch, inter_batch = model(batch, times = fixed_times, return_intermediates = True)
    torch.manual_seed(11)
    loss_samples, inter_samples = model([s0, s1], times = fixed_times, return_intermediates = True)
    torch.manual_seed(11)
    loss_raw, inter_raw = model([list(s0), list(s1)], times = fixed_times, return_intermediates = True)

    assert torch.allclose(loss_batch, loss_samples, atol = 1e-6)
    assert torch.allclose(loss_batch, loss_raw, atol = 1e-6)
    assert inter_batch.clean.shape == inter_samples.clean.shape == inter_raw.clean.shape

    # SelfMaskedRepTraining, forward_learned_tokens, dataloader, explicit ('text', t), apply_fn_modality_type

    ssl = SelfMaskedRepTraining(model, student_layer = 0, teacher_layer = 1)
    ssl_loss, _ = ssl(batch)
    assert torch.isfinite(ssl_loss)

    lt_single = model.forward_learned_tokens(s0)
    lt_batch = model.forward_learned_tokens(batch)
    assert len(lt_single['q']) == 1 and len(lt_batch['q']) == 2
    assert torch.allclose(lt_single['q'][0], lt_batch['q'][0], atol = 1e-5)

    collated = next(iter(create_dataloader([s0, s1], batch_size = 2)))
    assert all(isinstance(el, ModalitySample) for el in collated)
    assert torch.isfinite(model(collated))

    explicit = ModalitySample([('text', tensor([1, 2, 3])), ('image', randn(4, 2, 2)), ModalityItem('q', randn(2, 32))])
    assert torch.isfinite(model([explicit]))
    assert torch.isfinite(model([[('text', tensor([1, 2])), ModalityItem('q', randn(2, 32), False)]]))

    scaled = apply_fn_modality_type(lambda x: x * 3., s0, modality_type = 'audio', requires_batch_dim = False)
    assert isinstance(scaled, ModalitySample)
    assert torch.allclose(scaled.only('audio'), s0.only('audio') * 3.)

def test_model_chunk_and_processing_guards():
    model = make_model().eval()
    sample = make_sample()
    raw = ModalitySample([('text', 'hello'), ('image', Path('x.png'))], allow_raw = True)

    for fn, match in (
        (lambda: model(sample), r'wrap it as `\[sample\]`'),
        (lambda: model([raw]), 'encode'),
        (lambda: model.prefill(raw), 'encode'),
        (lambda: ModalitySample([('image', randn(2, 2, 4))]).validate(model), 'channel_first'),
        (lambda: ModalitySample([tensor([1, 999])]).validate(model), r'\[0, 16\)'),
        (lambda: model([[tensor([1, 2]), ModalityItem('q', randn(2, 32), 0.5)]]), 'non-boolean loss_weight'),
        (lambda: Chunk(Chunk(tensor([1, 2]))), 'nested'),
        (lambda: Chunk(('image', randn(4, 2, 2), 0.5), loss_weight = 0.2), 'both `Chunk'),
        (lambda: Chunk(tensor([1, 2]), cross_attn = 'invalid'), 'invalid cross_attn'),
        (lambda: model.forward_text(tensor([[1, 2, 999]])), 'text token IDs'),
        (lambda: parse_modality_item(('image', randn(4, 2, 2), 0.5, 'extra')), '2 or 3 elements'),
        (lambda: parse_modality_item((True, randn(4, 2, 2))), 'bool'),
        (lambda: parse_modality_item(tensor([1, 2], dtype = torch.uint8)), 'int32/int64'),
        (lambda: normalize_item_spec(-1.0), '>= 0'),
        (lambda: validate_modality(tensor([1, 2, 3, 4]), 0, model), 'floating-point'),
        (lambda: validate_modality(tensor(1.0), 0, model), '0D scalar'),
        (lambda: validate_modality(randn(2, 2, 4), 0, model), 'channel_first_latent'),
    ):
        with pytest.raises(AssertionError, match = match):
            fn()

# sampling

def test_sampling_returns_modality_sample():
    torch.manual_seed(42)
    model = make_model(include_learned = False).eval()
    prompt = ModalitySample([tensor([1, 2, 3]), ('image', randn(4, 2, 2))])

    out = model.sample_one(
        prompt,
        force_modality_at_start = ('audio', 3),
        max_length = 12,
        modality_steps = 2,
        cfg_scale = 1.,
        cache_kv = True,
        show_pbar = False,
    )

    assert isinstance(out, ModalitySample)
    assert out.only('audio').shape == (3, 6)
    assert out.only('image').shape == (4, 2, 2)
    assert out.prompt.only('image').shape == (4, 2, 2)
    assert out.generated.only('audio').shape == (3, 6)
    assert all(0 <= int(tok) < model.num_text_tokens for tok in out.text.tolist())
    assert out.text[:3].tolist() == [1, 2, 3]

    # double-framing guard on sampled output; `.as_input()` strips framing cleanly

    with pytest.raises(AssertionError, match = 'as_input'):
        model([out])

    clean = out.as_input().validate(model)
    assert torch.isfinite(model([clean]))

    # sample_many(single_sample) -> batch of 1; sample_next stays backwards compatible

    outs_single = model.sample_many(
        prompt,
        force_modality_at_start = ('audio', (3,)),
        max_length = 4,
        modality_steps = 2,
        cfg_scale = 1.,
        return_without_prompt = True,
        show_pbar = False,
    )
    assert len(outs_single) == 1 and isinstance(outs_single[0], ModalitySample)
    assert outs_single[0].only('audio').shape == (3, 6)

    step_out, _ = model.sample_next(
        prompt,
        force_modality_at_start = ('audio', (3,)),
        modality_steps = 2,
        cfg_scale = 1.,
        return_without_prompt = True,
    )
    assert isinstance(step_out, ModalitySample) and step_out.only('audio').shape == (3, 6)

    with pytest.raises(AssertionError, match = 'mutually exclusive'):
        model.sample_one(prompt, return_without_prompt = True, return_only_generated = True, show_pbar = False)
    with pytest.raises(AssertionError, match = 'mutually exclusive'):
        model.sample_next(prompt, return_without_prompt = True, return_only_generated = True)

# codecs & sample schema

@dataclass
class RobotAction:
    xyz: torch.Tensor
    grip: torch.Tensor

def test_field_codec_graph():
    codec = FieldCodec(name = 'signal', kind = 'continuous', dim_latent = 2)
    codec.register_pair('a', 'b', lambda x: x + 1, lambda x: x - 1)
    codec.register_pair('b', 'c', lambda x: [x, x * 2], lambda pair: pair[0])
    codec.register_pair('c', 'tensor', lambda pair: tensor(pair, dtype = torch.float32), lambda t: t.tolist())

    enc = codec.convert(3.0, to = 'tensor', src = 'a')
    assert torch.allclose(enc, tensor([4.0, 8.0]))
    assert codec.convert(enc, to = 'a', src = 'tensor') == pytest.approx(3.0)

    with pytest.raises(AssertionError, match = 'no conversion path exists'):
        codec.convert(3.0, to = 'nonexistent', src = 'a')

    amb = FieldCodec(name = 'amb')
    amb.register('x', 'm1', lambda v: v).register('m1', 'y', lambda v: v)
    amb.register('x', 'm2', lambda v: v).register('m2', 'y', lambda v: v)

    with pytest.raises(AssertionError, match = 'ambiguous transform'):
        amb.convert(1, to = 'y', src = 'x')

def test_builtin_codecs(tmp_path: Path):
    # TextCodec (.txt <-> str <-> tensor)

    text_codec = TextCodec(name = 'text')
    txt_path = tmp_path / 'prompt.txt'
    text_codec.save_file('hello world', txt_path)
    toks = text_codec.encode(txt_path)
    assert toks.dtype == torch.long and text_codec.decode(toks) == 'hello world'

    # AudioCodec (.wav <-> wav <-> feature tensor via einops Rearrange)

    aud_codec = AudioCodec(
        name = 'speech',
        sample_rate = 8000,
        to_features = ('(t d) -> t d', dict(d = 4)),
        from_features = 't d -> (t d)',
    )
    wav_in = torch.linspace(-0.5, 0.5, 16)
    wav_path = tmp_path / 'clip.wav'
    aud_codec.save_file(wav_in, wav_path, src = 'wav')
    feat = aud_codec.encode(wav_path)
    assert feat.shape == (4, 4)
    assert torch.allclose(aud_codec.decode(feat, to = 'wav'), wav_in, atol = 1e-3)

    with pytest.raises(AssertionError, match = 'sample_rate'):
        AudioCodec(sample_rate = 16000).encode(wav_path)
    with pytest.raises(AssertionError, match = 'unsupported file extension'):
        aud_codec.encode(txt_path)
    with pytest.raises(AssertionError, match = 'file not found'):
        aud_codec.encode(tmp_path / 'missing.wav')

    # StructCodec (dict / dataclass <-> tensor + .json)

    act_codec = StructCodec(dict(xyz = 3, grip = 1), dataclass_type = RobotAction, name = 'actions')
    act_dict = dict(xyz = [[1., 2., 3.], [4., 5., 6.]], grip = [[0.], [1.]])
    act_t = act_codec.encode(act_dict)
    assert act_t.shape == (2, 4)

    act_obj = act_codec.decode(act_t)
    assert isinstance(act_obj, RobotAction) and act_obj.xyz.shape == (2, 3) and act_obj.grip.shape == (2, 1)
    assert torch.allclose(act_codec.encode(act_obj), act_t)

    json_path = tmp_path / 'act.json'
    act_codec.save_file(act_t, json_path)
    assert torch.allclose(act_codec.encode(json_path), act_t)

    for bad, match in (
        (dict(xyz = [1., 2., 3.]), 'missing required field'),
        (dict(xyz = [1., 2., 3.], grip = [1.], bogus = [0.]), 'unexpected field'),
        (dict(xyz = [1., 2.], grip = [1.]), 'trailing dim'),
    ):
        with pytest.raises(AssertionError, match = match):
            act_codec.encode(bad)

    # TensorCodec & NumpyCodec (.pt / .npy) + standalone SampleSchema

    t_codec = TensorCodec(name = 'latent', kind = 'continuous', dim_latent = 4)
    pt_path = tmp_path / 'lat.pt'
    t_codec.save_file(act_t, pt_path)
    assert torch.allclose(t_codec.encode(pt_path), act_t)

    np = pytest.importorskip('numpy')
    np_codec = NumpyCodec(name = 'arr', dtype = torch.float32)
    npy_path = tmp_path / 'arr.npy'
    np_codec.save_file(np.ones((2, 4), dtype = np.float64), npy_path)
    loaded_np = np_codec.encode(npy_path)
    assert loaded_np.dtype == torch.float32 and torch.allclose(loaded_np, torch.ones(2, 4))

    standalone = SampleSchema(fields = dict(text = text_codec, actions = act_codec))
    assert standalone.from_dict(dict(text = 'go', actions = act_dict)).only('actions').shape == (2, 4)

def test_sample_schema_end_to_end(tmp_path: Path):
    np = pytest.importorskip('numpy')
    Image = pytest.importorskip('PIL.Image')

    model = Transfusion(
        num_text_tokens = 256,
        modalities = dict(
            image = Modality(dim_latent = 3, channel_first = True, default_shape = (4, 4), num_dim = 2),
            actions = Modality(dim_latent = 4, default_shape = 2, num_dim = 1),
            speech = Modality(dim_latent = 4, default_shape = 4, num_dim = 1),
        ),
        transformer = dict(dim = 32, depth = 2, heads = 4, dim_head = 8, flash = False),
    ).eval()

    schema = model.sample_schema(
        codecs = dict(
            text = TextCodec(num_tokens = 256),
            image = ImageCodec(size = 4, channel_first = True),
            actions = StructCodec(dict(xyz = 3, grip = 1)),
            speech = AudioCodec(
                sample_rate = 8000,
                to_features = Rearrange('(t d) -> t d', d = 4),
                from_features = 't d -> (t d)',
            ),
        )
    )
    schema.register_cross_field('raw_audio', 'speech', ('(t d) -> t d', dict(d = 4)))

    img_path = tmp_path / 'obs.png'
    Image.fromarray(np.full((4, 4, 3), 128, dtype = np.uint8)).save(img_path)

    wav_path = tmp_path / 'cmd.wav'
    schema.fields['speech'].save_file(torch.zeros(16), wav_path, src = 'wav')

    record = dict(
        text = 'pick up block',
        image = img_path,
        speech = wav_path,
        actions = dict(xyz = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], grip = [[0.], [1.]]),
    )
    sample = schema.from_dict(record, order = ('text', 'image', 'speech', 'actions')).validate(model)

    assert not sample.has_raw
    assert sample.only('image').shape == (3, 4, 4)
    assert sample.only('speech').shape == (4, 4)
    assert sample.only('actions').shape == (2, 4)
    assert torch.isfinite(model([sample]))

    # decode back, field transforms & cross-field conversion

    decoded = schema.to_dict(sample, to = dict(text = 'str', image = 'pil', actions = 'dict'))
    assert decoded['text'] == 'pick up block'
    assert decoded['image'].size == (4, 4)
    assert set(decoded['actions'].keys()) == {'xyz', 'grip'}

    raw_audio = ModalitySample([('raw_audio', torch.ones(16))])
    converted = raw_audio.convert_field('raw_audio', 'speech', schema)
    assert converted.keys == ('speech',) and converted.only('speech').shape == (4, 4)

    pil_sample = sample.transform_field('image', to = 'pil', schema = schema)
    assert pil_sample.has_raw and pil_sample.only('image').size == (4, 4)

    # bundle save + load round-trip

    bundle_dir = sample.save(tmp_path / 'episode_0', schema)
    assert (bundle_dir / 'manifest.json').exists()

    reloaded = schema.load(bundle_dir)
    assert reloaded.keys == sample.keys
    assert torch.equal(reloaded.text, sample.text)
    assert torch.allclose(reloaded.only('actions'), sample.only('actions'), atol = 1e-5)
    assert torch.allclose(reloaded.only('image'), sample.only('image'), atol = 1e-2)

    # dark uint8 PIL image (pixel = 1 -> 1/255, not 1.0)

    dark = Image.fromarray(np.ones((4, 4, 3), dtype = np.uint8))
    assert torch.allclose(schema.fields['image'].encode(dark), torch.full((3, 4, 4), 1.0 / 255.0), atol = 1e-4)

    # mono waveform AudioCodec inherits model contract via sample_schema

    wav_model = Transfusion(
        num_text_tokens = 256,
        modalities = dict(audio = Modality(dim_latent = 1, default_shape = (16,), num_dim = 1)),
        transformer = dict(dim = 16, depth = 1, heads = 2, dim_head = 8, flash = False),
    ).eval()
    wav_schema = wav_model.sample_schema(codecs = dict(audio = AudioCodec(sample_rate = 16000)))
    mono_path = tmp_path / 'mono.wav'
    wav_schema.fields['audio'].save_file(torch.linspace(-0.5, 0.5, 16), mono_path, src = 'wav')
    wav_sample = wav_schema.from_dict(dict(audio = mono_path))
    assert wav_sample.only('audio').shape == (16, 1)
    assert wav_schema.to_dict(wav_sample)['audio'].shape == (16,)

    # int default_shape casting across Modality and legacy modality_default_shape

    assert Modality(dim_latent = 4, default_shape = 16).default_shape == (16,)
    m_int = Transfusion(num_text_tokens = 16, dim_latent = 4, modality_default_shape = 8, transformer = dict(dim = 16, depth = 1, heads = 2, dim_head = 8, flash = False))
    assert m_int.modality_default_shape == ((8,),)
    m_mix = Transfusion(num_text_tokens = 16, dim_latent = (4, 6), modality_default_shape = ((2, 2), 8), transformer = dict(dim = 16, depth = 1, heads = 2, dim_head = 8, flash = False))
    assert m_mix.modality_default_shape == ((2, 2), (8,))

    # strict schema guards

    with pytest.raises(AssertionError, match = 'no FieldCodec registered'):
        schema.encode(ModalitySample([('unknown', randn(2, 4))]))
    with pytest.raises(AssertionError, match = 'no cross-field transform registered'):
        raw_audio.convert_field('raw_audio', 'image', schema)

# custom modality definitions & FASTA end-to-end

def test_custom_modality_and_fasta_end_to_end(tmp_path: Path):
    alphabet = 'ACGT'
    base_to_id = {c: i for i, c in enumerate(alphabet)}

    def load_fasta(path: Path) -> str:
        lines = [l.strip() for l in path.read_text(encoding = 'utf-8').splitlines() if l.strip() and not l.startswith('>')]
        return ''.join(lines).upper()

    def save_fasta(seq: str, path: Path) -> None:
        path.write_text(f'>seq\n{seq}\n', encoding = 'utf-8')

    dna_codec = FieldCodec(
        num_tokens = len(alphabet),
        encode = lambda seq: tensor([base_to_id[c] for c in seq], dtype = torch.long),
        decode = lambda ids: ''.join(alphabet[i] for i in ids.tolist()),
        file_ext = ('.fasta', '.fa', '.fna'),
        load = load_fasta,
        save = save_fasta,
    )
    assert dna_codec.kind == 'discrete'

    # raw str / dict / custom raw_repr / Path work out of the box

    assert torch.equal(dna_codec.encode('ACGT'), tensor([0, 1, 2, 3]))
    assert dna_codec.decode(tensor([0, 1, 2, 3])) == 'ACGT'

    named_codec = FieldCodec(
        num_tokens = len(alphabet),
        raw_repr = 'fasta',
        encode = lambda seq: tensor([base_to_id[c] for c in seq], dtype = torch.long),
        decode = lambda ids: ''.join(alphabet[i] for i in ids.tolist()),
    )
    assert named_codec.decode(named_codec.encode('TGCA')) == 'TGCA'

    dict_codec = FieldCodec(
        dim_latent = 2,
        encode = lambda d: tensor([d['x'], d['y']], dtype = torch.float32),
        decode = lambda t: dict(x = float(t[0]), y = float(t[1])),
    )
    assert dict_codec.kind == 'continuous'
    assert dict_codec.decode(dict_codec.encode(dict(x = 1., y = 2.))) == dict(x = 1., y = 2.)
    assert Modality(dim_latent = 4, codec = FieldCodec(channel_first = True)).channel_first is True

    # Modality infers contract from codec; bare FieldCodec works directly in Transfusion(modalities=...)

    m_dna = Modality(codec = dna_codec)
    assert m_dna.is_discrete and m_dna.num_tokens == 4 and not m_dna.channel_first

    m_img = Modality(codec = ImageCodec(size = 4), default_shape = (4, 4))
    assert m_img.is_continuous and m_img.dim_latent == 3 and m_img.channel_first and m_img.num_dim == 2

    m_act = Modality(codec = StructCodec(dict(xyz = 3, grip = 1)), default_shape = 2)
    assert m_act.is_continuous and m_act.dim_latent == 4 and not m_act.channel_first

    # model with attached text_codec + custom FASTA modality (passing bare FieldCodec)

    torch.manual_seed(7)
    model = Transfusion(
        text_codec = TextCodec(),
        modalities = dict(
            dna = dna_codec,
            point = Modality(codec = dict_codec, default_shape = ()),
        ),
        prob_uncond = 0.,
        transformer = dict(dim = 32, depth = 2, heads = 4, dim_head = 8, flash = False),
    )

    assert model.num_text_tokens == 256
    schema = model.sample_schema()
    assert 'text' in schema and 'dna' in schema and 'point' in schema

    # write a real multi-line .fasta file, load via schema, train one step, sample, decode & round-trip

    fasta_in = tmp_path / 'motif.fasta'
    fasta_in.write_text('>tata_box short promoter\nTATA\nAACG\n', encoding = 'utf-8')

    sample = schema.from_dict(
        dict(text = 'promoter', dna = fasta_in),
        order = ('text', 'dna'),
    ).validate(model)

    assert sample.only('dna').tolist() == [3, 0, 3, 0, 0, 0, 1, 2]
    assert schema.to_dict(sample) == dict(text = 'promoter', dna = 'TATAAACG')

    loss = model([sample])
    assert torch.isfinite(loss)
    loss.backward()

    # EMA deepcopy works cleanly with attached codecs

    ema = model.create_ema(beta = 0.9)

    out = ema.eval().sample_one(
        schema.from_dict(dict(text = 'promoter')),
        force_modality_at_start = 'dna',
        max_length = 12,
        max_modalities = 1,
        cfg_scale = 1.,
        cache_kv = True,
        show_pbar = False,
    )

    # sampled output has model schema attached -> `.decode()`, `.to_dict(decode=True)`, `.save()` need no schema arg

    gen_seq = out.generated.decode().only('dna')
    assert isinstance(gen_seq, str) and len(gen_seq) >= 1 and all(c in alphabet for c in gen_seq)
    assert out.to_dict(decode = True)['text'] == 'promoter'

    fasta_out = tmp_path / 'generated.fasta'
    schema['dna'].save_file(out.generated.only('dna'), fasta_out)
    assert fasta_out.read_text(encoding = 'utf-8').startswith('>seq\n')
    assert torch.equal(schema['dna'].encode(fasta_out), out.generated.only('dna').cpu())

    bundle = out.save(tmp_path / 'fasta_bundle')
    assert any(p.suffix == '.fasta' for p in bundle.iterdir())
    reloaded = schema.load(bundle)
    assert torch.equal(reloaded.only('dna'), out.generated.only('dna').cpu())

    # partial codecs: model without text_codec keeps text as Tensor on `.decode()` instead of crashing

    tiny_tf = dict(dim = 16, depth = 1, heads = 2, dim_head = 8, flash = False)
    partial_model = Transfusion(
        num_text_tokens = 16,
        modalities = dict(dna = Modality(num_tokens = 4, codec = FieldCodec(encode = dna_codec.encode, decode = dna_codec.decode))),
        prob_uncond = 0.,
        transformer = tiny_tf,
    ).eval()

    partial_out = partial_model.sample_one(
        tensor([1, 2]),
        force_modality_at_start = 'dna',
        max_length = 8,
        max_modalities = 1,
        cfg_scale = 1.,
        cache_kv = True,
        show_pbar = False,
    )
    decoded_partial = partial_out.to_dict(decode = True)
    assert torch.is_tensor(decoded_partial['text']) and isinstance(decoded_partial['dna'], str)

    # Modality + encoder skips codec dim conflict (codec validates raw input before encoder)

    enc = nn.Conv2d(3, 8, 1)
    m_enc = Modality(dim_latent = 8, channel_first = True, encoder = enc, codec = ImageCodec(size = 4), default_shape = (4, 4))
    assert m_enc.dim_latent == 8

    # conflict & validation guards

    for fn, match in (
        (lambda: FieldCodec(num_tokens = 4, dim_latent = 2), 'both'),
        (lambda: FieldCodec(kind = 'continuous', num_tokens = 4), 'cannot specify `num_tokens`'),
        (lambda: FieldCodec(kind = 'discrete', dim_latent = 4), 'cannot specify `dim_latent`'),
        (lambda: FieldCodec(file_ext = '.fa'), 'load.*save'),
        (lambda: FieldCodec(load = load_fasta), 'require `file_ext`'),
        (lambda: Modality(codec = TextCodec()), "cannot use a 'text' codec"),
        (lambda: Modality(num_tokens = 8, codec = dna_codec), 'conflicts with codec `num_tokens`'),
        (lambda: Modality(dim_latent = 4, codec = ImageCodec()), 'conflicts with codec `dim_latent`'),
        (lambda: Modality(dim_latent = 3, channel_first = False, codec = ImageCodec()), 'conflicts with codec `channel_first`'),
        (lambda: Modality(dim_latent = 4, codec = dna_codec), 'conflicts with codec kind'),
        (lambda: Transfusion(num_text_tokens = 16, text_codec = TextCodec(num_tokens = 256), transformer = tiny_tf), 'conflicts with `text_codec.num_tokens`'),
        (lambda: Transfusion(text_codec = dna_codec, transformer = tiny_tf), 'kind="text"'),
        (lambda: Transfusion(transformer = tiny_tf), 'num_text_tokens'),
    ):
        with pytest.raises(AssertionError, match = match):
            fn()
