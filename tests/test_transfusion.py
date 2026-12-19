import pytest
from functools import partial
from copy import deepcopy
from unittest.mock import patch

import torch
from torch import nn, randint, randn, tensor, cuda

from einops import rearrange

import torch._dynamo
torch._dynamo.config.suppress_errors = True

cuda_available = cuda.is_available()

from transfusion_pytorch.transfusion import (
    Transfusion,
    Modality,
    PrefilledContext,
    WelfordNormalizer,
    flex_attention,
    exists,
    stack_same_shape_tensors_with_inverse,
    filter_with_inverse,
    apply_fn_modality_type,
    print_modality_sample,
    SelfMaskedRepTraining
)
from transfusion_pytorch.modality_processing import ModalityItem, sample_context_times

@pytest.mark.parametrize('cache_kv', (False, True))
@pytest.mark.parametrize('use_flex_attn', (False, True))
@pytest.mark.parametrize('reconstruction_loss_weight', (0., 0.1))
@pytest.mark.parametrize('model_output_clean', (False, True))
def test_transfusion(
    cache_kv: bool,
    use_flex_attn: bool,
    reconstruction_loss_weight: float,
    model_output_clean: bool
):

    if use_flex_attn and (not exists(flex_attention) or not cuda_available):
        return pytest.skip()

    text_tokens = 8
    randint_ = partial(randint, 0, text_tokens)

    model = Transfusion(
        num_text_tokens = text_tokens,
        dim_latent = (16, 16),
        modality_default_shape = ((8,), (4,)),
        reconstruction_loss_weight = reconstruction_loss_weight,
        model_output_clean = model_output_clean,
        transformer = dict(
            dim = 16,
            depth = 1,
            use_flex_attn = use_flex_attn
        ),
    )

    if use_flex_attn:
        model = model.cuda()

    # then for the Tensors of type float, you can pass a tuple[int, Tensor] and specify the modality index in the first position

    text_images_and_audio = [
        [randint_((16,)), (0, randn(4, 16)), randint_((8,)), (1, randn(6, 16))],
        [randint_((16,)), randn(7, 16), randint_((5,)), (1, randn(2, 16)), randint_((9,))]
    ]

    loss = model(text_images_and_audio)

    loss.backward()

    # after much training

    prime = [tensor(model.som_ids[0])]

    one_multimodal_sample = model.sample(prime, max_length = 4, cache_kv = cache_kv)


@pytest.mark.parametrize('use_flex_attn', (False, True))
def test_auto_modality_transform(
    use_flex_attn: bool
):

    if use_flex_attn and (not exists(flex_attention) or not cuda_available):
        return pytest.skip()

    text_tokens = 8
    randint_ = partial(randint, 0, text_tokens)

    model = Transfusion(
        num_text_tokens = text_tokens,
        dim_latent = 16,
        channel_first_latent = True,
        modality_default_shape = (2, 2),
        transformer = dict(
            dim = 16,
            depth = 1,
            use_flex_attn = use_flex_attn
        )
    )

    text_and_images = [
        [randint_((16,)), randn(16, 2, 2), randint_((8,)), randn(16, 2, 2)],
        [randint_((16,)), randn(16, 2, 2), randint_((5,)), randn(16, 2, 2), randint_((9,))]
    ]

    loss = model(text_and_images)

    loss.backward()

    # channel-first latent dimension mismatch reports the actual channel dim, not the trailing spatial dim

    with pytest.raises(AssertionError, match = 'received 3'):
        model([[randn(3, 2, 2)]])

    # after much training

    prime = [tensor(model.som_ids[0])]

    one_multimodal_sample = model.sample(prime, max_length = 4)

@pytest.mark.parametrize('use_flex_attn', (False, True))
@pytest.mark.parametrize('return_loss', (False, True))
def test_text(
    use_flex_attn: bool,
    return_loss: bool
):

    if use_flex_attn and (not exists(flex_attention) or not cuda_available):
        return pytest.skip()

    model = Transfusion(
        num_text_tokens = 256,
        dim_latent = 16,
        channel_first_latent = True,
        modality_default_shape = (8,),
        ignore_index = -100,
        transformer = dict(
            dim = 16,
            depth = 1,
            use_flex_attn = use_flex_attn,
            attn_kwargs = dict(softcap_value = None if not use_flex_attn else 50.)
        )
    )

    if use_flex_attn:
        model = model.cuda()

    text = randint(0, 256, (2, 64))
    text[:, -4:] = -100

    model(text, return_loss = return_loss)

@pytest.mark.parametrize('channel_first', (False, True))
def test_modality_only(
    channel_first: bool
):

    model = Transfusion(
        num_text_tokens = 256,
        dim_latent = (16, 16),
        channel_first_latent = channel_first,
        modality_default_shape = (8,),
        transformer = dict(
            dim = 16,
            depth = 1,
            use_flex_attn = False
        )
    )

    images = randn(2, 4, 4, 16)

    if channel_first:
        images = rearrange(images, 'b ... d -> b d ...')

    loss = model(images, return_loss = True, modality_type = 1)

    loss.backward()

    model.generate_modality_only(modality_type = 1)

@pytest.mark.parametrize('custom_time_fn', (False, True))
def test_text_image_end_to_end(
    custom_time_fn: bool
):
    mock_vae_encoder = nn.Conv2d(3, 16, 3, padding = 1)
    mock_vae_decoder = nn.Conv2d(16, 3, 3, padding = 1)

    model = Transfusion(
        num_text_tokens = 4,
        dim_latent = 16,
        channel_first_latent = True,
        modality_default_shape = ((4, 4),),
        modality_encoder = mock_vae_encoder,
        modality_decoder = mock_vae_decoder,
        transformer = dict(
            dim = 16,
            depth = 1
        )
    )

    text_and_images = [
        [
            randint(0, 4, (16,)),
            randn(3, 8, 8),
            randint(0, 4, (8,)),
            randn(3, 7, 7)
        ],
        [
            randint(0, 4, (16,)),
            randn(3, 8, 5),
            randint(0, 4, (5,)),
            randn(3, 2, 16),
            randint(0, 4, (9,))
        ]
    ]

    # allow researchers to experiment with different time distributions across multiple modalities in a sample

    def num_modalities_to_times(num_modalities):
        batch = num_modalities.shape[0]
        device = num_modalities.device
        total_modalities = num_modalities.amax().item()
        return torch.ones((batch, total_modalities), device = device)

    time_fn = num_modalities_to_times if custom_time_fn else None

    # forward

    loss = model(
        text_and_images,
        num_modalities_to_times_fn = time_fn
    )

    loss.backward()

    # after much training

    one_multimodal_sample = model.sample(max_length = 4)

def test_velocity_consistency():
    mock_encoder = nn.Conv2d(3, 16, 3, padding = 1)
    mock_decoder = nn.Conv2d(16, 3, 3, padding = 1)

    model = Transfusion(
        num_text_tokens = 12,
        dim_latent = 16,
        channel_first_latent = True,
        modality_default_shape = (4, 4),
        modality_encoder = mock_encoder,
        modality_decoder = mock_decoder,
        transformer = dict(
            dim = 16,
            depth = 1
        )
    )

    ema_model = model.create_ema(beta = 0.95, update_every = 1, update_after_step = 5)
    assert ema_model.beta == 0.95 and ema_model.update_every == 1 and ema_model.update_after_step == 5

    text_and_images = [
        [
            randint(0, 12, (16,)),
            randn(3, 8, 8),
            randint(0, 12, (8,)),
            randn(3, 7, 7)
        ],
        [
            randint(0, 12, (16,)),
            randn(3, 8, 5),
            randint(0, 12, (5,)),
            randn(3, 2, 16),
            randint(0, 12, (9,))
        ]
    ]

    loss, breakdown = model(
        text_and_images,
        velocity_consistency_ema_model = ema_model,
        return_breakdown = True
    )

    loss.backward()

    assert exists(breakdown.velocity)

def test_axial_pos_emb():
    model = Transfusion(
        num_text_tokens = 256,
        dim_latent = (16, 16),                      # specify multiple latent dimensions
        modality_default_shape = ((2, 2), (2,)),    # default shapes for first and second modality
        fallback_to_default_shape_if_invalid = True,
        add_pos_emb = True,
        modality_num_dim = (2, 1),
        transformer = dict(
            dim = 16,
            depth = 1
        )
    )

    # then for the Tensors of type float, you can pass a tuple[int, Tensor] and specify the modality index in the first position

    # any torch.long is text, torch.float is modalities

    text_images_and_audio = [
        [randint(0, 256, (16,)), (0, randn(2, 3, 16)), randint(0, 256, (8,)), (1, randn(6, 16))],
        [randint(0, 256, (16,)), randn(1, 4, 16), randint(0, 256, (5,)), (1, randn(2, 16)), randint(0, 256, (9,))]
    ]

    loss = model(text_images_and_audio)

    loss.backward()

    # after much training

    one_multimodal_sample = model.sample(max_length = 4)

# unet related

def test_modality_only_with_unet():

    model = Transfusion(
        num_text_tokens = 10,
        dim_latent = 4,
        modality_default_shape = (14, 14),
        pre_post_transformer_enc_dec = (
            nn.Conv2d(4, 16, 3, 2, 1),
            nn.ConvTranspose2d(16, 4, 3, 2, 1, output_padding = 1),
        ),
        channel_first_latent = True,
        add_pos_emb = True,
        modality_num_dim = 2,
        velocity_consistency_loss_weight = 0.1,
        transformer = dict(
            dim = 16,
            depth = 1,
            dim_head = 8,
            heads = 2
        )
    )

    x = torch.randn(1, 4, 14, 14)

    loss = model(x)
    loss.backward()

    sampled = model.generate_modality_only()

def test_stack_similar_shape_fn():
    from torch import zeros

    data = [
        zeros(3, 5),
        zeros(2, 3),
        zeros(3, 5),
        zeros(2, 3),
        zeros(4, 5),
        zeros(4, 5)
    ]

    plus_one = lambda x: x + 1

    data = [d + i for i, d in enumerate(data)]
    data_plus_one = [plus_one(d) for d in data]

    stacked_tensors, inverse = stack_same_shape_tensors_with_inverse(data)

    stacked_tensors = {k: plus_one(v) for k, v in stacked_tensors.items()}

    batch_processed_data_plus_one = inverse(stacked_tensors)

    assert all([torch.allclose(tensor1, tensor2) for tensor1, tensor2 in zip(data_plus_one, batch_processed_data_plus_one)])

def test_filter_with_inverse():
    x = [0, 1, 2, 3, 4]
    is_even = lambda el: (el % 2) == 0

    x_even, inverse = filter_with_inverse(is_even, x)
    x_even_times_ten = [el * 10 for el in x_even]

    y = inverse(x_even_times_ten)
    assert y == [0, 1, 20, 3, 40]

def test_apply_fn_modality_type():
    from torch import zeros

    modalities = [
        [zeros(3, 5)],
        [zeros(1, 5)],
        [(1, zeros(3, 5))],
        [(1, zeros(2, 5))],
        [(0, zeros(1, 5)), (1, zeros(3, 5))],
    ]

    modalities = apply_fn_modality_type(lambda x: x + 1, modalities)

    modalities = apply_fn_modality_type(lambda x: x + 2, modalities, modality_type = 1)

    assert (modalities[0][0][-1] == 1).all()
    assert (modalities[2][0][-1] == 2).all()


def test_zero_dimensional():

    model = Transfusion(
        num_text_tokens = 256,
        dim_latent = 16,
        modality_default_shape = (),
        transformer = dict(
            dim = 16,
            depth = 1
        )
    )

    # any torch.long is text, torch.float is modalities

    text_and_embeds = [
        [randint(0, 256, (16,)), randn(16), randint(0, 256, (8,)), randn(16)],
        [randint(0, 256, (16,)), randn(16), randint(0, 256, (5,)), randn(16), randint(0, 256, (9,))]
    ]

    loss = model(text_and_embeds)

    loss.backward()

    # after much training

    one_multimodal_sample = model.sample(prompt = randn(16), max_length = 4)

def test_self_flow():
    model = Transfusion(
        num_text_tokens = 256,
        dim_latent = 16,
        modality_default_shape = (),
        transformer = dict(
            dim = 16,
            depth = 4
        )
    )

    self_flow_wrapper = SelfMaskedRepTraining(
        model,
        use_asymmetric_dropout = True,
        student_dropout_rate = 0.1,
        teacher_dropout_rate = 0.,
    )

    text_and_embeds = [
        [randint(0, 256, (16,)), randn(16), randint(0, 256, (8,)), randn(16)],
        [randint(0, 256, (16,)), randn(16), randint(0, 256, (5,)), randn(16), randint(0, 256, (9,))]
    ]

    total_loss, (student_loss, self_flow_loss) = self_flow_wrapper(text_and_embeds)
    total_loss.backward()

    self_flow_wrapper.update_teacher()

    assert exists(self_flow_loss) and exists(student_loss)
    assert total_loss.shape == ()
    assert not any('online_model' in k for k in self_flow_wrapper.state_dict())
    assert self_flow_wrapper.student.training
    assert len(list(self_flow_wrapper.parameters(recurse = False))) == 0

    # text-only & modality-only inputs + early teacher stop parity
    assert torch.isfinite(self_flow_wrapper(randint(0, 256, (2, 8)))[0])
    assert torch.isfinite(self_flow_wrapper(randn(2, 16))[0])

    x = randn(2, 6, 16)
    _, full_hiddens = model.eval().transformer(x, return_hiddens = True)
    _, early_hiddens = model.transformer(x, return_hiddens = True, stop_at_layer = -2)
    assert torch.equal(full_hiddens[-2], early_hiddens[-1])

@pytest.mark.parametrize('cache_kv', (False, True))
@pytest.mark.parametrize('prob_uncond', (0.0, 0.5, 1.0))
def test_classifier_free_guidance(
    cache_kv: bool,
    prob_uncond: float
):
    text_tokens = 16

    model = Transfusion(
        num_text_tokens = text_tokens,
        dim_latent = 8,
        prob_uncond = prob_uncond,
        modality_default_shape = (4,),
        transformer = dict(
            dim = 16,
            depth = 1,
            use_flex_attn = False
        )
    )

    # dataset batch with text and image modalities

    text_and_images = [
        [randint(0, text_tokens, (8,)), randn(4, 8), randint(0, text_tokens, (4,))],
        [randint(0, text_tokens, (6,)), randn(4, 8), randint(0, text_tokens, (5,))]
    ]

    # train forward pass with CFG drop

    model.train()
    loss = model(text_and_images)
    loss.backward()

    # sample with CFG scale > 1

    prompt = [randint(0, text_tokens, (4,))]
    sample_cfg1 = model.sample(prompt, max_length = 8, cfg_scale = 1.0, cache_kv = cache_kv)
    sample_cfg3 = model.sample(prompt, max_length = 8, cfg_scale = 3.0, cache_kv = cache_kv)

    assert len(sample_cfg1) > 0
    assert len(sample_cfg3) > 0

def test_e2e_multimodal_cfg_sampling():
    from transfusion_pytorch.transfusion import random_modality_length_to_time_fn

    text_tokens = 16

    model = Transfusion(
        num_text_tokens = text_tokens,
        dim_latent = 8,
        prob_uncond = 0.2,
        modality_default_shape = (4,),
        transformer = dict(
            dim = 16,
            depth = 1,
            use_flex_attn = False
        )
    )

    text_and_images = [
        [randint(0, text_tokens, (8,)), randn(4, 8), randint(0, text_tokens, (4,))],
        [randint(0, text_tokens, (6,)), randn(4, 8), randint(0, text_tokens, (5,))]
    ]

    loss = model(text_and_images, num_modalities_to_times_fn = random_modality_length_to_time_fn)
    loss.backward()

    # sample starting with a [som] token to force modality generation followed by text

    prime = [tensor([model.som_ids[0]])]
    sample = model.sample(prime, max_length = 16, cfg_scale = 2.5, cache_kv = True)

    assert len(sample) >= 3


def test_e2e_self_flow_with_cfg():
    model = Transfusion(
        num_text_tokens = 32,
        dim_latent = 16,
        prob_uncond = 0.1,
        modality_default_shape = (4,),
        transformer = dict(
            dim = 16,
            depth = 1
        )
    )

    wrapper = SelfMaskedRepTraining(
        model,
        use_asymmetric_dropout = True,
        student_dropout_rate = 0.1,
        teacher_dropout_rate = 0.,
        rep_loss_weight = 0.1,
        student_layer = -1,
        teacher_layer = -1
    )

    data = [
        [randint(0, 32, (12,)), randn(4, 16), randint(0, 32, (6,))]
    ]

    total_loss, (student_loss, self_flow_loss) = wrapper(data)
    total_loss.backward()
    wrapper.update_teacher()

    assert total_loss.ndim == 0

def test_generate_text_only():
    model = Transfusion(
        num_text_tokens = 256,
        transformer = dict(
            dim = 16,
            depth = 2,
            dim_head = 8,
            heads = 2
        )
    ).eval()

    with torch.no_grad():
        model.to_text_logits.weight[256:] = 100.

    prompt = torch.randint(0, 256, (1, 8))

    sampled_cached = model.generate_text_only(prompt, 24, temperature = 0., cache_kv = True)
    sampled_uncached = model.generate_text_only(prompt, 24, temperature = 0., cache_kv = False)

    assert sampled_cached.shape == (1, 16)
    assert torch.equal(sampled_cached, sampled_uncached)
    assert (sampled_cached < 256).all()

def test_sample_cache_kv_equivalence():
    model = Transfusion(
        num_text_tokens = 256,
        modality_default_shape = (4,),
        transformer = dict(
            dim = 16,
            depth = 2,
            dim_head = 8,
            heads = 2
        )
    ).eval()

    prompt = torch.randint(0, 256, (1, 8))

    torch.manual_seed(42)
    sampled_cached = model.sample(prompt = prompt, max_length = 16, cache_kv = True, text_temperature = 0.)

    torch.manual_seed(42)
    sampled_uncached = model.sample(prompt = prompt, max_length = 16, cache_kv = False, text_temperature = 0.)

    assert torch.equal(sampled_cached[0], sampled_uncached[0])

    # when [som] is sampled mid-text, cached sample_one and sample_many must commit [som]
    # and the final t=1. modality into the kv cache, matching uncached sample_one

    som_model = Transfusion(
        num_text_tokens = 16,
        dim_latent = 4,
        modality_default_shape = (3,),
        add_pos_emb = True,
        transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2)
    ).eval()

    with torch.no_grad():
        embed, _ = som_model([[tensor([som_model.sos_id, 1])]], return_loss = False, return_embed = True)
        som_model.to_text_logits.weight.zero_()
        som_model.to_text_logits.weight[som_model.som_ids[0]] = embed[0, -1] * 100

    noise = randn(3, 4)

    for cfg_scale in (1., 2.5):
        assert_sample_equivalence(
            som_model,
            [[tensor([1])]],
            init_modality_noise = noise,
            max_length = 5,
            cfg_scale = cfg_scale
        )

def test_e2e_multiple_modalities_interleaved():
    model = Transfusion(
        num_text_tokens = 16,
        dim_latent = (16, 16),
        modality_default_shape = ((4,), (3, 3)),
        transformer = dict(
            dim = 16,
            depth = 2,
            dim_head = 8,
            heads = 2
        )
    ).eval()

    mod0 = model.get_modality_info(0)
    mod1 = model.get_modality_info(1)

    t0, m0, t1, m1, t2 = randint(0, 16, (3,)), randn(4, 16), randint(0, 16, (2,)), randn(3, 3, 16), randint(0, 16, (2,))

    framed_prompt = [
        t0,
        tensor([model.meta_id]),
        model.char_tokenizer('4'),
        tensor([mod0.som_id]),
        (0, m0),
        tensor([mod0.eom_id]),
        t1,
        tensor([model.meta_id]),
        model.char_tokenizer('3,3'),
        tensor([mod1.som_id]),
        (1, m1),
        tensor([mod1.eom_id]),
        t2
    ]

    unframed_prompt = [t0, (0, m0), t1, (1, m1), t2]

    # manually framed and raw unframed prompts must agree across uncached, cached, and batched sampling

    assert_sample_equivalence(model, [framed_prompt, unframed_prompt], max_length = 10, cfg_scale = 1., modality_steps = 2)

    out_framed, out_unframed = model.sample_many([framed_prompt, unframed_prompt], max_length = 10, text_temperature = 0., cfg_scale = 1., modality_steps = 2)
    assert torch.equal(out_framed[-1], out_unframed[-1])

def test_processing_equivalence():
    # every modality processing strategy must produce identical results

    from transfusion_pytorch.modality_processing import assert_strategies_equivalent

    model = Transfusion(
        num_text_tokens = 8,
        dim_latent = 16,
        modality_default_shape = (4, 4),
        model_output_clean = False,
        transformer = dict(
            dim = 16,
            depth = 1
        )
    ).eval()

    batch = [
        [randint(0, 8, (7,)), (0, randn(4, 4, 16)), randint(0, 8, (11,)), randint(0, 8, (3,))],
        [randint(0, 8, (2,)), (0, randn(4, 4, 16)), randint(0, 8, (19,)), (0, randn(4, 4, 16)), randint(0, 8, (5,))]
    ]

    times = torch.ones(len(batch), 2)

    assert_strategies_equivalent(model, batch, times, need_axial_pos_emb = False, return_loss = True, return_embed = False)

    # decoding path (no meta tokens)

    assert_strategies_equivalent(model, batch, times, need_axial_pos_emb = False, return_loss = False, return_embed = True)

def test_processing_channel_first_equivalence():
    # same, for channel first latents - exercises the per-instance singleton branch

    from transfusion_pytorch.modality_processing import assert_strategies_equivalent

    model = Transfusion(
        num_text_tokens = 8,
        dim_latent = 16,
        modality_default_shape = (4, 4),
        channel_first_latent = True,
        model_output_clean = False,
        transformer = dict(
            dim = 16,
            depth = 1
        )
    ).eval()

    batch = [
        [randint(0, 8, (7,)), (0, randn(16, 4, 4)), randint(0, 8, (11,)), (0, randn(16, 5, 6)), (0, randn(16, 4, 4))],
        [randint(0, 8, (2,)), (0, randn(16, 6, 6)), (0, randn(16, 4, 4)), randint(0, 8, (19,)), randint(0, 8, (5,))]
    ]

    times = torch.ones(len(batch), 3)

    assert_strategies_equivalent(model, batch, times, need_axial_pos_emb = False, return_loss = True, return_embed = False)

# sample_many - batched sampling
# `sample_many` decodes a batch of samples concurrently, each walking the same state machine as
# `sample_one`, and must produce the same samples (modalities up to float noise, text exactly)

def make_sampling_model(
    num_modalities = 1,
    channel_first = False,
    **kwargs
):
    if num_modalities == 1:
        model = Transfusion(
            num_text_tokens = 16,
            dim_latent = 8,
            channel_first_latent = channel_first,
            modality_default_shape = (4, 4) if channel_first else (4,),
            transformer = dict(
                dim = 16,
                depth = 2,
                dim_head = 8,
                heads = 2
            ),
            **kwargs
        )
    else:
        model = Transfusion(
            num_text_tokens = 16,
            dim_latent = (8, 16),
            modality_default_shape = ((4,), (3, 3)),
            transformer = dict(
                dim = 16,
                depth = 2,
                dim_head = 8,
                heads = 2
            ),
            **kwargs
        )

    return model.eval()

def assert_sample_equivalence(model, prompt_batch, **kwargs):
    # `sample_many` must produce the same samples as `sample_one` (both cached and uncached)
    # run per prompt, with fixed noise and greedy text decoding

    kwargs.setdefault('text_temperature', 0.)
    kwargs.setdefault('modality_steps', 4)

    cache_kv = kwargs.pop('cache_kv', None)
    cache_modes = (cache_kv,) if exists(cache_kv) else (False, True)

    outs_many = model.sample_many(prompt_batch, **kwargs)

    for use_cache in cache_modes:
        outs_one = [model.sample_one(prompt, cache_kv = use_cache, **kwargs) for prompt in prompt_batch]

        assert len(outs_one) == len(outs_many)

        for one, many in zip(outs_one, outs_many):
            assert len(one) == len(many)

            for one_part, many_part in zip(one, many):
                if isinstance(one_part, tuple):
                    one_type, one_tensor = (one_part.modality_type, one_part.tensor) if isinstance(one_part, ModalityItem) else one_part[:2]
                    many_type, many_tensor = (many_part.modality_type, many_part.tensor) if isinstance(many_part, ModalityItem) else many_part[:2]

                    assert one_type == many_type
                    assert torch.allclose(one_tensor, many_tensor, atol = 1e-4)
                else:
                    assert torch.equal(one_part, many_part)

@pytest.mark.parametrize('cfg_scale', (1., 3.))
@pytest.mark.parametrize('channel_first', (False, True))
@pytest.mark.parametrize('add_pos_emb', (False, True))
def test_sample_many_equivalent_to_sample_one(cfg_scale, channel_first, add_pos_emb):
    model = make_sampling_model(channel_first = channel_first, add_pos_emb = add_pos_emb)

    noise = torch.randn(32 if channel_first else 16, 8)
    prime = tensor([model.som_ids[0]])
    text_1 = randint(0, 16, (3,))
    text_2 = randint(0, 16, (2,))

    prompt_batches = [
        [[prime], [prime]],
        [[text_1], [text_2]],
        [[text_1], [text_2], [prime]]
    ]

    for prompt_batch in prompt_batches:
        assert_sample_equivalence(
            model,
            prompt_batch,
            init_modality_noise = noise,
            max_length = 16,
            cfg_scale = cfg_scale
        )

def test_sample_many_batched_multimodal():
    # heterogeneous batch - different modality types, variable 2d meta shapes ("2,4" vs default "3,3")
    # and latent dims with axial pos emb, decoded concurrently in one joint odeint trajectory

    model = make_sampling_model(num_modalities = 2, add_pos_emb = True)

    noise = torch.randn(32, 16)
    prime_0 = tensor([model.som_ids[0]])
    prime_1 = tensor([model.som_ids[1]])
    prime_1_rect = [tensor([model.meta_id]), model.char_tokenizer('2,4'), prime_1]

    # verify multi-dim meta shape parsing and fixed_modality_shape override

    seq_rect = torch.cat(prime_1_rect)
    assert model.get_modality_shape_from_seq(seq_rect, 1) == (2, 4)
    assert model.get_modality_shape_from_seq(seq_rect, 1, fixed_modality_shape = (2, 2)) == (2, 2)

    prompts = [[prime_0], [prime_1], prime_1_rect]

    assert_sample_equivalence(
        model,
        prompts,
        init_modality_noise = noise,
        max_length = 16,
        cfg_scale = 3.
    )

    outs = model.sample_many(
        prompts,
        init_modality_noise = noise,
        max_length = 16,
        text_temperature = 0.,
        cfg_scale = 3.,
        modality_steps = 4
    )

    assert [sample[1].tensor.shape for sample in outs] == [(4, 8), (3, 3, 16), (2, 4, 16)]

def test_sample_many_modality_prompt():
    model = make_sampling_model()

    img = randn(4, 8)

    outs = model.sample_many([(0, img), (0, img)], max_length = 10, text_temperature = 0., cfg_scale = 1.)

    assert len(outs) == 2

    for sample in outs:
        assert len(sample) == 3
        assert isinstance(sample[1], tuple)
        assert torch.allclose(sample[1][1], img)

def test_sample_many_encoder_decoder():
    mock_encoder = nn.Conv2d(3, 8, 3, padding = 1)
    mock_decoder = nn.Conv2d(8, 3, 3, padding = 1)

    model = Transfusion(
        num_text_tokens = 16,
        dim_latent = 8,
        channel_first_latent = True,
        modality_default_shape = (4, 4),
        add_pos_emb = True,
        modality_encoder = mock_encoder,
        modality_decoder = mock_decoder,
        transformer = dict(
            dim = 16,
            depth = 2,
            dim_head = 8,
            heads = 2
        )
    ).eval()

    img = randn(3, 8, 8)
    interleaved = [img, randint(0, 16, (2,)), img, randint(0, 16, (2,))]
    noise = randn(16, 8)

    # both single-tuple prompts and multi-image bare-tensor list prompts run through encoder/decoder
    # and match across uncached sample_one, cached sample_one, and sample_many

    assert_sample_equivalence(
        model,
        [(0, img), interleaved],
        init_modality_noise = noise,
        max_length = 8,
        cfg_scale = 1.
    )

    outs = model.sample_many([(0, img), interleaved], init_modality_noise = noise, max_length = 8, text_temperature = 0., cfg_scale = 1., modality_steps = 4)

    assert len(outs) == 2
    assert outs[0][1].tensor.shape == (3, 8, 8)
    assert outs[1][1].tensor.shape == (3, 8, 8) and outs[1][3].tensor.shape == (3, 8, 8)

def test_sample_many_empty_and_mixed_prompts():
    model = make_sampling_model()

    prime = tensor([model.som_ids[0]])

    assert model.sample_many([]) == []

    outs = model.sample_many([None, None], max_length = 6, text_temperature = 0., cfg_scale = 1.)
    assert len(outs) == 2

    outs = model.sample_many([[None], [prime]], max_length = 12, text_temperature = 0., cfg_scale = 1., modality_steps = 4)
    assert len(outs) == 2
    assert isinstance(outs[1][1], tuple)

def test_sample_many_stochastic_text_distribution():
    # with temperature > 0 the sampled text should vary across runs

    model = make_sampling_model()

    prime = tensor([model.som_ids[0]])
    noise = torch.randn(16, 8)

    torch.manual_seed(0)
    outs_1 = model.sample_many([[prime]], init_modality_noise = noise, max_length = 20, text_temperature = 1.0, cfg_scale = 1., modality_steps = 4)

    torch.manual_seed(1)
    outs_2 = model.sample_many([[prime]], init_modality_noise = noise, max_length = 20, text_temperature = 1.0, cfg_scale = 1., modality_steps = 4)

    assert not torch.equal(outs_1[0][-1], outs_2[0][-1])

# force modality at start
# `force_modality_at_start` makes sampling skip text decoding and start off by decoding the given
# modality type, optionally with a forced shape - e.g. prompt with a video and force a 1d action
# of chunk length 32

def make_video_action_model():
    return Transfusion(
        num_text_tokens = 16,
        dim_latent = (16, 8),
        modality_default_shape = ((4, 4, 4), (16,)), # (video, action)
        channel_first_latent = (True, False),
        transformer = dict(
            dim = 16,
            depth = 2,
            dim_head = 8,
            heads = 2
        )
    ).eval()

def test_sample_force_modality_at_start():
    model = make_video_action_model()

    text = randint(0, 16, (3,))
    video = randn(16, 4, 4, 4) # channel first video latent - (latent dim, frames, height, width)

    sample = model.sample_one(
        [text, (0, video)], # text, then video
        force_modality_at_start = (1, (32,)), # force a 1d action of chunk length 32
        max_length = 64,
        text_temperature = 0.,
        cfg_scale = 1.,
        modality_steps = 4
    )

    assert isinstance(sample[1], tuple)
    assert sample[1][0] == 0
    assert torch.allclose(sample[1][1], video)

    assert isinstance(sample[3], tuple)
    assert sample[3][0] == 1
    assert sample[3][1].shape == (32, 8) # forced action of chunk length 32

    (sample_many_out,) = model.sample_many(
        [[text, (0, video)]],
        force_modality_at_start = (1, (32,)),
        max_length = 64,
        text_temperature = 0.,
        cfg_scale = 1.,
        modality_steps = 4
    )

    assert isinstance(sample_many_out[3], tuple)
    assert sample_many_out[3][0] == 1
    assert sample_many_out[3][1].shape == (32, 8)

def test_sample_force_modality_at_start_without_shape():
    # forcing only the modality type falls back to the modality's default shape

    model = make_sampling_model(num_modalities = 2)

    noise = torch.randn(16, 16)
    prime = tensor([model.som_ids[0]])

    outs = model.sample_many(
        [[prime]],
        force_modality_at_start = 1,
        init_modality_noise = noise,
        max_length = 32,
        text_temperature = 0.,
        cfg_scale = 1.,
        modality_steps = 4
    )

    assert len(outs) == 1

    sample = outs[0]

    assert isinstance(sample[1], tuple)
    assert sample[1][0] == 1
    assert sample[1][1].shape == (3, 3, 16) # default shape (3, 3) with latent dim 16

def test_sample_force_modality_at_start_heterogeneous_prompts():
    # a batch of prompts with different text and video lengths, all forced to decode the same
    # action shape

    model = make_video_action_model()

    text_1 = randint(0, 16, (2,))
    text_2 = randint(0, 16, (5,))

    video_1 = randn(16, 4, 4, 4) # 4 frames
    video_2 = randn(16, 2, 4, 4) # 2 frames
    video_3 = randn(16, 6, 4, 4) # 6 frames

    outs = model.sample_many(
        [
            [text_1, (0, video_1)],
            [text_2, (0, video_2)],
            [(0, video_3)],
        ],
        force_modality_at_start = (1, (32,)),
        max_length = 128,
        text_temperature = 0.,
        cfg_scale = 1.,
        modality_steps = 4
    )

    assert len(outs) == 3

    for sample in outs:
        assert isinstance(sample[-2], tuple)
        assert sample[-2][0] == 1
        assert sample[-2][1].shape == (32, 8) # same forced action shape

def test_sample_force_modality_at_start_equivalent_sample_one_many():
    # `sample_many` with a forced modality must produce the same samples as `sample_one` run per prompt

    model = make_video_action_model()

    text = randint(0, 16, (3,))
    video = randn(16, 4, 4, 4)
    noise = torch.randn(32, 8)

    assert_sample_equivalence(
        model,
        [[text, (0, video)], [text, (0, video)]],
        force_modality_at_start = (1, (32,)),
        init_modality_noise = noise,
        max_length = 64,
        cfg_scale = 1.
    )

# context only spans - a trailing bool flag on a text tensor or modality tuple marks it as
# context: attended to, but no loss on any of its tokens

def make_loss_masked_model(strategy = 'grouped', use_flex_attn = False):
    return Transfusion(
        num_text_tokens = 16,
        dim_latent = 16,
        modality_default_shape = (4, 4),
        modality_processing = strategy,
        transformer = dict(
            dim = 16,
            depth = 2,
            dim_head = 8,
            heads = 2,
            use_flex_attn = use_flex_attn
        )
    ).eval()

def test_loss_masking():
    # the trailing weight of a sample item - `True` / `1` is the default, `False` / `0` gives no loss,
    # numbers are loss weights - demonstrated at the e2e level

    model = make_loss_masked_model()

    text = randint(0, 16, (8,))
    image = randn(4, 4, 16)

    def loss_of(sample, **kwargs):
        torch.manual_seed(0)
        return model(sample, times = tensor([[0.5]]), **kwargs)

    loss_default, breakdown_default = loss_of([[text, (0, image), text]], return_breakdown = True)

    # `True` and `1` are the same as the default

    assert torch.allclose(loss_of([[text, (0, image, True), text]]), loss_default)
    assert torch.allclose(loss_of([[text, (0, image, 1), text]]), loss_default)

    # a `0.5` weight halves the image's contribution to the loss

    loss_half = loss_of([[text, (0, image, 0.5), text]])

    assert 0. < loss_half < loss_default

    # `0` and `False` mask the image out of the loss - `False` also withholds it from attention

    _, breakdown_zero = loss_of([[text, (0, image, 0.), text]], return_breakdown = True)
    assert breakdown_zero.flow == []

    _, breakdown_false = loss_of([[text, (0, image, False), text]], return_breakdown = True)
    assert breakdown_false.flow == []
    assert not torch.equal(breakdown_false.text, breakdown_zero.text) # `False` excludes the span from attention - the suffix text conditions differently

    # a fully masked sample - no flow loss at all, only the [eos] target remains

    loss_masked, breakdown = loss_of([[(text, False), (0, image, False)]], return_breakdown = True)
    assert breakdown.flow == []
    assert loss_masked > 0.

    # under the default time schedule (no explicit `times`), context-only (0-weight) modalities
    # stay clean (t = 1.) across every processing strategy; explicit `times` still overrides

    for strategy in ('naive', 'grouped', 'flat', 'hybrid', 'auto'):
        strat_model = make_loss_masked_model(strategy)
        ctx_batch = [[(0, image, 0.), text, (0, image)]]

        _, sampled_times = strat_model(ctx_batch, return_times = True)
        assert sampled_times[0, 0].item() == 1.0

        explicit = tensor([[0.25, 0.75]])
        _, explicit_times = strat_model(ctx_batch, times = explicit, return_times = True)
        assert torch.equal(explicit_times, explicit)

def test_per_token_loss_masking():
    # a Float or Bool tensor on an item gives per-token loss weights over its tokens

    model = make_loss_masked_model()

    image = randn(4, 4, 16)

    def loss_of(sample, **kwargs):
        torch.manual_seed(0)
        return model(sample, times = tensor([[0.5]]), **kwargs)

    loss_default, _ = loss_of([[ (0, image) ]], return_breakdown = True)

    # an all-ones mask is the default

    assert torch.allclose(loss_of([[ (0, image, torch.ones(16)) ]]), loss_default)

    # the length is asserted

    with pytest.raises(AssertionError, match = 'per-token loss weights'):
        model([[(0, image, torch.ones(15))]])

    with pytest.raises(AssertionError, match = 'per-token loss weights'):
        model([[(randint(0, 16, (8,)), torch.ones(7))]])

    # Bool masks are accepted - only the masked tokens train

    half_mask = torch.linspace(0., 1., 16) > 0.5

    loss_bool, _ = loss_of([[(0, image, half_mask)]], return_breakdown = True)
    assert 0. < loss_bool < loss_default

    loss_zero, breakdown = loss_of([[(0, image, torch.zeros(16, dtype = torch.bool))]], return_breakdown = True)
    assert breakdown.flow == []
    assert loss_zero < loss_bool

def test_modal_loss_weight_specs():
    # every loss weight form on a modality in one batch - bool, float and per-token Bool / Float
    # tensors all work together

    model = make_loss_masked_model()

    images = [randn(4, 4, 16) for _ in range(6)]

    def loss_of(specs):
        batch = [[(0, image, spec)] for image, spec in zip(images, specs)]
        torch.manual_seed(0)
        return model(batch, times = tensor([[0.5]] * len(specs)), return_breakdown = True)

    half_mask = torch.linspace(0., 1., 16) > 0.5
    random_weights = torch.rand(16) * 0.5

    # a multidimensional list works too - flattened to the item's tokens

    grid_mask = [[1., 0., 0., 1.], [0., 1., 1., 0.], [1., 0., 1., 0.], [0., 1., 0., 1.]]

    mixed_specs = [True, 0.5, half_mask, random_weights, False, 0.]

    loss_mixed, breakdown_mixed = loss_of(mixed_specs)
    loss_defaults, _ = loss_of([1.0] * 6)

    assert breakdown_mixed.flow[0] > 0. # the weighted instances still train
    assert loss_mixed < loss_defaults   # the masked and weighted instances contribute less

    # a fully masked batch - no flow loss at all

    _, breakdown_masked = loss_of([False, 0., torch.zeros(16, dtype = torch.bool), torch.zeros(16), torch.zeros(16, dtype = torch.bool), torch.zeros(16)])
    assert breakdown_masked.flow == []

    # Bool and Float tensors of the same values are interchangeable, so are lists

    bool_specs = [half_mask, half_mask, torch.ones(16, dtype = torch.bool), grid_mask, torch.zeros(16, dtype = torch.bool), half_mask]
    float_specs = [half_mask.float(), half_mask.float(), torch.ones(16), tensor(grid_mask, dtype = torch.float), torch.zeros(16), half_mask.float()]

    _, breakdown_bool = loss_of(bool_specs)
    _, breakdown_float = loss_of(float_specs)

    assert torch.allclose(breakdown_bool.flow[0], breakdown_float.flow[0])

def test_context_only_spans_survive_encoder():
    # the weight on a modality must survive the encoders

    model = make_loss_masked_model()

    image = randn(4, 4, 16)

    out = apply_fn_modality_type(nn.Identity(), [(0, image, 0.5), (0, image)], modality_type = 0)

    assert len(out[0]) == 3 and out[0][2] == 0.5
    assert len(out[1]) == 2 and out[1][0] == 0

    assert model([[(0, image, 0.), (0, randn(4, 4, 16))]]).item() > 0.

def test_loss_masking_with_velocity_consistency():
    # velocity consistency with a masked demo in the batch - the ema pred flows stay aligned

    mock_encoder = nn.Conv2d(3, 16, 3, padding = 1)
    mock_decoder = nn.Conv2d(16, 3, 3, padding = 1)

    model = Transfusion(
        num_text_tokens = 12,
        dim_latent = 16,
        channel_first_latent = True,
        modality_default_shape = (4, 4),
        modality_encoder = mock_encoder,
        modality_decoder = mock_decoder,
        transformer = dict(
            dim = 16,
            depth = 1
        )
    )

    ema_model = model.create_ema(beta = 0.95, update_every = 1, update_after_step = 5)
    assert ema_model.beta == 0.95 and ema_model.update_every == 1 and ema_model.update_after_step == 5

    text_and_images = [
        [
            randint(0, 12, (16,)),
            (0, randn(3, 8, 8), 0.), # masked demo - no loss, still attended
            randint(0, 12, (8,)),
            randn(3, 7, 7)
        ],
    ]

    loss, breakdown = model(
        text_and_images,
        velocity_consistency_ema_model = ema_model,
        return_breakdown = True
    )

    loss.backward()

    assert exists(breakdown.velocity)

def test_context_only_spans_flagged_prompts_sampling():
    # weights on prompt modalities are tolerated by sampling (everything in the prompt is context anyway)

    model = make_loss_masked_model()

    text = randint(0, 16, (3,))
    video = randn(4, 4, 16)

    sample = model.sample_one(
        [text, (0, video, True)],
        force_modality_at_start = (0, (4, 4)),
        max_length = 64,
        text_temperature = 0.,
        cfg_scale = 1.,
        modality_steps = 4
    )

    assert isinstance(sample[1], tuple)
    assert sample[1].modality_type == 0
    assert torch.allclose(sample[1].tensor, video)
    assert sample[1].loss_weight is True

    (sample_many_out,) = model.sample_many(
        [[text, (0, video, True)]],
        force_modality_at_start = (0, (4, 4)),
        max_length = 64,
        text_temperature = 0.,
        cfg_scale = 1.,
        modality_steps = 4
    )

    assert isinstance(sample_many_out[3], tuple)
    assert sample_many_out[3].modality_type == 0
    assert sample_many_out[3].tensor.shape == (4, 4, 16)

def test_loss_weight_edge_cases():
    # the remaining edges of the loss weight / context-only API: per-token weights on text, bare
    # `(tensor, weight)` specs, mixed weighted batches across processing and attention paths,
    # and weight specs during sampling

    model = make_loss_masked_model()
    text = randint(0, 16, (8,))
    image = randn(4, 4, 16)

    def loss_of(m, sample, **kwargs):
        torch.manual_seed(0)
        return m(sample, times = tensor([[0.5]]), **kwargs)

    # per-token weights on text - `(text_tensor, weights)`

    loss_default, _ = loss_of(model, [[text, (0, image)]], return_breakdown = True)
    loss_masked, _ = loss_of(model, [[(text, tensor([1., 0.] * 4)), (0, image)]], return_breakdown = True)

    assert 0. < loss_masked < loss_default

    with pytest.raises(AssertionError, match = 'per-token loss weights'):
        model([[(text, tensor([1.] * 9))]])

    # the bare `(tensor, weight)` form - no modality type - runs through a channel first encoder

    mock_encoder = nn.Conv2d(3, 8, 1)
    mock_decoder = nn.Conv2d(8, 3, 1)

    enc_model = Transfusion(
        num_text_tokens = 12,
        dim_latent = 8,
        channel_first_latent = True,
        modality_default_shape = (4, 4),
        modality_encoder = mock_encoder,
        modality_decoder = mock_decoder,
        transformer = dict(dim = 16, depth = 1)
    ).train()

    assert enc_model([[(randn(3, 4, 4), 0.5)]], times = tensor([[0.5]])).item() > 0.

    # weighted, per-token weighted and context-only items mix in one batch - every strategy agrees

    mixed_batch = [
        [(0, randn(4, 4, 16), 0.5), randint(0, 16, (5,)), (0, randn(4, 4, 16), False)],
        [(0, randn(4, 4, 16), tensor([0., 1.] * 8)), (randint(0, 16, (4,)), False)],
    ]

    mixed_times = tensor([[0.3, 0.6], [0.7, 0.8]])

    from transfusion_pytorch.modality_processing import assert_strategies_equivalent

    assert_strategies_equivalent(model, mixed_batch, mixed_times, need_axial_pos_emb = False, return_loss = True, return_embed = False)

    if exists(flex_attention) and cuda_available:
        # both attention implementations agree on the loss for a context-only span

        flex_batch = [[(0, randn(4, 4, 16, device = 'cuda'), False), randint(0, 16, (5,), device = 'cuda')]]

        torch.manual_seed(0)
        loss_naive, _ = make_loss_masked_model().cuda()(flex_batch, times = tensor([[0.5]]), return_breakdown = True)

        torch.manual_seed(0)
        loss_flex, _ = make_loss_masked_model(use_flex_attn = True).cuda()(flex_batch, times = tensor([[0.5]]), return_breakdown = True)

        assert torch.allclose(loss_naive, loss_flex, atol = 1e-5)

    # weighted and zero weight prompt modalities are tolerated during sampling - naive and grouped

    for strategy in ('naive', 'grouped'):
        strategy_model = make_loss_masked_model(strategy)

        sample = strategy_model.sample_one(
            [text, (0, image, 0.5)],
            force_modality_at_start = (0, (4, 4)),
            max_length = 32,
            text_temperature = 0.,
            cfg_scale = 2.,
            modality_steps = 2
        )

        assert sample[1].modality_type == 0
        assert sample[1].loss_weight == 0.5

        zero_sample = strategy_model.sample_one(
            [(0, image, 0.)],
            force_modality_at_start = (0, (4, 4)),
            max_length = 32,
            text_temperature = 0.,
            cfg_scale = 1.,
            modality_steps = 2
        )

        assert zero_sample[1].loss_weight == 0.

def test_forward_text_return_embed():
    model = Transfusion(
        num_text_tokens = 100,
        transformer = dict(dim = 32, depth = 1)
    )

    text = randint(0, 100, (2, 8))
    embed = model(text, return_loss = False, return_embed = True)
    assert embed.shape == (2, 8, 32)

def test_generate_modality_only_unprocessed():
    mock_decoder = nn.Conv2d(16, 3, 3, padding = 1)

    model = Transfusion(
        num_text_tokens = 0,
        dim_latent = 16,
        channel_first_latent = True,
        modality_default_shape = (4, 4),
        modality_decoder = mock_decoder,
        transformer = dict(dim = 16, depth = 1)
    )

    latent = model.generate_modality_only(modality_steps = 2, return_unprocessed_modalities = True)
    assert latent.shape == (1, 16, 4, 4)

    decoded = model.generate_modality_only(modality_steps = 2, return_unprocessed_modalities = False)
    assert decoded.shape == (1, 3, 4, 4)

def test_modality_only_forward_options():
    model = Transfusion(
        num_text_tokens = 0,
        dim_latent = 16,
        channel_first_latent = True,
        modality_default_shape = (4, 4),
        transformer = dict(dim = 16, depth = 1)
    )

    images = randn(2, 16, 4, 4)
    times = tensor([0.2, 0.8])

    pred_flow = model(images, times = times, return_loss = False)
    assert pred_flow.shape == images.shape

    loss, (_, velocity_loss, _) = model(
        images,
        times = times,
        velocity_consistency_ema_model = deepcopy(model),
        return_breakdown = True
    )
    assert torch.isfinite(loss) and velocity_loss.requires_grad
    velocity_loss.backward()

# block-causal flow matching

BLOCK_CAUSAL_STRATEGIES = ('naive', 'grouped', 'flat', 'hybrid', 'auto')

def make_block_causal_model(**overrides):
    kwargs = dict(
        num_text_tokens = 12,
        dim_latent = (8, 6),
        channel_first_latent = (True, False),
        modality_default_shape = ((2, 2), (3,)),
        modality_num_dim = (2, 1),
        add_pos_emb = (True, True),
        prob_uncond = 0.,
        block_causal = True,
        transformer = dict(
            dim = 16,
            depth = 2,
            dim_head = 8,
            heads = 2,
            unet_skips = True,
            use_value_residual = True,
            use_flex_attn = False,
        )
    )
    kwargs.update(overrides)
    return Transfusion(**kwargs)

@pytest.mark.parametrize('strategy', ('naive', 'auto'))
@pytest.mark.parametrize('model_output_clean', (False, True))
def test_block_causal_kv_cache_inference_equivalence(strategy, model_output_clean):
    # one vectorized [C || Z] forward pass must match step-by-step kv-cached inference
    # (clean modalities committed at t = 1.) for every modality flow and every text token

    torch.manual_seed(0)
    model = make_block_causal_model(modality_processing = strategy, model_output_clean = model_output_clean).eval()

    t0, t1, t2, t3 = tensor([1, 2, 3]), tensor([4, 5]), tensor([6, 7, 8]), tensor([9, 10])
    m1, m2, m3 = randn(8, 2, 2), randn(3, 6), randn(8, 2, 3)

    sample = [t0, (0, m1), t1, (1, m2), t2, (0, m3), t3]
    times = tensor([[0.2, 0.55, 0.85]])

    with torch.no_grad(), patch('torch.randn_like', side_effect = lambda x: torch.zeros_like(x)):
        pred_flows = model([sample], times = times, return_only_pred_flows = True)
        _, _, hiddens = model([sample], times = times, return_breakdown = True, return_hiddens = True)

    total_noisy_len = 4 + 3 + 6
    text_logits_train = model.to_text_logits(hiddens[-1][:, :-total_noisy_len])

    def frame_prefix(mtype, shape):
        mod = model.get_modality_info(mtype)
        return torch.cat((tensor([model.meta_id]), model.char_tokenizer(','.join(map(str, shape))), tensor([mod.som_id])))

    def eom_tok(mtype):
        return tensor([model.get_modality_info(mtype).eom_id])

    def step_text_cache(history, seg, cache, num_past):
        embs = []
        past_times = torch.ones((1, num_past))

        for tok in seg:
            tok_t = tok.unsqueeze(0)
            history = [*history[:-1], torch.cat((history[-1], tok_t))] if torch.is_tensor(history[-1]) else [*history, tok_t]

            (emb, _), cache = model(
                [history],
                times = past_times,
                return_loss = False,
                return_embed = True,
                cache = cache,
                decode_length = 1,
                return_kv_cache = True,
                decoding_text_or_modality = 'text'
            )
            embs.append(emb)

        return history, torch.cat(embs, dim = 1), cache

    def eval_and_commit_modality(history, mtype, clean_m, t_val, mod_len, cache, num_past):
        noised_m = t_val * clean_m
        step_times = torch.cat((torch.ones((1, num_past)), tensor([[t_val]])), dim = -1)

        emb_noisy, get_pf = model(
            [[*history, (mtype, noised_m)]],
            times = step_times,
            return_embed = True,
            cache = cache,
            decode_length = mod_len,
            decoding_text_or_modality = 'modality'
        )
        pf_inf = model.get_modality_info(mtype).model_to_latent(get_pf[mtype][-1](emb_noisy, need_splice = False).unsqueeze(0))[0]

        _, cache = model(
            [[*history, (mtype, clean_m)]],
            times = torch.ones((1, num_past + 1)),
            return_loss = False,
            return_embed = True,
            cache = cache,
            decode_length = mod_len,
            return_kv_cache = True,
            decoding_text_or_modality = 'modality'
        )
        return [*history, (mtype, clean_m)], pf_inf, cache

    with torch.no_grad():
        seg0 = torch.cat((tensor([model.sos_id]), t0, frame_prefix(0, (2, 2))))
        (emb0, _), cache = model(
            [[seg0]],
            times = torch.empty((1, 0)),
            return_loss = False,
            return_embed = True,
            return_kv_cache = True,
            decoding_text_or_modality = 'text'
        )
        history = [seg0]

        history, pf_m1, cache = eval_and_commit_modality(history, 0, m1, times[0, 0].item(), 4, cache, 0)
        seg1 = torch.cat((eom_tok(0), t1, frame_prefix(1, (3,))))
        history, emb1, cache = step_text_cache(history, seg1, cache, 1)

        history, pf_m2, cache = eval_and_commit_modality(history, 1, m2, times[0, 1].item(), 3, cache, 1)
        seg2 = torch.cat((eom_tok(1), t2, frame_prefix(0, (2, 3))))
        history, emb2, cache = step_text_cache(history, seg2, cache, 2)

        history, pf_m3, cache = eval_and_commit_modality(history, 0, m3, times[0, 2].item(), 6, cache, 2)
        seg3 = torch.cat((eom_tok(0), t3))
        history, emb3, cache = step_text_cache(history, seg3, cache, 3)

    assert torch.allclose(pred_flows[0][0], pf_m1, atol = 1e-5)
    assert torch.allclose(pred_flows[1][0], pf_m2, atol = 1e-5)
    assert torch.allclose(pred_flows[0][1], pf_m3, atol = 1e-5)

    off1 = len(seg0) + 4
    off2 = off1 + len(seg1) + 3
    off3 = off2 + len(seg2) + 6

    assert torch.allclose(text_logits_train[:, :len(seg0)], model.to_text_logits(emb0), atol = 1e-5)
    assert torch.allclose(text_logits_train[:, off1:off1 + len(seg1)], model.to_text_logits(emb1), atol = 1e-5)
    assert torch.allclose(text_logits_train[:, off2:off2 + len(seg2)], model.to_text_logits(emb2), atol = 1e-5)
    assert torch.allclose(text_logits_train[:, off3:off3 + len(seg3)], model.to_text_logits(emb3), atol = 1e-5)

@pytest.mark.parametrize('strategy', ('naive', 'auto'))
def test_block_causal_zero_leakage_gradients(strategy):
    # at t = 0, noised M_k = eps has zero direct path from clean M_k, so any nonzero grad from M_k
    # into pred_flow(M_k) or future M_j would expose leakage from the clean stream C

    torch.manual_seed(1)
    model = make_block_causal_model(modality_processing = strategy).eval()

    def assert_zero_grad(g):
        assert not exists(g) or g.abs().max() == 0.

    m1 = randn(8, 2, 2, requires_grad = True)
    m2 = randn(3, 6, requires_grad = True)
    m3 = randn(8, 2, 2, requires_grad = True)

    sample = [tensor([1, 2]), (0, m1), tensor([3, 4]), (1, m2), tensor([5, 6]), (0, m3), tensor([7, 8])]
    times = tensor([[0., 0., 0.]])

    pred_flows = model([sample], times = times, return_only_pred_flows = True)
    g1, g2, g3 = torch.autograd.grad(pred_flows[1][0].sum(), (m1, m2, m3), allow_unused = True)

    assert exists(g1) and g1.abs().max() > 1e-6
    assert_zero_grad(g2)
    assert_zero_grad(g3)

    pred_flows = model([sample], times = times, return_only_pred_flows = True)
    g1, g2, g3 = torch.autograd.grad(pred_flows[0][0].sum(), (m1, m2, m3), allow_unused = True)

    assert_zero_grad(g1)
    assert_zero_grad(g2)
    assert_zero_grad(g3)

    # clean text T_1 right after M_1 attends to clean M_1 even when t_1 = 0, never to M_2 or M_3

    _, _, hiddens = model([sample], times = times, return_breakdown = True, return_hiddens = True)
    meta_len = len(model.char_tokenizer('2,2')) + 2 # [meta] + "2,2" + [som]
    t1_start = 1 + 2 + meta_len + 4 + 1 # [sos] + T_0 + meta(M_1) + M_1 + [eom]
    g1, g2, g3 = torch.autograd.grad(hiddens[-1][0, t1_start:t1_start + 2].sum(), (m1, m2, m3), allow_unused = True)

    assert exists(g1) and g1.abs().max() > 1e-6
    assert_zero_grad(g2)
    assert_zero_grad(g3)

@pytest.mark.parametrize('strategy', BLOCK_CAUSAL_STRATEGIES)
@pytest.mark.parametrize('model_output_clean', (False, True))
def test_block_causal_heterogeneous_modality_counts(strategy, model_output_clean):
    # heterogeneous batch with 0, 1, 3, and 2 modalities (mixed types, shapes, withheld context, exclusions):
    # finite grads across uneven noisy padding + exact per-sample invariance vs batch_size = 1

    torch.manual_seed(123)
    model = make_block_causal_model(modality_processing = strategy, model_output_clean = model_output_clean).eval()

    s0 = [randint(0, 12, (10,))]
    s1 = [randint(0, 12, (3,)), (0, randn(8, 2, 2)), randint(0, 12, (4,))]
    s2 = [randint(0, 12, (2,)), (0, randn(8, 2, 3)), randint(0, 12, (3,)), (1, randn(5, 6), 0.), randint(0, 12, (2,)), (0, randn(8, 3, 3)), randint(0, 12, (3,))]
    s3 = [randint(0, 12, (2,)), (1, randn(2, 6), False), randint(0, 12, (3,)), (1, randn(4, 6)), randint(0, 12, (2,))]

    batch = [s0, s1, s2, s3]
    times = tensor([
        [0., 0., 0.],
        [0.35, 0., 0.],
        [0.2, 1., 0.8],
        [1., 0.65, 0.],
    ])

    loss, bd = model(batch, times = times, return_breakdown = True)
    assert torch.isfinite(loss) and torch.isfinite(bd.text) and all(torch.isfinite(f) for f in bd.flow)

    loss.backward()
    for p in model.parameters():
        if exists(p.grad):
            assert torch.isfinite(p.grad).all()
    model.zero_grad()

    with torch.no_grad(), patch('torch.randn_like', side_effect = lambda x: torch.zeros_like(x)):
        batched_pf = model(batch, times = times, return_only_pred_flows = True)
        _, _, batched_hiddens = model(batch, times = times, return_breakdown = True, return_hiddens = True)

        pf_s1 = model([s1], times = times[1:2, :1], return_only_pred_flows = True)
        pf_s2 = model([s2], times = times[2:3, :3], return_only_pred_flows = True)
        pf_s3 = model([s3], times = times[3:4, :2], return_only_pred_flows = True)

        _, _, h_s0 = model([s0], times = torch.empty((1, 0)), return_breakdown = True, return_hiddens = True)
        _, _, h_s1 = model([s1], times = times[1:2, :1], return_breakdown = True, return_hiddens = True)

    assert torch.allclose(batched_pf[0][0], pf_s1[0][0], atol = 1e-5)
    assert torch.allclose(batched_pf[0][1], pf_s2[0][0], atol = 1e-5)
    assert torch.allclose(batched_pf[0][2], pf_s2[0][1], atol = 1e-5)
    assert torch.allclose(batched_pf[1][0], pf_s3[1][0], atol = 1e-5)

    len_s0 = h_s0[-1].shape[1]
    len_s1 = h_s1[-1].shape[1] - 4
    assert torch.allclose(batched_hiddens[-1][0, :len_s0], h_s0[-1][0], atol = 1e-5)
    assert torch.allclose(batched_hiddens[-1][1, :len_s1], h_s1[-1][0, :len_s1], atol = 1e-5)

@pytest.mark.parametrize('model_output_clean', (False, True))
@pytest.mark.parametrize('recon_weight', (0., 0.1))
def test_block_causal_strategies_equivalent(model_output_clean, recon_weight):
    torch.manual_seed(42)
    base_model = make_block_causal_model(
        model_output_clean = model_output_clean,
        reconstruction_loss_weight = recon_weight,
        modality_processing = 'naive'
    ).eval()

    batch = [
        [randint(0, 12, (4,)), (0, randn(8, 2, 2), 0.), randint(0, 12, (3,)), (1, randn(3, 6)), randint(0, 12, (2,)), (0, randn(8, 2, 3), 2.)],
        [randint(0, 12, (3,)), (0, randn(8, 2, 2), False), randint(0, 12, (5,)), (0, randn(8, 2, 2)), randint(0, 12, (2,))],
    ]
    times = tensor([[0.3, 0.7, 0.4], [0.5, 0.8, 0.]])

    ref_loss = ref_bd = None

    for strategy in BLOCK_CAUSAL_STRATEGIES:
        model = deepcopy(base_model)
        model.modality_processing = strategy

        with patch('torch.randn_like', side_effect = lambda x: torch.zeros_like(x)):
            loss, bd = model(batch, times = times, return_breakdown = True)

        if not exists(ref_loss):
            ref_loss, ref_bd = loss.detach(), bd
        else:
            assert torch.allclose(loss.detach(), ref_loss, atol = 1e-5)
            assert torch.allclose(bd.text.detach(), ref_bd.text.detach(), atol = 1e-5)
            assert all(torch.allclose(a.detach(), b.detach(), atol = 1e-5) for a, b in zip(bd.flow, ref_bd.flow))

def test_block_causal_override_context_noise_and_aux():
    torch.manual_seed(7)
    default_model = Transfusion(
        num_text_tokens = 12,
        dim_latent = 8,
        modality_default_shape = (2, 2),
        transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2, use_flex_attn = False)
    )
    assert default_model.block_causal is True
    assert default_model.block_causal_context_noise == 0.
    assert default_model.block_causal_context_clean_prob == 0.5

    # context-stream uniform noise schedule: pure uniform (clean_prob = 0), mixed (0.5), withheld = 1., eval = None
    assert sample_context_times(2, 3, 0.2, None, torch.device('cpu'), training = False) is None
    ctx_unif = sample_context_times(8, 3, 0.2, [(0, 0), (1, 2)], torch.device('cpu'), training = True, clean_prob = 0.)
    assert (ctx_unif >= 0.8).all() and (ctx_unif <= 1.).all()
    assert ctx_unif[0, 0] == 1. and ctx_unif[1, 2] == 1. and (ctx_unif[2:] < 1.).all()

    ctx_mix = sample_context_times(64, 4, 0.2, None, torch.device('cpu'), training = True, clean_prob = 0.5)
    assert (ctx_mix == 1.).any() and (ctx_mix < 1.).any() and (ctx_mix >= 0.8).all()

    model = make_block_causal_model(
        block_causal = False,
        block_causal_context_noise = 0.15,
        block_causal_context_clean_prob = 0.,
        transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2, dropout = 0.1, use_flex_attn = False)
    )
    ema = model.create_ema()

    batch = [
        [randint(0, 12, (4,)), (0, randn(8, 2, 2)), randint(0, 12, (3,)), (1, randn(3, 6))],
        [randint(0, 12, (4,)), (0, randn(8, 2, 2)), randint(0, 12, (3,)), (1, randn(3, 6))],
    ]

    # per-call toggle + velocity consistency
    loss_base = model(batch, block_causal = False)
    loss_bc = model(batch, block_causal = True, velocity_consistency_ema_model = ema)
    assert torch.isfinite(loss_base) and torch.isfinite(loss_bc)
    loss_bc.backward()

    # all-withheld context batch -> zero noisy tokens
    withheld_batch = [[(0, randn(8, 2, 2), 0.), randint(0, 12, (4,))] for _ in range(2)]
    loss_w, bd_w = model(withheld_batch, block_causal = True, return_breakdown = True)
    assert torch.isfinite(loss_w) and bd_w.flow == []

    # partial-withheld prompt images skip noisy projection and unlock noisy_uniform_direct

    from transfusion_pytorch.modality_processing import get_lru_cache

    seen_batch_sizes = []

    class CountProj(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(8, 16)

        def forward(self, x):
            seen_batch_sizes.append(x.shape[0])
            return self.lin(x)

    count_model = Transfusion(
        num_text_tokens = 12,
        dim_latent = 8,
        modality_default_shape = (2, 2),
        pre_post_transformer_enc_dec = (CountProj(), nn.Linear(16, 8)),
        block_causal = True,
        prob_uncond = 0.,
        modality_processing = 'auto',
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2, use_flex_attn = False)
    )

    count_model([[(0, randn(2, 2, 8), 0.), (0, randn(2, 2, 8))] for _ in range(3)]).backward()

    assert seen_batch_sizes == [6, 3]
    plan = next(iter(get_lru_cache(count_model, '_forward_plan_cache').store.values()))
    assert plan.noisy_uniform_direct
    assert isinstance(plan.groups[0].noisy_extract_sel, slice)

    # self-flow + rollout commit_context_time
    bc_model = make_block_causal_model(block_causal = True, block_causal_context_noise = 0.1)
    sf_loss, _ = SelfMaskedRepTraining(bc_model, student_layer = -2, teacher_layer = -1)(batch)
    assert torch.isfinite(sf_loss)
    sf_loss.backward()

    s1 = bc_model.sample_one([randint(0, 12, (3,))], max_length = 8, modality_steps = 3, cache_kv = True, commit_context_time = 0.95)
    sm = bc_model.sample_many([[randint(0, 12, (3,))], [randint(0, 12, (2,))]], max_length = 8, modality_steps = 3, commit_context_time = 0.95)
    assert len(s1) > 0 and len(sm) == 2

    # non-static conv encoder + downsampling unet projection
    unet_model = Transfusion(
        num_text_tokens = 12,
        dim_latent = 8,
        channel_first_latent = True,
        modality_default_shape = (4, 4),
        modality_num_dim = 2,
        add_pos_emb = True,
        modality_encoder = nn.Conv2d(3, 8, 3, padding = 1),
        pre_post_transformer_enc_dec = (nn.Conv2d(8, 16, 2, stride = 2), nn.ConvTranspose2d(16, 8, 2, stride = 2)),
        block_causal = True,
        block_causal_context_noise = 0.1,
        transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2, use_flex_attn = False)
    )
    loss_u = unet_model([[randint(0, 12, (3,)), (0, randn(3, 4, 4), 0.), randint(0, 12, (2,)), randn(3, 4, 4)] for _ in range(2)])
    assert torch.isfinite(loss_u)
    loss_u.backward()

    # non-static conv encoder with flat heterogeneous shapes + partial withheld

    flat_enc_model = Transfusion(
        num_text_tokens = 12,
        dim_latent = 8,
        channel_first_latent = True,
        modality_default_shape = (4, 4),
        modality_num_dim = 2,
        add_pos_emb = True,
        modality_encoder = nn.Conv2d(3, 8, 3, padding = 1),
        block_causal = True,
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2, use_flex_attn = False)
    )

    flat_enc_loss = flat_enc_model([
        [randint(0, 12, (3,)), (0, randn(3, 4, 4), 0.), (0, randn(3, 4, 6))],
        [randint(0, 12, (2,)), (0, randn(3, 5, 4), False), (0, randn(3, 4, 4))]
    ])
    assert torch.isfinite(flat_enc_loss)
    flat_enc_loss.backward()


# multiple discrete and continuous modalities tests

class MockImageEncoder(nn.Module):
    def __init__(self, num_tokens = 16, channels = 3, patch_size = 2):
        super().__init__()
        self.to_logits = nn.Conv2d(channels, num_tokens, kernel_size = patch_size, stride = patch_size)

    def forward(self, img):
        return self.to_logits(img).argmax(dim = 1)

class MockImageDecoder(nn.Module):
    def __init__(self, num_tokens = 16, channels = 3, patch_size = 2):
        super().__init__()
        self.patch_size = patch_size
        self.embed = nn.Embedding(num_tokens, channels * patch_size * patch_size)

    def forward(self, ids):
        return rearrange(self.embed(ids), 'b h w (c p1 p2) -> b c (h p1) (w p2)', p1 = self.patch_size, p2 = self.patch_size)

class MockActionEncoder(nn.Module):
    def __init__(self, num_tokens = 10, dim = 4):
        super().__init__()
        self.to_logits = nn.Linear(dim, num_tokens)

    def forward(self, x):
        return self.to_logits(x).argmax(dim = -1)

class MockActionDecoder(nn.Module):
    def __init__(self, num_tokens = 10, dim = 4):
        super().__init__()
        self.embed = nn.Embedding(num_tokens, dim)

    def forward(self, ids):
        return self.embed(ids)

def assert_samples_equal(a, b):
    assert len(a) == len(b)

    for x, y in zip(a, b):
        if not isinstance(x, ModalityItem):
            assert torch.equal(x, y)
            continue

        assert isinstance(y, ModalityItem)
        assert x.modality_type == y.modality_type
        assert torch.allclose(x.tensor, y.tensor, atol = 1e-5)

def test_discrete_modalities_e2e():
    torch.manual_seed(0)

    vocab = 8
    dec = MockActionDecoder(num_tokens = vocab, dim = 4)

    model = Transfusion(
        num_text_tokens = 4,
        modalities = dict(
            tokens = Modality(
                num_tokens = vocab,
                decoder = dec,
                default_shape = (3,),
                num_dim = 1
            )
        ),
        transformer = dict(dim = 32, depth = 2, heads = 4)
    )

    assert model.num_modalities == 0
    assert model.num_discrete_modalities == 1
    assert all(p not in model.parameters_without_encoder_decoder() for p in dec.parameters())

    # structured text logit mask allows [sod] but blocks [eod] and payload token ids

    dmod = model.get_discrete_modality_info('tokens')
    mask = model.non_discrete_logits_mask
    assert mask[:4].all() and mask[model.eos_id] and mask[model.meta_id] and mask[dmod.sod_id]
    assert not mask[dmod.eod_id]
    assert not mask[dmod.token_offset : dmod.token_offset + dmod.num_tokens].any()

    # discrete payload attention is strictly causal across both naive and compiled strategies

    model.eval()
    for strategy in ('naive', 'auto'):
        model.modality_processing = strategy
        with torch.no_grad():
            a = model([[tensor([0, 1]), ('tokens', tensor([1, 2, 3]))]], return_loss = False)
            b = model([[tensor([0, 1]), ('tokens', tensor([1, 2, 7]))]], return_loss = False)
        assert torch.allclose(a[:, :6], b[:, :6], atol = 1e-5)

    model.modality_processing = 'auto'
    model.train()

    # single-modality batched forward + self-masked rep training

    loss_batched = model(randint(0, vocab, (2, 3)), modality_type = 'tokens')
    loss_batched.backward()
    assert loss_batched.item() > 0

    embed = model(randint(0, vocab, (2, 3)), modality_type = 'tokens', return_loss = False, return_embed = True)
    assert embed.shape == (2, 3, 32)

    ssl_loss, _ = SelfMaskedRepTraining(model)([[tensor([0]), ('tokens', tensor([1, 2, 3]))]])
    ssl_loss.backward()
    assert torch.isfinite(ssl_loss)

    # overfit two prompt -> discrete mappings and verify exact raw + decoded generation

    target_0 = tensor([1, 2, 3])
    target_1 = tensor([5, 6, 7])

    batch = [
        [tensor([0]), ('tokens', target_0)],
        [tensor([1]), ('tokens', target_1)]
    ]

    optim = torch.optim.AdamW(model.parameters_without_encoder_decoder(), lr = 5e-3)

    for _ in range(160):
        optim.zero_grad()
        model(batch).backward()
        optim.step()

    sample_kwargs = dict(
        max_length = 12,
        text_temperature = 0.,
        cache_kv = True,
        force_modality_at_start = ('tokens', (3,)),
        return_without_prompt = True
    )

    for prompt_tok, expected in ((0, target_0), (1, target_1)):
        raw = model.sample_one(tensor([prompt_tok]), return_unprocessed_modalities = True, **sample_kwargs)
        assert raw[0].modality_type == 'tokens'
        assert torch.equal(raw[0].tensor, expected)

        decoded = model.sample_one(tensor([prompt_tok]), **sample_kwargs)
        assert torch.allclose(decoded[0].tensor, dec(expected.unsqueeze(0))[0], atol = 1e-5)

@pytest.mark.parametrize('block_causal', (False, True))
def test_mixed_discrete_and_continuous_named_e2e(block_causal: bool):
    torch.manual_seed(7)

    vis_enc, vis_dec = MockImageEncoder(16), MockImageDecoder(16)
    act_enc, act_dec = MockActionEncoder(10, 4), MockActionDecoder(10, 4)
    vid_enc = nn.Conv2d(3, 16, kernel_size = 2, stride = 2)
    vid_dec = nn.ConvTranspose2d(16, 3, kernel_size = 2, stride = 2)

    model = Transfusion(
        num_text_tokens = 12,
        modalities = dict(
            vision = Modality(
                num_tokens = 16,
                encoder = vis_enc,
                decoder = vis_dec,
                default_shape = (2, 2),
                num_dim = 2
            ),
            video = Modality(
                dim_latent = 16,
                channel_first = True,
                add_pos_emb = True,
                encoder = vid_enc,
                decoder = vid_dec,
                default_shape = (2, 2),
                num_dim = 2
            ),
            actions = Modality(
                num_tokens = 10,
                encoder = act_enc,
                decoder = act_dec,
                loss_weight = 2.0
            ),
            audio = dict(
                dim_latent = 8,
                default_shape = (3,)
            )
        ),
        block_causal = block_causal,
        transformer = dict(dim = 24, depth = 2)
    )

    assert model.num_modalities == 2
    assert model.num_discrete_modalities == 2
    assert model.continuous_id_to_key == ['video', 'audio']
    assert model.discrete_modality_keys == ('vision', 'actions')

    trainable = model.parameters_without_encoder_decoder()
    for codec in (vis_enc, vis_dec, act_enc, act_dec, vid_enc, vid_dec):
        assert all(p not in trainable for p in codec.parameters())

    batch = [
        [
            randint(0, 12, (5,)),
            ('vision', randn(3, 4, 4), 0.),
            ('video', randn(3, 4, 4)),
            ('actions', randn(4, 4), tensor([1., 0., 2., 1.])),
            ('audio', randn(3, 8))
        ],
        [
            randint(0, 12, (4,)),
            ('audio', randn(2, 8)),
            ('vision', randn(3, 4, 4)),
            ('video', randn(3, 4, 4)),
            ('actions', randn(3, 4), False)
        ]
    ]
    times = tensor([[0.3, 0.7], [0.4, 0.8]])

    # all processing strategies match naive identically

    model.eval()

    with patch('torch.randn_like', side_effect = torch.zeros_like):
        model.modality_processing = 'naive'
        torch.manual_seed(33)
        ref_loss, ref_bd = model(batch, times = times, return_breakdown = True)

        for strategy in ('grouped', 'flat', 'hybrid', 'auto'):
            model.modality_processing = strategy
            torch.manual_seed(33)
            loss, bd = model(batch, times = times, return_breakdown = True)
            assert torch.allclose(loss, ref_loss, atol = 1e-5)
            assert torch.allclose(bd.text, ref_bd.text, atol = 1e-5)

    # training with velocity consistency EMA + SelfMaskedRepTraining + single-modality dispatch

    model.train()
    ema_model = model.create_ema(update_every = 1)
    vc_loss, vc_bd = model(batch, velocity_consistency_ema_model = ema_model, return_breakdown = True)
    vc_loss.backward()
    assert len(vc_bd.flow) == 2
    assert len(vc_bd.velocity) == 2

    ssl_loss, _ = SelfMaskedRepTraining(model)(batch)
    ssl_loss.backward()
    assert torch.isfinite(ssl_loss)

    assert model(randn(2, 3, 4, 4), modality_type = 'video').item() > 0
    assert model(randn(2, 3, 8), modality_type = 'audio').item() > 0
    assert model(randn(2, 3, 4, 4), modality_type = 'vision').item() > 0
    assert model(randn(2, 5, 4), modality_type = 'actions').item() > 0
    assert model.generate_modality_only(batch_size = 2, modality_type = 'video', modality_steps = 3).shape == (2, 3, 4, 4)

    # sampling (with CFG) preserves external names across cache_kv = False/True and sample_many

    prompt = [randint(0, 12, (4,)), ('vision', randn(3, 4, 4)), ('audio', randn(3, 8))]

    for cache_kv in (False, True):
        vid = model.sample_one(
            prompt,
            max_length = 8,
            cache_kv = cache_kv,
            force_modality_at_start = ('video', (2, 2)),
            cfg_scale = 2.,
            modality_steps = 3,
            return_without_prompt = True
        )
        assert vid[0].modality_type == 'video'
        assert vid[0].tensor.shape == (3, 4, 4)

        act = model.sample_one(
            prompt,
            max_length = 6,
            cache_kv = cache_kv,
            force_modality_at_start = 'actions',
            return_without_prompt = True
        )
        assert act[0].modality_type == 'actions'
        assert act[0].tensor.shape[-1] == 4

    batched_aud = model.sample_many(
        [prompt, randint(0, 12, (4,))],
        max_length = 8,
        force_modality_at_start = ('audio', (4,)),
        cfg_scale = 2.,
        modality_steps = 3,
        return_without_prompt = True
    )
    assert all(s[0].modality_type == 'audio' and s[0].tensor.shape == (4, 8) for s in batched_aud)

def test_mixed_discrete_and_continuous_positional_e2e():
    torch.manual_seed(5)

    model = Transfusion(
        num_text_tokens = 10,
        modalities = [
            Modality(num_tokens = 12, default_shape = (4,)), # 0: discrete
            Modality(dim_latent = 16, default_shape = (3,)), # 1: continuous slot 0
            Modality(num_tokens = 8),                        # 2: discrete
            Modality(dim_latent = 6, default_shape = (2,))   # 3: continuous slot 1
        ],
        transformer = dict(dim = 24, depth = 2)
    )

    assert model.continuous_id_to_key == [1, 3]
    assert model.discrete_modality_keys == (0, 2)

    batch = [
        [randint(0, 10, (4,)), (0, randint(0, 12, (4,))), (1, randn(3, 16)), (2, randint(0, 8, (3,))), (3, randn(2, 6))],
        [randint(0, 10, (3,)), (3, randn(2, 6)), (0, randint(0, 12, (4,)), 0.), (1, randn(2, 16))]
    ]
    times = tensor([[0.3, 0.7], [0.5, 0.8]])

    model.eval()

    with patch('torch.randn_like', side_effect = torch.zeros_like):
        model.modality_processing = 'naive'
        torch.manual_seed(17)
        naive_loss = model(batch, times = times)

        model.modality_processing = 'auto'
        torch.manual_seed(17)
        auto_loss = model(batch, times = times)

    assert torch.allclose(naive_loss, auto_loss, atol = 1e-5)

    model.train()
    model(batch, times = times).backward()

    assert model(randint(0, 12, (2, 4)), modality_type = 0).item() > 0
    assert model(randn(2, 3, 16), modality_type = 1).item() > 0
    assert model(randint(0, 8, (2, 5)), modality_type = 2).item() > 0
    assert model.generate_modality_only(batch_size = 2, modality_type = 3, modality_steps = 3).shape == (2, 2, 6)

    prompt = [randint(0, 10, (3,)), (0, randint(0, 12, (4,))), (1, randn(3, 16))]

    for cache_kv in (False, True):
        for forced, key, expected_shape in (
            ((0, (4,)), 0, (4,)),
            ((1, (3,)), 1, (3, 16)),
            ((3, (2,)), 3, (2, 6))
        ):
            out = model.sample_one(
                prompt,
                max_length = 8,
                cache_kv = cache_kv,
                force_modality_at_start = forced,
                modality_steps = 3,
                return_without_prompt = True
            )
            assert out[0].modality_type == key
            assert out[0].tensor.shape == expected_shape

    out_2 = model.sample_many(
        [prompt],
        max_length = 6,
        force_modality_at_start = 2,
        return_without_prompt = True
    )[0]
    assert out_2[0].modality_type == 2
    assert out_2[0].tensor.dtype == torch.long

def test_modalities_validation_and_backwards_compat():
    # default (no `modalities`): 1 discrete language stream + continuous modalities with exact original vocab layout

    m1 = Transfusion(num_text_tokens = 64, transformer = dict(dim = 32, depth = 1))
    assert m1.num_modalities == 1
    assert m1.num_discrete_modalities == 0
    assert m1.text_embed.num_embeddings == 64 + 3 + 2 + 129

    m3 = Transfusion(
        num_text_tokens = 64,
        dim_latent = (16, 24, 32),
        modality_default_shape = ((4,), (2, 2), (8,)),
        transformer = dict(dim = 32, depth = 1)
    )
    assert m3.num_modalities == 3
    assert m3.num_discrete_modalities == 0
    assert m3.text_embed.num_embeddings == 64 + 3 + 6 + 129
    m3([[randint(0, 64, (6,)), (0, randn(4, 16)), (1, randn(2, 2, 24)), (2, randn(8, 32))]]).backward()

    # legacy continuous kwargs + named `modalities` compose cleanly

    hybrid = Transfusion(
        num_text_tokens = 12,
        dim_latent = 16,
        modality_default_shape = (3,),
        modalities = dict(
            grid = Modality(num_tokens = 8, num_dim = 2, default_shape = (2, 2)),
            actions = Modality(num_tokens = 6)
        ),
        transformer = dict(dim = 16, depth = 1)
    )
    assert hybrid.num_modalities == 1
    assert hybrid.num_discrete_modalities == 2
    hybrid([[randint(0, 12, (4,)), (0, randn(3, 16)), ('grid', randint(0, 8, (2, 2))), ('actions', randint(0, 6, (3,)))]]).backward()

    # validation checks

    with pytest.raises(AssertionError, match = 'exactly one'):
        Modality()

    with pytest.raises(AssertionError, match = 'exactly one'):
        Modality(num_tokens = 10, dim_latent = 16)

    with pytest.raises(AssertionError, match = 'duplicate modality keys'):
        Transfusion(
            num_text_tokens = 12,
            dim_latent = 16,
            modalities = {0: Modality(num_tokens = 8)},
            transformer = dict(dim = 16, depth = 1)
        )

    with pytest.raises(AssertionError, match = 'unknown modality'):
        hybrid([[('nonexistent', randint(0, 6, (3,)))]])

    with pytest.raises(AssertionError, match = 'expects integer token ids'):
        hybrid([[('actions', randn(3, 4))]])

    with pytest.raises(AssertionError, match = 'token ids must be in'):
        hybrid([[('actions', tensor([0, 1, 6]))]])

    with pytest.raises(AssertionError, match = 'expected 2 dims'):
        hybrid([[('grid', randint(0, 8, (4,)))]])

def test_multiple_discrete_modalities_decoding_e2e():
    torch.manual_seed(0)

    speech_dec = MockActionDecoder(num_tokens = 12, dim = 3)
    action_dec = MockActionDecoder(num_tokens = 8, dim = 4)
    code_enc = MockImageEncoder(num_tokens = 16)
    code_dec = MockImageDecoder(num_tokens = 16)

    model = Transfusion(
        num_text_tokens = 4,
        modalities = dict(
            speech = Modality(num_tokens = 12, decoder = speech_dec),
            actions = Modality(num_tokens = 8, decoder = action_dec, default_shape = (3,), num_dim = 1),
            code = Modality(num_tokens = 16, encoder = code_enc, decoder = code_dec, default_shape = (2, 2), num_dim = 2)
        ),
        transformer = dict(dim = 32, depth = 2, heads = 4)
    )

    # train two back-to-back multi-discrete sequences (variable-length + 1d shaped + 2d shaped)

    speech_0, actions_0 = tensor([1, 2]), tensor([3, 4, 5])
    code_img_0 = randn(3, 4, 4)
    with torch.no_grad():
        code_ids_0 = code_enc(code_img_0.unsqueeze(0))[0]

    actions_1, speech_1 = tensor([5, 4, 3]), tensor([9, 10, 11])

    batch = [
        [tensor([0]), ('speech', speech_0), ('actions', actions_0), ('code', code_img_0)],
        [tensor([1]), ('actions', actions_1), ('speech', speech_1)]
    ]

    optim = torch.optim.AdamW(model.parameters_without_encoder_decoder(), lr = 5e-3)
    for _ in range(220):
        optim.zero_grad()
        model(batch).backward()
        optim.step()

    model.eval()

    # verify exact multi-modality chaining and bit-for-bit equivalence: uncached == cached == batched

    prompts = [tensor([0]), tensor([1])]
    batched_raw = model.sample_many(prompts, max_length = 24, text_temperature = 0., return_without_prompt = True, return_unprocessed_modalities = True)

    for p, b_out in zip(prompts, batched_raw):
        nocache = model.sample_one(p, max_length = 24, text_temperature = 0., cache_kv = False, return_without_prompt = True, return_unprocessed_modalities = True)
        cached = model.sample_one(p, max_length = 24, text_temperature = 0., cache_kv = True, return_without_prompt = True, return_unprocessed_modalities = True)
        assert_samples_equal(nocache, cached)
        assert_samples_equal(nocache, b_out)

    assert [(item.modality_type, item.tensor.tolist()) for item in batched_raw[0]] == [
        ('speech', speech_0.tolist()),
        ('actions', actions_0.tolist()),
        ('code', code_ids_0.tolist())
    ]
    assert [(item.modality_type, item.tensor.tolist()) for item in batched_raw[1]] == [
        ('actions', actions_1.tolist()),
        ('speech', speech_1.tolist())
    ]

    batched_dec = model.sample_many(prompts, max_length = 24, text_temperature = 0., return_without_prompt = True)
    assert batched_dec[0][0].tensor.shape == (2, 3)
    assert batched_dec[0][1].tensor.shape == (3, 4)
    assert batched_dec[0][2].tensor.shape == (3, 4, 4)

    # heterogeneous batch mixing text + all 3 discrete modalities + empty prompt in lockstep

    mixed_prompts = [
        tensor([0]),
        tensor([1]),
        None,
        [tensor([0]), tensor([model.sod_ids['speech']])],
        [tensor([1]), tensor([model.sod_ids['actions']])],
        [tensor([0]), tensor([model.sod_ids['code']])],
        [tensor([0]), ('speech', speech_0)]
    ]

    orig_forward = model.transformer.forward
    call_count = 0

    def counting_forward(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_forward(*args, **kwargs)

    with patch.object(model.transformer, 'forward', side_effect = counting_forward):
        mixed_batched = model.sample_many(mixed_prompts, max_length = 20, text_temperature = 0.)

    batched_calls = call_count
    call_count = 0

    with patch.object(model.transformer, 'forward', side_effect = counting_forward):
        mixed_serial = [model.sample_one(p, max_length = 20, text_temperature = 0., cache_kv = True) for p in mixed_prompts]

    serial_calls = call_count

    for b_out, s_out in zip(mixed_batched, mixed_serial):
        assert_samples_equal(b_out, s_out)

    # batched lockstep AR decoding shares forward passes across text + all 3 discrete modalities
    assert batched_calls < serial_calls // 3


@pytest.mark.parametrize('cfg_scale', (1.0, 3.0))
def test_prefill_and_extend_equivalence(cfg_scale: float):
    torch.manual_seed(0)

    video_encoder = nn.Conv3d(3, 16, kernel_size = 2, stride = 2)
    obs_encoder = nn.Conv2d(3, 16, kernel_size = 2, stride = 2)

    model = Transfusion(
        num_text_tokens = 32,
        modalities = dict(
            video = Modality(
                dim_latent = 16,
                channel_first = True,
                default_shape = (2, 2, 2),
                encoder = video_encoder
            ),
            obs = Modality(
                dim_latent = 16,
                channel_first = True,
                default_shape = (2, 2),
                encoder = obs_encoder
            ),
            actions = Modality(
                dim_latent = 5,
                default_shape = (8,)
            )
        ),
        transformer = dict(
            dim = 32,
            depth = 2,
            dim_head = 16,
            heads = 2
        )
    )
    model.eval()

    text = tensor([1, 5, 9])
    demo_video = randn(3, 4, 4, 4)
    obs_frame = randn(3, 4, 4)
    init_noise = randn(8, 5)

    # 1. prefill demo video once (with cached unconditional CFG branch)

    demo_ctx = model.prefill([text, ('video', demo_video)], cache_uncond = True)
    assert isinstance(demo_ctx, PrefilledContext)
    assert demo_ctx.seq_len > 0
    assert demo_ctx.num_past_modalities == 1
    assert exists(demo_ctx.uncond_cache)
    assert demo_ctx.num_bytes > 0

    # 2. verify single-stage prefill + forced action chunk matches uncached sample_one

    baseline_direct = model.sample_one(
        [text, ('video', demo_video)],
        max_length = 8,
        force_modality_at_start = ('actions', (8,)),
        init_modality_noise = init_noise,
        modality_steps = 4,
        cfg_scale = cfg_scale,
        cache_kv = True,
        return_without_prompt = True
    )

    prefilled_direct = model.sample_one(
        prefilled = demo_ctx,
        max_length = 8,
        force_modality_at_start = ('actions', (8,)),
        init_modality_noise = init_noise,
        modality_steps = 4,
        cfg_scale = cfg_scale,
        return_without_prompt = True
    )

    assert len(prefilled_direct) == 1
    assert prefilled_direct[0].modality_type == 'actions'
    assert torch.allclose(baseline_direct[0].tensor, prefilled_direct[0].tensor, atol = 1e-4)

    # 3. verify incremental extend_prefill with new observation frame matches full prompt from scratch

    baseline_with_obs = model.sample_one(
        [text, ('video', demo_video), ('obs', obs_frame)],
        max_length = 8,
        force_modality_at_start = ('actions', (8,)),
        init_modality_noise = init_noise,
        modality_steps = 4,
        cfg_scale = cfg_scale,
        cache_kv = True,
        return_without_prompt = True
    )

    extended_out = model.sample_one(
        [('obs', obs_frame)],
        prefilled = demo_ctx,
        max_length = 8,
        force_modality_at_start = ('actions', (8,)),
        init_modality_noise = init_noise,
        modality_steps = 4,
        cfg_scale = cfg_scale,
        return_without_prompt = True
    )

    assert torch.allclose(baseline_with_obs[0].tensor, extended_out[0].tensor, atol = 1e-4)

    # 4. verify demo_ctx is immutable and never re-processes the prefix length on subsequent sampling

    orig_transformer_fwd = model.transformer.forward
    max_q_len = 0

    def spy_forward(x, *args, **kwargs):
        nonlocal max_q_len
        max_q_len = max(max_q_len, x.shape[1])
        return orig_transformer_fwd(x, *args, **kwargs)

    with patch.object(model.transformer, 'forward', side_effect = spy_forward):
        extended_again = model.sample_one(
            [('obs', obs_frame)],
            prefilled = demo_ctx,
            max_length = 8,
            force_modality_at_start = ('actions', (8,)),
            init_modality_noise = init_noise,
            modality_steps = 4,
            cfg_scale = cfg_scale,
            return_without_prompt = True
        )

    assert torch.allclose(extended_out[0].tensor, extended_again[0].tensor, atol = 1e-5)
    # prefix had text + [meta][shape][som] + 8 video tokens + [eom]; incremental query only sees obs + forced framing or action chunk
    assert max_q_len < demo_ctx.seq_len

    # 5. verify broadcasting a single PrefilledContext across a batch of different observations

    obs_frame_2 = randn(3, 4, 4)
    batched = model.sample_many(
        [[('obs', obs_frame)], [('obs', obs_frame_2)]],
        prefilled = demo_ctx,
        max_length = 8,
        force_modality_at_start = ('actions', (8,)),
        init_modality_noise = init_noise,
        modality_steps = 4,
        cfg_scale = cfg_scale,
        return_without_prompt = True
    )

    baseline_2 = model.sample_one(
        [text, ('video', demo_video), ('obs', obs_frame_2)],
        max_length = 8,
        force_modality_at_start = ('actions', (8,)),
        init_modality_noise = init_noise,
        modality_steps = 4,
        cfg_scale = cfg_scale,
        cache_kv = True,
        return_without_prompt = True
    )

    assert torch.allclose(batched[0][0].tensor, baseline_with_obs[0].tensor, atol = 1e-4)
    assert torch.allclose(batched[1][0].tensor, baseline_2[0].tensor, atol = 1e-4)


def test_prefill_text_discrete_and_ema():
    torch.manual_seed(1)

    model = Transfusion(
        num_text_tokens = 16,
        modalities = dict(
            code = Modality(num_tokens = 8, default_shape = (3,), num_dim = 1),
            actions = Modality(dim_latent = 4, default_shape = (4,))
        ),
        transformer = dict(dim = 24, depth = 2, dim_head = 12, heads = 2)
    )
    model.eval()
    ema = model.create_ema()

    prompt = [tensor([1, 2, 3]), ('code', tensor([0, 4, 7]))]
    ctx = ema.prefill(prompt, cache_uncond = True)
    ctx_ext = ema.extend_prefill(ctx, tensor([5, 6]))

    baseline = ema.sample_one(
        [tensor([1, 2, 3]), ('code', tensor([0, 4, 7])), tensor([5, 6])],
        max_length = 6,
        text_temperature = 0.,
        cache_kv = True,
        return_without_prompt = True
    )
    from_prefill = ema.sample_one(
        prefilled = ctx_ext,
        max_length = 6,
        text_temperature = 0.,
        return_without_prompt = True
    )

    assert len(baseline) == len(from_prefill)
    for a, b in zip(baseline, from_prefill):
        assert a.modality_type == b.modality_type
        assert torch.allclose(a.tensor.float(), b.tensor.float(), atol = 1e-4)


@pytest.mark.parametrize('modality_processing', ('auto', 'flat', 'naive'))
def test_welford_normalize_latent_and_pos_emb_norm(modality_processing: str):
    torch.manual_seed(0)

    model = Transfusion(
        num_text_tokens = 16,
        modality_processing = modality_processing,
        modalities = dict(
            obs = Modality(
                dim_latent = 4,
                channel_first = True,
                default_shape = (2, 2),
                num_dim = 2,
                add_pos_emb = True,
                normalize_latent = True,
            ),
            actions = Modality(
                dim_latent = 3,
                channel_first = False,
                default_shape = (8,),
                num_dim = 1,
                add_pos_emb = True,
                normalize_latent = True,
            ),
        ),
        transformer = dict(dim = 32, depth = 2, dim_head = 16, heads = 2),
    )

    # axial pos_emb defaults to unit-L2 RMSNorm (`dim ** -0.5`), and can be toggled / scaled per modality
    pos_emb = model.pos_emb_mlp[1](tensor([32]))
    assert torch.allclose(pos_emb.norm(dim = -1), torch.ones(32), atol = 1e-4)

    unnormed_pos_model = Transfusion(
        num_text_tokens = 16,
        modalities = dict(
            a = Modality(dim_latent = 4, default_shape = (8,), num_dim = 1, add_pos_emb = True, pos_emb_norm = False),
            b = Modality(dim_latent = 4, default_shape = (8,), num_dim = 1, add_pos_emb = True, pos_emb_init_scale = 0.05),
        ),
        transformer = dict(dim = 32, depth = 1, dim_head = 16, heads = 2),
    )
    assert not hasattr(unnormed_pos_model.pos_emb_mlp[0].mlps[0][-1], 'init_scale')
    assert torch.allclose(unnormed_pos_model.pos_emb_mlp[1](tensor([8])).pow(2).mean(dim = -1).sqrt(), torch.full((8,), 0.05), atol = 1e-4)

    ema = model.create_ema(beta = 0.99, update_every = 1)

    # train on strongly shifted / small-variance latents (mean ~ [10, -5, 0.5], std ~ [0.05, 2.0, 0.01])
    mean_act = tensor([10., -5., 0.5])
    std_act = tensor([0.05, 2.0, 0.01])

    for _ in range(4):
        batch = [
            [('obs', randn(4, 2, 2) * 0.1 + 3., 0.), ('actions', randn(8, 3) * std_act + mean_act)]
            for _ in range(3)
        ]
        loss = model(batch)
        loss.backward()
        ema.update()

    act_norm = model.modality_normalizers[1]
    assert isinstance(act_norm, WelfordNormalizer)
    assert act_norm.count.item() > 0
    assert torch.allclose(act_norm.mean.squeeze(0), mean_act, atol = 0.8)

    # EMA buffers are exact copies of running Welford stats, never lerped
    ema_act_norm = ema.ema_model.modality_normalizers[1]
    assert torch.equal(act_norm.count, ema_act_norm.count)
    assert torch.equal(act_norm.mean, ema_act_norm.mean)
    assert torch.equal(act_norm.m2, ema_act_norm.m2)

    # eval sampling denormalizes back to original scale and matches across prefill / cache_kv
    model.eval()
    obs = randn(4, 2, 2) * 0.1 + 3.
    noise = randn(8, 3)

    ctx = model.prefill([('obs', obs)], cache_uncond = True)
    out_prefill = model.sample_one(
        prefilled = ctx,
        force_modality_at_start = ('actions', (8,)),
        max_length = 8,
        modality_steps = 4,
        init_modality_noise = noise,
        cfg_scale = 2.0,
        return_without_prompt = True,
    )[0].tensor

    out_direct_kv = model.sample_one(
        [('obs', obs)],
        force_modality_at_start = ('actions', (8,)),
        max_length = 8,
        modality_steps = 4,
        init_modality_noise = noise,
        cfg_scale = 2.0,
        cache_kv = True,
        return_without_prompt = True,
    )[0].tensor

    out_direct_nokv = model.sample_one(
        [('obs', obs)],
        force_modality_at_start = ('actions', (8,)),
        max_length = 8,
        modality_steps = 4,
        init_modality_noise = noise,
        cfg_scale = 2.0,
        cache_kv = False,
        return_without_prompt = True,
    )[0].tensor

    assert torch.allclose(out_prefill, out_direct_kv, atol = 1e-4)
    assert torch.allclose(out_prefill, out_direct_nokv, atol = 1e-4)

    # denormalized action channel 0 should sit near mean ~ 10.0, not ~ 0.0
    assert abs(out_prefill[:, 0].mean().item() - 10.0) < 1.0

    # custom WelfordNormalizer(scale = 2.0) is identity before first update, then scales to std ~ 2.0 and round-trips cleanly
    scaled_norm = WelfordNormalizer(data_shape = (3,), dim = -1, scale = 2.0)
    raw = randn(64, 3) * std_act + mean_act
    assert torch.allclose(scaled_norm.normalize(raw), raw)
    assert torch.allclose(scaled_norm.denormalize(raw), raw)
    normed = scaled_norm(raw)
    assert torch.allclose(normed.std(dim = 0), torch.full((3,), 2.0), atol = 0.2)
    assert torch.allclose(scaled_norm.denormalize(normed), raw, atol = 1e-4)

    # min_std floors near-constant channels without breaking identity-before-update or round-trip
    floored_norm = WelfordNormalizer(data_shape = (2,), dim = -1, min_std = 0.1)
    const_and_var = torch.stack((torch.zeros(32), randn(32)), dim = -1)
    normed_fv = floored_norm(const_and_var)
    assert floored_norm.std.squeeze(0)[0].item() >= 0.1 - 1e-6
    assert torch.allclose(floored_norm.denormalize(normed_fv), const_and_var, atol = 1e-4)

    # forward_modality + generate_modality_only also normalize & denormalize cleanly
    mod_loss = model.forward_modality(randn(2, 8, 3) * std_act + mean_act, modality_type = 'actions')
    assert mod_loss.ndim == 0
    gen = model.generate_modality_only(batch_size = 2, modality_type = 'actions', modality_steps = 4)
    assert gen.shape == (2, 8, 3)
    assert abs(gen[..., 0].mean().item() - 10.0) < 1.0


@pytest.mark.parametrize('modality_processing', ('auto', 'flat', 'naive'))
@pytest.mark.parametrize('block_causal', (False, True))
def test_per_modality_time_dist(modality_processing: str, block_causal: bool):
    torch.manual_seed(0)

    const_time_fn = lambda shape, device: torch.full(shape, 0.25, device = device)

    model = Transfusion(
        num_text_tokens = 16,
        modality_processing = modality_processing,
        block_causal = block_causal,
        modalities = dict(
            ctx = Modality(dim_latent = 4, default_shape = (3,), num_dim = 1),
            const_mod = Modality(dim_latent = 4, default_shape = (3,), num_dim = 1, time_dist = const_time_fn),
            beta_mod = Modality(dim_latent = 4, default_shape = (3,), num_dim = 1, time_dist = torch.distributions.Beta(0.7, 2.0)),
        ),
        transformer = dict(dim = 24, depth = 2, dim_head = 12, heads = 2),
    )

    # 1. withheld prompt modality stays clean (t = 1.), active modality draws from its own time_dist
    batch = [
        [('ctx', randn(3, 4), 0.), ('const_mod', randn(3, 4))]
        for _ in range(8)
    ]
    loss, times = model(batch, return_times = True)
    loss.backward()

    assert torch.allclose(times[:, 0], torch.ones(8))
    assert torch.allclose(times[:, 1], torch.full((8,), 0.25))

    # 2. Beta(0.7, 2.0) distribution has expected mean 0.7 / 2.7 ~= 0.259 (well below uniform 0.5)
    beta_samples = []
    for _ in range(16):
        b_beta = [[('ctx', randn(3, 4), 0.), ('beta_mod', randn(3, 4))] for _ in range(16)]
        _, t_beta = model(b_beta, return_times = True)
        assert torch.allclose(t_beta[:, 0], torch.ones(16))
        beta_samples.append(t_beta[:, 1])

    all_beta = torch.cat(beta_samples)
    assert (all_beta > 0.).all() and (all_beta < 1.).all()
    assert abs(all_beta.mean().item() - (0.7 / 2.7)) < 0.05

    # 3. explicit times= or num_modalities_to_times_fn= always overrides per-modality time_dist
    override = torch.full((8, 2), 0.77)
    _, t_override = model(batch, times = override, return_times = True)
    assert torch.allclose(t_override, override)

    _, t_fn_override = model(
        batch,
        num_modalities_to_times_fn = lambda n: torch.full((n.shape[0], int(n.amax().item())), 0.63, device = n.device),
        return_times = True,
    )
    assert torch.allclose(t_fn_override, torch.full((8, 2), 0.63))

    # 4. forward_modality respects per-modality time_dist
    _, fm_times = model.forward_modality(randn(6, 3, 4), modality_type = 'const_mod', return_times = True)
    assert torch.allclose(fm_times, torch.full((6,), 0.25))

    # 5. varying modality orders & counts in the same batch hit every modality's own time_dist
    mixed_batch = [
        [('ctx', randn(3, 4), 0.), ('const_mod', randn(3, 4))],
        [('ctx', randn(3, 4), 0.), ('ctx', randn(3, 4), 0.), ('const_mod', randn(3, 4))],
    ]
    _, t_mixed = model(mixed_batch, return_times = True)
    assert torch.allclose(t_mixed[0, 0], tensor(1.))
    assert torch.allclose(t_mixed[0, 1], tensor(0.25))
    assert torch.allclose(t_mixed[1, :2], torch.ones(2))
    assert torch.allclose(t_mixed[1, 2], tensor(0.25))


@pytest.mark.parametrize('modality_processing', ('auto', 'flat', 'naive'))
@pytest.mark.parametrize('channel_first', (False, True))
def test_per_modality_noise_dist(modality_processing: str, channel_first: bool):
    torch.manual_seed(0)

    calls = {'train': 0, 'sample': 0}

    def constant_noise(shape, device, dtype):
        calls['train'] += 1
        return torch.full(shape, 0.3, device = device, dtype = dtype)

    mvn = torch.distributions.MultivariateNormal(torch.zeros(4), torch.eye(4) * 0.04)

    model = Transfusion(
        num_text_tokens = 16,
        modality_processing = modality_processing,
        modalities = dict(
            const_n = Modality(
                dim_latent = 4,
                channel_first = channel_first,
                default_shape = (2, 2) if channel_first else (4,),
                num_dim = 2 if channel_first else 1,
                noise_dist = constant_noise,
            ),
            mvn_n = Modality(
                dim_latent = 4,
                channel_first = channel_first,
                default_shape = (2, 2) if channel_first else (4,),
                num_dim = 2 if channel_first else 1,
                noise_dist = mvn,
            ),
        ),
        transformer = dict(dim = 24, depth = 2, dim_head = 12, heads = 2),
    )

    make_x = lambda: randn(4, 2, 2) if channel_first else randn(4, 4)
    batch = [
        [('const_n', make_x()), ('mvn_n', make_x())]
        for _ in range(3)
    ]

    # training forward (standard + block_causal + forward_modality) uses per-modality noise_dist
    loss = model(batch, times = torch.full((3, 2), 0.5))
    loss.backward()
    assert calls['train'] > 0

    loss_bc = model(batch, block_causal = True)
    loss_bc.backward()

    loss_fm = model.forward_modality(torch.stack([make_x(), make_x()]), modality_type = 'mvn_n')
    loss_fm.backward()

    # EMA copy preserves custom time_dist / noise_dist cleanly
    ema = model.create_ema()
    ema.update()

    # verify sampling (sample_one, sample_many, generate_modality_only) draws initial noise from noise_dist
    model.eval()
    prev_calls = calls['train']
    shape_req = (2, 2) if channel_first else (4,)

    out_one = model.sample_one(
        force_modality_at_start = ('const_n', shape_req),
        max_length = 4,
        modality_steps = 3,
        return_without_prompt = True,
    )
    assert len(out_one) == 1
    assert calls['train'] == prev_calls + 1

    out_many = model.sample_many(
        [None, None],
        force_modality_at_start = ('const_n', shape_req),
        max_length = 4,
        modality_steps = 3,
        return_without_prompt = True,
    )
    assert len(out_many) == 2
    assert calls['train'] == prev_calls + 3

    gen_only = model.generate_modality_only(batch_size = 2, modality_type = 'mvn_n', modality_steps = 3)
    assert gen_only.shape == ((2, 4, 2, 2) if channel_first else (2, 4, 4))

    # deterministic noise_dist produces exact repeatable flow outputs across strategies
    t_fixed = torch.full((2, 1), 0.4)
    x_fixed = [[('const_n', make_x())], [('const_n', make_x())]]
    with torch.no_grad():
        l1 = model(x_fixed, times = t_fixed)
        l2 = model(x_fixed, times = t_fixed)
    assert torch.allclose(l1, l2, atol = 1e-6)
