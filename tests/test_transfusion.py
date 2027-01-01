import math
import pytest
param = pytest.mark.parametrize
from beartype.roar import BeartypeCallHintParamViolation

from functools import partial
from copy import deepcopy
from unittest.mock import patch

import torch
from torch import nn, randint, randn, tensor, cuda, allclose, equal, isfinite, zeros_like, no_grad, manual_seed, autograd

import einx
from einops import rearrange, repeat, einsum
from torch_einops_utils import repeat_interleave_to_match

import torch._dynamo
torch._dynamo.config.suppress_errors = True

cuda_available = cuda.is_available()

from transfusion_pytorch.transfusion import (
    Transfusion,
    AttentionResidual,
    Modality,
    LogitNormal,
    logit_normal_time_dist,
    Chunk,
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
from transfusion_pytorch import (
    Transformer,
    ExpertRoute,
    build_expert_route,
    LayerIntermediates,
    stack_intermediates,
    cat_intermediates,
    to_shapes,
)
from transfusion_pytorch.welford_normalizer import welford_combine
from transfusion_pytorch.attn_rules import (
    ROLE_PAD,
    ROLE_CAUSAL,
    ROLE_BIDIR,
    ROLE_SUFFIX_FRAME,
    ROLE_NOISY,
    ChunkMeta,
    ChunkAttnSpec,
    chunk_attn_mask_mod,
    build_sample_chunk_attn,
    build_chunk_dense_attn_mask,
)
import transfusion_pytorch.transfusion as tf_mod
import transfusion_pytorch.modality_processing as mp
from transfusion_pytorch.modality_processing import (
    ModalityItem,
    sample_context_times,
    add_temp_batch_dim,
    clean_to_flow,
)
from transfusion_pytorch.triton_transfusion_attention import (
    triton_transfusion_attention,
    TransfusionAttnPlan,
    is_triton_transfusion_available,
)
from transfusion_pytorch.mps_transfusion_attention import (
    mps_transfusion_attention,
    is_mps_transfusion_available,
    MASK_BLOCK_CAUSAL,
    MASK_CHUNK,
)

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
    torch.manual_seed(0)
    model = make_sampling_model()

    img = randn(4, 8)

    outs = model.sample_many([(0, img), (0, img)], max_length = 10, text_temperature = 0., cfg_scale = 1.)

    assert len(outs) == 2

    for sample in outs:
        assert len(sample) >= 3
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
        assert isinstance(sample[3], tuple)
        assert sample[3][0] == 1
        assert sample[3][1].shape == (32, 8) # same forced action shape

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
        embed_slice = get_pf[mtype][-1](emb_noisy, need_splice = False)
        pred = add_temp_batch_dim(model.get_modality_info(mtype).model_to_latent)(embed_slice)
        pred_flow = clean_to_flow(pred, noised_m, tensor(t_val), model.eps) if model.model_output_clean else pred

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
        return [*history, (mtype, clean_m)], pred_flow, cache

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


# interspersed learned token blocks & modality / chunk attention rules

def _is_zero_grad(g):
    return g is None or g.abs().max() == 0.


@pytest.mark.parametrize('block_causal', (True, False))
def test_interspersed_learned_tokens_value_q_parity(block_causal: bool):
    torch.manual_seed(0)

    model = Transfusion(
        num_text_tokens = 16,
        modalities = dict(
            obs = Modality(dim_latent = 8, default_shape = (2, 2)),
            joint = Modality(dim_latent = 6, default_shape = (1,)),
            actions = Modality(dim_latent = 4, default_shape = (3,)),
            v = Modality(num_learned_tokens = 1, attend_to = ('text', 'obs', 'joint'), head = nn.Linear(32, 11)),
            q = Modality(num_learned_tokens = 1, attend_to = ('text', 'obs', 'joint', 'actions'), head = nn.Linear(32, 11)),
        ),
        block_causal = block_causal,
        prob_uncond = 0.,
        transformer = dict(dim = 32, depth = 2, dim_head = 8, heads = 4),
    )
    model.eval()

    text = tensor([1, 4, 7])
    obs, joint = randn(2, 2, 8), randn(1, 6)
    actions, other_actions, longer_actions = randn(3, 4), randn(3, 4), randn(5, 4)

    # 1. branch-invariant V and Q regardless of ordering, presence, or action length

    with torch.no_grad():
        v_only = model.forward_learned_tokens([[text, ('obs', obs), ('joint', joint), 'v']])
        q_only = model.forward_learned_tokens([[text, ('obs', obs), ('joint', joint), ('actions', actions), 'q']])
        vq_mid = model.forward_learned_tokens([[text, ('obs', obs), ('joint', joint), 'v', ('actions', actions), 'q']])
        vq_end = model.forward_learned_tokens([[text, ('obs', obs), ('joint', joint), ('actions', actions), 'v', 'q']])
        vq_alt = model.forward_learned_tokens([[text, ('obs', obs), ('joint', joint), ('actions', other_actions), 'v', 'q']])
        vq_lng = model.forward_learned_tokens([[text, ('obs', obs), ('joint', joint), ('actions', longer_actions), 'v', 'q']])

        assert v_only['v'][0].shape == (1, 1, 11) and v_only['q'][0].shape == (0, 1, 11)
        assert q_only['v'][0].shape == (0, 1, 11) and q_only['q'][0].shape == (1, 1, 11)

        for out in (vq_mid, vq_end, vq_alt, vq_lng):
            assert torch.allclose(v_only['v'][0], out['v'][0], atol = 1e-5)

        assert torch.allclose(q_only['q'][0], vq_mid['q'][0], atol = 1e-5)
        assert torch.allclose(q_only['q'][0], vq_end['q'][0], atol = 1e-5)
        assert not torch.allclose(vq_end['q'][0], vq_alt['q'][0], atol = 1e-4)

        # 2. cached-prefix parity (prefill + forward_learned_tokens == full uncached forward_learned_tokens)

        ctx = model.prefill([text, ('obs', obs), ('joint', joint)])
        v_cached = model.forward_learned_tokens(['v'], prefilled = ctx)
        q_cached = model.forward_learned_tokens([('actions', actions), 'q'], prefilled = ctx)
        q_batched = model.forward_learned_tokens([[('actions', actions), 'q'], [('actions', other_actions), 'q']], prefilled = ctx)

        assert torch.allclose(v_cached['v'][0], v_only['v'][0], atol = 1e-5)
        assert torch.allclose(q_cached['q'][0], q_only['q'][0], atol = 1e-5)
        assert torch.allclose(q_batched['q'][0], vq_end['q'][0], atol = 1e-5)
        assert torch.allclose(q_batched['q'][1], vq_alt['q'][0], atol = 1e-5)

        # 3. training loss invariance: interspersing V and Q does not alter text or flow loss

        times = tensor([[0.25, 0.5, 0.75]])
        with patch('torch.randn_like', side_effect = torch.zeros_like):
            base_loss, base_bd = model([[text, ('obs', obs), ('joint', joint), ('actions', actions)]], times = times, return_breakdown = True)
            vq_loss, vq_bd, vq_emb = model([[text, ('obs', obs), ('joint', joint), 'v', ('actions', actions), 'q']], times = times, return_breakdown = True, return_learned_tokens = True)

        assert torch.allclose(base_loss, vq_loss, atol = 1e-5)
        assert torch.allclose(base_bd.text, vq_bd.text, atol = 1e-5)
        for fa, fb in zip(base_bd.flow, vq_bd.flow):
            assert torch.allclose(fa, fb, atol = 1e-5)

        if block_causal:
            assert torch.allclose(vq_emb['v'][0], v_only['v'][0], atol = 1e-5)
            assert torch.allclose(vq_emb['q'][0], q_only['q'][0], atol = 1e-5)

    # 4. strict one-way gradient isolation + differentiable cached-prefix QGF

    model.train()
    obs_r, joint_r, act_r = (t.clone().requires_grad_() for t in (obs, joint, actions))
    v_param = model.learned_tokens[model.get_learned_token_info('v').slot]
    q_param = model.learned_tokens[model.get_learned_token_info('q').slot]

    loss, tok_out = model([[text, ('obs', obs_r), ('joint', joint_r), 'v', ('actions', act_r), 'q']], return_learned_tokens = True)
    assert all(_is_zero_grad(g) for g in torch.autograd.grad(loss, (v_param, q_param), allow_unused = True, retain_graph = True))

    vg = torch.autograd.grad(tok_out['v'][0].square().sum(), (obs_r, joint_r, act_r, v_param, q_param), allow_unused = True, retain_graph = True)
    assert vg[0].abs().sum() > 0. and vg[1].abs().sum() > 0. and _is_zero_grad(vg[2]) and vg[3].abs().sum() > 0. and _is_zero_grad(vg[4])

    qg = torch.autograd.grad(tok_out['q'][0].square().sum(), (obs_r, joint_r, act_r, v_param, q_param), allow_unused = True)
    assert qg[0].abs().sum() > 0. and qg[1].abs().sum() > 0. and qg[2].abs().sum() > 0. and _is_zero_grad(qg[3]) and qg[4].abs().sum() > 0.

    model.eval()
    clean_a = actions.clone().detach().requires_grad_(True)
    q_eval = model.forward_learned_tokens([('actions', clean_a), 'q'], prefilled = model.prefill([text, ('obs', obs), ('joint', joint)]))
    grad_a, = torch.autograd.grad(q_eval['q'][0].sum(), clean_a)
    assert grad_a.shape == clean_a.shape and grad_a.abs().sum() > 0.


@pytest.mark.parametrize('block_causal', (True, False))
def test_learned_tokens_multi_step_ragged_and_strategies(block_causal: bool):
    torch.manual_seed(7)

    model = Transfusion(
        num_text_tokens = 12,
        modalities = dict(
            obs = Modality(dim_latent = 6, default_shape = (2,)),
            actions = Modality(dim_latent = 4, default_shape = (2,)),
            v = Modality(num_learned_tokens = 4, head = nn.Linear(24, 5)),
            q = Modality(num_learned_tokens = 1, head = nn.Linear(24, 3)),
        ),
        block_causal = block_causal,
        prob_uncond = 0.,
        transformer = dict(dim = 24, depth = 2, dim_head = 12, heads = 2),
    )
    model.eval()

    o0, a0, o1, a1, o2 = randn(2, 6), randn(2, 4), randn(2, 6), randn(2, 4), randn(2, 6)
    batch = [
        [tensor([1, 2]), ('obs', o0), 'v', ('actions', a0), 'q', ('obs', o1), 'v', ('actions', a1), 'q'],
        [tensor([3]), ('obs', o2), ('v',)],
    ]
    times = tensor([[0.2, 0.4, 0.6, 0.8], [0.5, 0., 0., 0.]])

    with patch('torch.randn_like', side_effect = torch.zeros_like):
        model.modality_processing = 'naive'
        ref_loss, ref_toks = model(batch, times = times, return_learned_tokens = True)
        assert ref_toks['v'][0].shape == (2, 4, 5) and ref_toks['v'][1].shape == (1, 4, 5)
        assert ref_toks['q'][0].shape == (2, 1, 3) and ref_toks['q'][1].shape == (0, 1, 3)
        assert torch.cat(ref_toks['q'], dim = 0).shape == (2, 1, 3)

        for strategy in ('grouped', 'flat', 'hybrid', 'auto'):
            model.modality_processing = strategy
            loss, tok_out = model(batch, times = times, return_learned_tokens = True)
            assert torch.allclose(loss, ref_loss, atol = 1e-5)
            for k in ('v', 'q'):
                for b in range(2):
                    assert torch.allclose(tok_out[k][b], ref_toks[k][b], atol = 1e-5)

    # multi-step positional causality: v0 -> o0; q0 -> o0,a0; v1 -> o0,a0,o1
    o0_r, a0_r, o1_r, a1_r = (t.clone().requires_grad_() for t in (o0, a0, o1, a1))
    out = model.forward_learned_tokens([[tensor([1, 2]), ('obs', o0_r), 'v', ('actions', a0_r), 'q', ('obs', o1_r), 'v', ('actions', a1_r), 'q']])

    v0_g = torch.autograd.grad(out['v'][0][0].square().sum(), (o0_r, a0_r, o1_r, a1_r), allow_unused = True, retain_graph = True)
    q0_g = torch.autograd.grad(out['q'][0][0].square().sum(), (o0_r, a0_r, o1_r, a1_r), allow_unused = True, retain_graph = True)
    v1_g = torch.autograd.grad(out['v'][0][1].square().sum(), (o0_r, a0_r, o1_r, a1_r), allow_unused = True)

    assert v0_g[0].abs().sum() > 0. and all(_is_zero_grad(g) for g in v0_g[1:])
    assert q0_g[0].abs().sum() > 0. and q0_g[1].abs().sum() > 0. and all(_is_zero_grad(g) for g in q0_g[2:])
    assert v1_g[0].abs().sum() > 0. and v1_g[1].abs().sum() > 0. and v1_g[2].abs().sum() > 0. and _is_zero_grad(v1_g[3])


def test_chunk_and_modality_attn_control():
    torch.manual_seed(11)

    make_model = lambda depth: Transfusion(
        num_text_tokens = 12,
        modalities = dict(
            obs = Modality(dim_latent = 6, default_shape = (2,)),
            actions = Modality(dim_latent = 4, default_shape = (2,)),
            probe = Modality(num_learned_tokens = 1),
        ),
        prob_uncond = 0.,
        transformer = dict(dim = 24, depth = depth, dim_head = 12, heads = 2),
    ).eval()

    model_1l, model = make_model(1), make_model(2)
    text = tensor([1, 2, 3])
    o0, o1, a0 = randn(2, 6).requires_grad_(), randn(2, 6).requires_grad_(), randn(2, 4).requires_grad_()

    # 1. per-chunk indices, slices, bool mask, and ignore_chunks (1-layer for exact direct-edge check)

    probe_seq = model_1l.forward_learned_tokens([[
        text, ('obs', o0), ('obs', o1), ('actions', a0),
        Chunk('probe', attend_chunks = [1]),
        Chunk('probe', attend_chunks = slice(1, 3)),
        Chunk('probe', attend_chunks = [False, False, True, True, False, False, False, False]),
        Chunk('probe', ignore_chunks = [1, 3]),
    ]])['probe'][0]

    for idx, expected in enumerate(((True, False, False), (True, True, False), (False, True, True), (False, True, False))):
        grads = torch.autograd.grad(probe_seq[idx].square().sum(), (o0, o1, a0), allow_unused = True, retain_graph = idx < 3)
        for g, want in zip(grads, expected):
            assert (g.abs().sum() > 0.) if want else _is_zero_grad(g)

    # 2. tag-based selection across prefill + parallel isolated Best-of-N candidate branches

    o0_t, o1_t, a0_t = randn(2, 6), randn(2, 6), randn(2, 4)
    out_full = model.forward_learned_tokens([[
        Chunk(text, tag = 'prompt'), Chunk(('obs', o0_t), tag = 'state'), Chunk(('obs', o1_t), tag = 'distractor'), Chunk(('actions', a0_t), tag = 'act'),
        Chunk('probe', attend_chunks = ('prompt', 'state')),
        Chunk('probe', attend_chunks = ('missing_tag', 'state')),
    ]])
    ctx = model.prefill([Chunk(text, tag = 'prompt'), Chunk(('obs', o0_t), tag = 'state'), Chunk(('obs', o1_t), tag = 'distractor')])
    out_cached = model.forward_learned_tokens([[
        Chunk(('actions', a0_t), tag = 'act'),
        Chunk('probe', attend_chunks = ('prompt', 'state')),
        Chunk('probe', attend_chunks = ('missing_tag', 'state')),
    ]], prefilled = ctx)
    assert torch.allclose(out_full['probe'][0], out_cached['probe'][0], atol = 1e-5)

    c1, c2 = randn(2, 4).requires_grad_(), randn(2, 4).requires_grad_()
    out_br = model.forward_learned_tokens([[
        Chunk(('obs', o0_t), tag = 'trunk'),
        Chunk(('actions', c1), tag = 'b1'), Chunk('probe', attend_chunks = ('trunk', 'b1')),
        Chunk(('actions', c2), tag = 'b2', ignore_chunks = ('b1',)), Chunk('probe', attend_chunks = ('trunk', 'b2')),
    ]])
    g1 = torch.autograd.grad(out_br['probe'][0][0].square().sum(), (c1, c2), allow_unused = True, retain_graph = True)
    g2 = torch.autograd.grad(out_br['probe'][0][1].square().sum(), (c1, c2), allow_unused = True)
    assert g1[0].abs().sum() > 0. and _is_zero_grad(g1[1])
    assert _is_zero_grad(g2[0]) and g2[1].abs().sum() > 0.

    # 3. explicit full (U, U) chunk_attn_mask + custom token block embed + non-mutating runtime attn_rules

    custom_emb = randn(1, 24).requires_grad_()
    obs_x, act_x = randn(2, 6).requires_grad_(), randn(2, 4).requires_grad_()
    iso_mask = tensor([[True, False, False], [False, True, False], [False, True, True]], dtype = torch.bool)
    out_iso = model.forward_learned_tokens([[('obs', obs_x), ('actions', act_x), ('probe', custom_emb)]], chunk_attn_mask = rearrange(iso_mask, 'i j -> 1 i j'))
    gm = torch.autograd.grad(out_iso['probe'][0].square().sum(), (obs_x, act_x, custom_emb), allow_unused = True)
    assert _is_zero_grad(gm[0]) and gm[1].abs().sum() > 0. and gm[2].abs().sum() > 0.

    rules_before = model.attn_rules.clone()
    out_ov = model.forward_learned_tokens([[('obs', obs_x), ('actions', act_x), 'probe']], attn_rules = {('probe', 'actions'): False})
    go = torch.autograd.grad(out_ov['probe'][0].square().sum(), (obs_x, act_x), allow_unused = True)
    assert go[0].abs().sum() > 0. and _is_zero_grad(go[1]) and torch.equal(model.attn_rules, rules_before)


def test_modality_attn_rules_sampling_and_edge_cases():
    torch.manual_seed(21)

    # 1. bidirectional multi-cam obs + FAST ignored by everyone + sampling/prefill parity

    model = Transfusion(
        num_text_tokens = 10,
        modalities = dict(
            obs = Modality(dim_latent = 6, default_shape = (2,), self_attn = 'full'),
            fast = Modality(num_tokens = 8, default_shape = (3,), num_dim = 1),
            actions = Modality(dim_latent = 4, default_shape = (2,), ignore = ('fast',)),
        ),
        attn_rules = {('*', 'fast'): False},
        prob_uncond = 0.,
        transformer = dict(dim = 24, depth = 2, dim_head = 12, heads = 2),
    ).eval()

    cam0, cam1 = randn(2, 6).requires_grad_(), randn(2, 6).requires_grad_()
    embed, _ = model([[('obs', cam0), ('obs', cam1)]], times = tensor([[1., 1.]]), return_loss = False, return_embed = True)
    g01, = torch.autograd.grad(embed[:, :2].square().sum(), cam1, retain_graph = True)
    g10, = torch.autograd.grad(embed[:, 2:].square().sum(), cam0)
    assert g01.abs().sum() > 0. and g10.abs().sum() > 0.

    fast_a, fast_b, act, init_noise = tensor([1, 2, 3]), tensor([7, 6, 5]), randn(2, 4), randn(2, 4)
    for bc in (True, False):
        with patch('torch.randn_like', side_effect = torch.zeros_like):
            _, bd_a = model([[tensor([1, 2]), ('obs', cam0.detach()), ('fast', fast_a), ('actions', act)]], times = tensor([[0.4, 0.7]]), block_causal = bc, return_breakdown = True)
            _, bd_b = model([[tensor([1, 2]), ('obs', cam0.detach()), ('fast', fast_b), ('actions', act)]], times = tensor([[0.4, 0.7]]), block_causal = bc, return_breakdown = True)
        assert torch.allclose(bd_a.flow[1], bd_b.flow[1], atol = 1e-5)

    prompt_a = [tensor([1, 2]), ('obs', cam0.detach()), ('fast', fast_a)]
    prompt_b = [tensor([1, 2]), ('obs', cam0.detach()), ('fast', fast_b)]
    skw = dict(max_length = 4, force_modality_at_start = ('actions', (2,)), init_modality_noise = init_noise, modality_steps = 3, cfg_scale = 1., return_without_prompt = True)

    uncached_a = model.sample_one(prompt_a, cache_kv = False, **skw)[0].tensor
    cached_a = model.sample_one(prompt_a, cache_kv = True, **skw)[0].tensor
    batched_a = model.sample_many([prompt_a, prompt_b], **skw)[0][0].tensor
    pref_a = model.sample_one(prefilled = model.prefill(prompt_a), **skw)[0].tensor
    pref_b = model.sample_one(prefilled = model.prefill(prompt_b), **skw)[0].tensor

    assert torch.allclose(uncached_a, cached_a, atol = 1e-4)
    assert torch.allclose(uncached_a, batched_a, atol = 1e-4)
    assert torch.allclose(pref_a, pref_b, atol = 1e-5)

    # 2. attendable learned token blocks, text-only + learned tokens, EMA, SelfMaskedRepTraining, excluded spans, and mask_mod parity

    text_blocks = Transfusion(
        num_text_tokens = 12,
        modalities = dict(summary = Modality(num_learned_tokens = 4, attended_by = 'all'), probe = Modality(num_learned_tokens = 1)),
        prob_uncond = 0.,
        transformer = dict(dim = 24, depth = 2, dim_head = 12, heads = 2),
    )
    loss, tok_out = text_blocks([[tensor([1, 2]), 'summary', tensor([3, 4, 5]), 'probe']], return_learned_tokens = True)
    g_sum, g_probe = torch.autograd.grad(
        loss,
        (text_blocks.learned_tokens[text_blocks.get_learned_token_info('summary').slot], text_blocks.learned_tokens[text_blocks.get_learned_token_info('probe').slot]),
        allow_unused = True,
    )
    assert g_sum is not None and g_sum.abs().sum() > 0. and _is_zero_grad(g_probe)
    assert text_blocks.create_ema(update_every = 1).forward_learned_tokens([['probe']], prepend_sos = False)['probe'][0].shape == (1, 1, 24)

    vq = Transfusion(
        num_text_tokens = 12,
        modalities = dict(obs = Modality(dim_latent = 4, default_shape = (2,)), v = Modality(num_learned_tokens = 1)),
        block_causal = True,
        transformer = dict(dim = 24, depth = 2, dim_head = 12, heads = 2),
    )
    batch_ex = [[tensor([1, 2]), ('obs', randn(2, 4), False), ('obs', randn(2, 4)), 'v']]
    vc_loss, tok_vc = vq(batch_ex, velocity_consistency_ema_model = vq.create_ema(update_every = 1), return_learned_tokens = True)
    vc_loss.backward()
    assert torch.isfinite(vc_loss) and tok_vc['v'][0].shape == (1, 1, 24)

    ssl_loss, _ = SelfMaskedRepTraining(vq)(batch_ex)
    ssl_loss.backward()
    assert torch.isfinite(ssl_loss)

    # Flex mask_mod bitwise == dense mask builder (including q_offset)
    tok_cid = tensor([[0, 1, 1, 1, 2, 1, 3, -1]])
    tok_role = tensor([[ROLE_CAUSAL, ROLE_CAUSAL, ROLE_BIDIR, ROLE_SUFFIX_FRAME, ROLE_CAUSAL, ROLE_NOISY, ROLE_BIDIR, ROLE_PAD]])
    c_attn = tensor([[[True, False, False, False], [True, True, False, False], [True, True, True, False], [True, False, False, True]]])
    dense = build_chunk_dense_attn_mask(tok_cid, tok_role, c_attn)
    idx = torch.arange(8)
    flex_grid = chunk_attn_mask_mod(tok_cid, tok_role, c_attn)(rearrange(torch.arange(1), 'b -> b 1 1'), 0, rearrange(idx, 'i -> 1 i 1'), rearrange(idx, 'j -> 1 1 j'))
    assert torch.equal(dense, flex_grid)
    assert torch.equal(build_chunk_dense_attn_mask(tok_cid, tok_role, c_attn, q_offset = 4), dense[:, 4:, :])

    # 3. validation guards
    with pytest.raises(AssertionError, match = 'exactly one'):
        Modality(dim_latent = 8, num_learned_tokens = 1)
    with pytest.raises(AssertionError, match = 'reserved'):
        Transfusion(num_text_tokens = 10, modalities = dict(text = Modality(num_learned_tokens = 1)), transformer = dict(dim = 16, depth = 1))
    with pytest.raises(AssertionError, match = 'not a registered learned token block'):
        vq([['nonexistent_block']])
    with pytest.raises(AssertionError, match = 'unknown modality'):
        Transfusion(num_text_tokens = 10, modalities = dict(v = Modality(num_learned_tokens = 1, attend_to = ('missing',))), transformer = dict(dim = 16, depth = 1))
    with pytest.raises(AssertionError, match = 'chunk_attn_mask'):
        vq.forward_learned_tokens([[tensor([1, 2]), 'v']], chunk_attn_mask = [torch.ones((3, 3), dtype = torch.bool)])
    with pytest.raises(AssertionError, match = 'cannot force a learned token block'):
        vq.prefill([tensor([1, 2])], force_modality_at_start = 'v')


def eval_learned(model, seq, key, **kwargs):
    (out,) = model.forward_learned_tokens(seq, **kwargs).get(key)
    return out

def learned_param(model, key):
    slot = model.get_learned_token_info(key).slot
    return next(p for idx, p in enumerate(model.learned_tokens) if idx == slot)


@param('block_causal', (True, False))
def test_learned_tokens_positional_width(block_causal: bool):
    manual_seed(7)

    model = Transfusion(
        num_text_tokens = 16,
        modalities = dict(
            obs = Modality(dim_latent = 6, default_shape = (2,)),
            actions = Modality(dim_latent = 4, default_shape = (2,)),
            v = Modality(num_learned_tokens = 1, attend_to = ('text', 'obs')),
            q = Modality(num_learned_tokens = 1, attend_to = ('text', 'obs', 'actions')),
            cls_w1 = Modality(num_learned_tokens = 1, pos_width = 1),
            cls_4_w1 = Modality(num_learned_tokens = 4, pos_width = 1),
            cls_4_w4 = Modality(num_learned_tokens = 4, pos_width = 4),
            cls_full_w2 = Modality(num_learned_tokens = 2, pos_width = 2, cross_attn = 'full'),
            summary_z = Modality(num_learned_tokens = 2, attended_by = 'all'),
            summary_w = Modality(num_learned_tokens = 2, attended_by = 'all', pos_width = 2),
        ),
        block_causal = block_causal,
        prob_uncond = 0.,
        transformer = dict(dim = 24, depth = 2, dim_head = 12, heads = 2),
    ).eval()

    text_a = tensor((1, 2, 3))
    text_b = tensor((4, 5))
    obs, act = randn(2, 6), randn(2, 4)

    with no_grad():
        # default pos_width = 0 sponges leave downstream positions & sibling tokens unchanged

        q_with_v = eval_learned(model, [text_a, ('obs', obs), 'v', ('actions', act), 'q'], 'q')
        q_no_v = eval_learned(model, [text_a, ('obs', obs), ('actions', act), 'q'], 'q')
        ctx_base = model.prefill([text_a, ('obs', obs)])
        q_cached = eval_learned(model, [('actions', act), 'q'], 'q', prefilled = ctx_base)

        assert allclose(q_with_v, q_no_v, atol = 1e-5)
        assert allclose(q_with_v, q_cached, atol = 1e-5)

        # explicit pos_width advances tokens_seen & downstream rotary positions (0 extra KV slots for sponges)

        base_head, base_tail = ctx_base.cache_rot_pos.split((4, ctx_base.seq_len - 4))

        for tok, delta_width, delta_seq in (
            ('v', 0, 0),
            ('cls_w1', 1, 0),
            ('cls_4_w1', 1, 0),
            ('cls_4_w4', 4, 0),
            ('summary_z', 0, 2),
            ('summary_w', 2, 2),
        ):
            ctx = model.prefill([text_a, tok, ('obs', obs)])
            assert ctx.tokens_seen == ctx_base.tokens_seen + delta_width
            assert ctx.seq_len == ctx_base.seq_len + delta_seq

            if delta_seq == 0:
                head, tail = ctx.cache_rot_pos.split((4, ctx.seq_len - 4))
                assert equal(head, base_head)
                assert equal(tail, base_tail + delta_width)

        ctx_override = model.prefill([text_a, Chunk('v', pos_width = 1), ('obs', obs)])
        assert ctx_override.tokens_seen == ctx_base.tokens_seen + 1
        assert equal(model.prefill(['cls_full_w2', text_a]).cache_rot_pos, tensor((0, 3, 4, 5)))

        # extend_prefill & strip_forced_prefix preserve trailing wide sponge offset

        ctx_a = model.prefill([text_a])
        ctx_ext = model.extend_prefill(ctx_a, ['cls_4_w4'])
        assert ctx_ext.seq_len == ctx_a.seq_len
        assert ctx_ext.tokens_seen == ctx_a.tokens_seen + 4

        ctx_forced = model.prefill([text_a, 'cls_w1'], force_modality_at_start = ('obs', (2,)))
        assert ctx_forced.strip_forced_prefix().tokens_seen == ctx_a.tokens_seen + 1

        # consecutive wide sponges: prefill parity & cached/uncached sampling parity

        q_uncached = eval_learned(model, [text_a, 'cls_w1', 'cls_4_w4', ('obs', obs), text_b, 'q'], 'q')
        ctx_mid = model.prefill([text_a, 'cls_w1', 'cls_4_w4', ('obs', obs)])
        q_prefilled = eval_learned(model, [text_b, 'q'], 'q', prefilled = ctx_mid)
        assert allclose(q_uncached, q_prefilled, atol = 1e-5)

        sample_kw = dict(max_length = 3, text_temperature = 0., cfg_scale = 1.)
        for prompt in ([text_a, 'cls_w1', text_b], [text_a, 'cls_w1']):
            *_, sample_uncached = model.sample_one(prompt, cache_kv = False, **sample_kw)
            *_, sample_cached = model.sample_one(prompt, cache_kv = True, **sample_kw)
            (*_, sample_batched), = model.sample_many([prompt], **sample_kw)
            assert equal(sample_uncached, sample_cached)
            assert equal(sample_uncached, sample_batched)

        # full forward rotary positions match with zero-width summary block inserted

        captured_rot = []
        handle = model.transformer.register_forward_pre_hook(
            lambda m, args, kwargs: captured_rot.append(kwargs.get('rotary_emb').detach().clone()),
            with_kwargs = True
        )
        try:
            times = tensor(((0.4, 0.7),))
            model([[text_a, ('obs', obs), ('actions', act)]], times = times)
            model([[text_a, 'summary_z', ('obs', obs), ('actions', act)]], times = times)
        finally:
            handle.remove()

        rot_plain, rot_summary = captured_rot
        plain_len = rot_plain.size(-2)
        plain_head, plain_tail = rot_plain.split((4, plain_len - 4), dim = -2)
        sum_head, _, sum_tail = rot_summary.split((4, 2, plain_len - 4), dim = -2)
        assert allclose(plain_head, sum_head)
        assert allclose(plain_tail, sum_tail)

        # processing strategy parity with wide sponges

        wide_sample = [[text_a, 'cls_w1', ('obs', obs), 'cls_4_w4', text_b]]
        wide_times = tensor(((0.4,),))

        with patch('torch.randn_like', side_effect = zeros_like):
            model.modality_processing = 'naive'
            ref_loss, ref_tokens = model(wide_sample, times = wide_times, return_learned_tokens = True)

            for strategy in ('grouped', 'flat', 'auto'):
                model.modality_processing = strategy
                loss, tokens = model(wide_sample, times = wide_times, return_learned_tokens = True)
                assert allclose(loss, ref_loss, atol = 1e-5)

                for key in ('cls_w1', 'cls_4_w4'):
                    (tok,), (ref_tok,) = tokens.get(key), ref_tokens.get(key)
                    assert allclose(tok, ref_tok, atol = 1e-5)

    # wide sponges remain non-attended (zero grad from main loss) + validation guards

    model.train()
    w1_param = learned_param(model, 'cls_w1')
    loss, tokens = model([[text_a, 'cls_w1', ('obs', obs), text_b]], return_learned_tokens = True)
    (w1_out,) = tokens.get('cls_w1')

    grad_main, = autograd.grad(loss, w1_param, allow_unused = True, retain_graph = True)
    grad_aux, = autograd.grad(w1_out.square().sum(), w1_param)
    assert _is_zero_grad(grad_main)
    assert grad_aux.abs().sum() > 0.

    for invalid in (
        lambda: Modality(num_learned_tokens = 3, pos_width = 2),
        lambda: Modality(num_learned_tokens = 2, pos_width = True),
        lambda: Modality(dim_latent = 4, pos_width = 1),
        lambda: Chunk('v', pos_width = True),
        lambda: model.forward_learned_tokens([text_a, Chunk('cls_4_w1', pos_width = 2)]),
        lambda: model.forward_learned_tokens([Chunk(text_a, pos_width = 1), 'v']),
    ):
        with pytest.raises(AssertionError, match = 'pos_width'):
            invalid()


def test_cls_attend_without_pos_invariance():
    manual_seed(42)

    model_1l = Transfusion(
        num_text_tokens = 16,
        modalities = dict(
            cls_pos = Modality(num_learned_tokens = 1),
            cls_np = Modality(num_learned_tokens = 1, attend_without_pos = True),
            summary = Modality(num_learned_tokens = 2, attend_to = 'none', attended_by = 'all'),
            probe = Modality(num_learned_tokens = 1, attend_to = ('text', 'summary')),
        ),
        prob_uncond = 0.,
        transformer = dict(dim = 24, depth = 1, dim_head = 12, heads = 2),
    ).eval()

    model_3l = Transfusion(
        num_text_tokens = 16,
        modalities = dict(
            obs = Modality(dim_latent = 6, default_shape = (2,), self_attn = 'self', ignore = ('text',)),
            cls_pos = Modality(num_learned_tokens = 2, attend_to = ('obs',)),
            cls_np = Modality(num_learned_tokens = 2, attend_to = ('obs',), attend_without_pos = True),
        ),
        prob_uncond = 0.,
        transformer = dict(dim = 24, depth = 3, dim_head = 12, heads = 2),
    ).eval()

    with no_grad():
        for m in (model_1l, model_3l):
            learned_param(m, 'cls_np').copy_(learned_param(m, 'cls_pos'))

        # 1-layer query-side ('from' / 'both' / True) permutation invariance + per-chunk overrides

        seq_a = tensor((2, 7, 11))
        seq_b = tensor((11, 2, 7))

        (pos_a,) = eval_learned(model_1l, [seq_a, 'cls_pos'], 'cls_pos', prepend_sos = False)
        (np_a,) = eval_learned(model_1l, [seq_a, 'cls_np'], 'cls_np', prepend_sos = False)

        for mode, expect_q_inv in ((False, False), ('none', False), ('to', False), ('from', True), ('both', True), (True, True)):
            (out_a,) = eval_learned(model_1l, [seq_a, Chunk('cls_pos', attend_without_pos = mode)], 'cls_pos', prepend_sos = False)
            (out_b,) = eval_learned(model_1l, [seq_b, Chunk('cls_pos', attend_without_pos = mode)], 'cls_pos', prepend_sos = False)
            assert allclose(out_a, out_b, atol = 1e-5) == expect_q_inv

        mixed = model_1l.forward_learned_tokens(
            [seq_a, 'cls_pos', Chunk('cls_pos', attend_without_pos = 'from'), Chunk('cls_np', attend_without_pos = False)],
            prepend_sos = False
        )
        (mixed_pos, mixed_pos_override), = mixed.get('cls_pos')
        (mixed_np_override,), = mixed.get('cls_np')
        assert allclose(mixed_pos, pos_a, atol = 1e-5)
        assert allclose(mixed_pos_override, np_a, atol = 1e-5)
        assert allclose(mixed_np_override, pos_a, atol = 1e-5)

        # key-side ('to' / 'both' / True) invariance: moving zero-width summary leaves text & probe positions fixed

        text_left, text_right = tensor((1, 4, 9)), tensor((5, 8))
        for mode, expect_k_inv in ((False, False), ('none', False), ('from', False), ('to', True), ('both', True), (True, True)):
            sum_chunk = Chunk('summary', attend_without_pos = mode)
            (probe_early,) = eval_learned(model_1l, [sum_chunk, text_left, text_right, 'probe'], 'probe', prepend_sos = False)
            (probe_mid,) = eval_learned(model_1l, [text_left, sum_chunk, text_right, 'probe'], 'probe', prepend_sos = False)
            assert allclose(probe_early, probe_mid, atol = 1e-5) == expect_k_inv

            # pure key-only invariance when both summary & probe positions shift
            sum_w2 = Chunk('summary', attend_without_pos = mode, pos_width = 2)
            probe_only = Chunk('probe', attend_to = ('summary',), pos_width = 1)
            (only_near,) = eval_learned(model_1l, [sum_w2, probe_only], 'probe', prepend_sos = False)
            (only_far,) = eval_learned(model_1l, [text_left, sum_w2, text_right, probe_only], 'probe', prepend_sos = False)
            assert allclose(only_near, only_far, atol = 1e-5) == expect_k_inv

        # non-attended CLS configurability (default attended_by = 'none' & per-chunk override both ways)

        ctx_plain = model_1l.prefill([text_left, text_right])
        ctx_non_att = model_1l.prefill([text_left, Chunk('summary', attended_by = 'none', attend_without_pos = True), text_right])
        ctx_att_override = model_1l.prefill([text_left, Chunk('cls_pos', attended_by = 'all', attend_without_pos = 'to'), text_right])
        assert ctx_non_att.seq_len == ctx_plain.seq_len
        assert allclose(ctx_non_att.last_logits, ctx_plain.last_logits, atol = 1e-5)
        assert ctx_att_override.seq_len == ctx_plain.seq_len + 1
        assert ctx_att_override.cache_no_pos_keys.sum().item() == 1

        # 3-layer chunk reorder invariance across isolated obs blocks

        obs_1, obs_2 = randn(2, 6), randn(2, 6)
        seq_ord_a = [tensor((1,)), ('obs', obs_1), tensor((2, 3)), ('obs', obs_2), 'cls_pos', 'cls_np']
        seq_ord_b = [tensor((1, 2, 3, 4, 5)), ('obs', obs_2), tensor((6, 7, 8, 9, 10)), ('obs', obs_1), 'cls_pos', 'cls_np']
        order_a = model_3l.forward_learned_tokens(seq_ord_a)
        order_b = model_3l.forward_learned_tokens(seq_ord_b)

        (pos_ord_a,), (pos_ord_b,) = order_a.get('cls_pos'), order_b.get('cls_pos')
        (np_ord_a,), (np_ord_b,) = order_a.get('cls_np'), order_b.get('cls_np')

        assert not allclose(pos_ord_a, pos_ord_b, atol = 1e-4)
        assert allclose(np_ord_a, np_ord_b, atol = 1e-5)

    # validation guards

    for invalid in (
        lambda: Modality(dim_latent = 4, attend_without_pos = True),
        lambda: Modality(num_tokens = 8, attend_without_pos = True),
        lambda: Modality(num_learned_tokens = 1, attend_without_pos = 1),
        lambda: Modality(num_learned_tokens = 1, attend_without_pos = 'invalid'),
        lambda: Chunk('cls_pos', attend_without_pos = 'yes'),
        lambda: model_1l.forward_learned_tokens([seq_a, Chunk(seq_a, attend_without_pos = True), 'cls_pos']),
    ):
        with pytest.raises(AssertionError, match = 'attend_without_pos'):
            invalid()


@param('block_causal', (True, False))
def test_cls_attend_without_pos_prefill_and_grad(block_causal: bool):
    manual_seed(17)

    model = Transfusion(
        num_text_tokens = 16,
        modalities = dict(
            obs = Modality(dim_latent = 6, default_shape = (2,)),
            actions = Modality(dim_latent = 4, default_shape = (3,)),
            v = Modality(num_learned_tokens = 1, attend_to = ('text', 'obs'), attend_without_pos = True, head = nn.Linear(24, 5)),
            q = Modality(num_learned_tokens = 2, attend_to = ('text', 'obs', 'actions'), attend_without_pos = True, head = nn.Linear(24, 5)),
            summary = Modality(num_learned_tokens = 2, attended_by = 'all', attend_without_pos = True),
        ),
        block_causal = block_causal,
        prob_uncond = 0.,
        transformer = dict(dim = 24, depth = 2, dim_head = 12, heads = 2, use_value_residual = True),
    ).eval()

    text = tensor((1, 4, 7))
    obs, act, act_alt = randn(2, 6), randn(3, 4), randn(3, 4)

    with no_grad():
        v_full = eval_learned(model, [text, ('obs', obs), 'v'], 'v')
        q_full = eval_learned(model, [text, ('obs', obs), ('actions', act), 'q'], 'q')
        q_alt = eval_learned(model, [text, ('obs', obs), ('actions', act_alt), 'q'], 'q')

        # prefill, ragged batch, extend_prefill, strip_forced_prefix

        ctx = model.prefill([text, ('obs', obs)])
        assert allclose(eval_learned(model, 'v', 'v', prefilled = ctx), v_full, atol = 1e-5)
        assert allclose(eval_learned(model, [('actions', act), 'q'], 'q', prefilled = ctx), q_full, atol = 1e-5)

        ragged = model.forward_learned_tokens([['v'], [('actions', act_alt), 'v', 'q']], prefilled = ctx)
        v_first, v_second = ragged.get('v')
        _, q_second = ragged.get('q')
        assert allclose(v_first, v_full, atol = 1e-5)
        assert allclose(v_second, v_full, atol = 1e-5)
        assert allclose(q_second, q_alt, atol = 1e-5)

        ctx_ext = model.extend_prefill(ctx, [('actions', act)])
        ctx_strip = model.prefill([text, ('obs', obs)], force_modality_at_start = ('actions', (3,))).strip_forced_prefix()
        assert allclose(eval_learned(model, 'q', 'q', prefilled = ctx_ext), q_full, atol = 1e-5)
        assert allclose(eval_learned(model, 'v', 'v', prefilled = ctx_strip), v_full, atol = 1e-5)

        # sample_one(return_prefilled = True) preserves cache_rot_pos for inverse RoPE

        _, sampled_ctx = model.sample_one(
            [text, ('obs', obs)],
            max_length = 4,
            text_temperature = 0.,
            cfg_scale = 1.,
            force_modality_at_start = ('actions', (3,)),
            modality_steps = 2,
            return_prefilled = True
        )
        ctx_rebuilt = model.prefill(sampled_ctx.sample, prepend_sos = False)
        assert equal(sampled_ctx.cache_rot_pos, ctx_rebuilt.cache_rot_pos)
        assert allclose(
            eval_learned(model, 'q', 'q', prefilled = sampled_ctx),
            eval_learned(model, 'q', 'q', prefilled = ctx_rebuilt),
            atol = 1e-5
        )

        # C-stream attendable no-pos ('gather'/'keys' modes), extend_prefill, & cached decode + CFG parity

        for sum_mode in ('from', 'to', 'both'):
            sum_item = Chunk('summary', attend_without_pos = sum_mode)
            ctx_sum = model.prefill([text, sum_item, ('obs', obs)])
            assert ctx_sum.tokens_seen == ctx.tokens_seen

            ctx_sum_ext = model.extend_prefill(model.prefill([text]), [sum_item, ('obs', obs)])
            assert allclose(ctx_sum.last_logits, ctx_sum_ext.last_logits, atol = 1e-5)

            for probe_key, probe_chunk in (('q', 'q'), ('q', Chunk('q', attend_without_pos = False))):
                sum_uncached = eval_learned(model, [text, sum_item, ('obs', obs), ('actions', act), probe_chunk], probe_key)
                sum_cached = eval_learned(model, [('actions', act), probe_chunk], probe_key, prefilled = ctx_sum)
                sum_ext_cached = eval_learned(model, [('actions', act), probe_chunk], probe_key, prefilled = ctx_sum_ext)
                assert allclose(sum_uncached, sum_cached, atol = 1e-5)
                assert allclose(sum_uncached, sum_ext_cached, atol = 1e-5)

            # AR text + continuous flow ODE + CFG: cache_kv = False vs cache_kv = True exact parity
            init_noise = randn(3, 4)
            sample_kw = dict(
                prompt = [text, sum_item, ('obs', obs)],
                uncond_prompt = [tensor((2,)), ('obs', obs)],
                force_modality_at_start = ('actions', (3,)),
                init_modality_noise = init_noise,
                modality_steps = 2,
                max_length = 8,
                text_temperature = 0.,
                cfg_scale = 2.,
                return_only_generated = True
            )
            gen_nocache = model.sample_one(**sample_kw, cache_kv = False)
            gen_cached = model.sample_one(**sample_kw, cache_kv = True)
            assert len(gen_nocache) == len(gen_cached)
            for item_a, item_b in zip(gen_nocache, gen_cached):
                if isinstance(item_a, tuple):
                    (_, val_a, *_), (_, val_b, *_) = item_a, item_b
                    assert allclose(val_a, val_b, atol = 1e-4)
                else:
                    assert equal(item_a, item_b)

        assert eval_learned(model, 'v', 'v', prepend_sos = False).shape == (1, 1, 5)

        # training loss invariance + ragged strategy parity

        times = tensor(((0.25, 0.75),))
        with patch('torch.randn_like', side_effect = zeros_like):
            base_loss, base_bd = model([[text, ('obs', obs), ('actions', act)]], times = times, return_breakdown = True)
            vq_loss, vq_bd, vq_toks = model(
                [[text, ('obs', obs), 'v', ('actions', act), 'q']],
                times = times, return_breakdown = True, return_learned_tokens = True
            )

        assert allclose(base_loss, vq_loss, atol = 1e-5)
        assert allclose(base_bd.text, vq_bd.text, atol = 1e-5)
        for flow_a, flow_b in zip(base_bd.flow, vq_bd.flow):
            assert allclose(flow_a, flow_b, atol = 1e-5)

        if block_causal:
            (v_train,), (q_train,) = vq_toks.get('v'), vq_toks.get('q')
            assert allclose(v_train, v_full, atol = 1e-5)
            assert allclose(q_train, q_full, atol = 1e-5)

        ragged_batch = [
            [text, ('obs', obs), 'v', ('actions', act), 'q', Chunk('v', attend_without_pos = False)],
            [tensor((2,)), ('obs', obs), 'q'],
        ]
        ragged_times = tensor(((0.3, 0.7), (0.5, 0.0)))

        with patch('torch.randn_like', side_effect = zeros_like):
            model.modality_processing = 'naive'
            ref_loss, ref_tokens = model(ragged_batch, times = ragged_times, return_learned_tokens = True)

            for strategy in ('grouped', 'flat', 'hybrid', 'auto'):
                model.modality_processing = strategy
                loss, tokens = model(ragged_batch, times = ragged_times, return_learned_tokens = True)
                assert allclose(loss, ref_loss, atol = 1e-5)

                for key in ('v', 'q'):
                    for tok, ref_tok in zip(tokens.get(key), ref_tokens.get(key)):
                        assert allclose(tok, ref_tok, atol = 1e-5)

    # strict gradient isolation + differentiable cached-prefix QGF

    model.train()
    obs_req = obs.clone().requires_grad_()
    act_req = act.clone().requires_grad_()
    v_param, q_param = learned_param(model, 'v'), learned_param(model, 'q')

    loss, tok_out = model([[text, ('obs', obs_req), 'v', ('actions', act_req), 'q']], return_learned_tokens = True)
    (v_out,), (q_out,) = tok_out.get('v'), tok_out.get('q')

    for grad in autograd.grad(loss, (v_param, q_param), allow_unused = True, retain_graph = True):
        assert _is_zero_grad(grad)

    v_grad_obs, v_grad_act, v_grad_v, v_grad_q = autograd.grad(
        v_out.square().sum(), (obs_req, act_req, v_param, q_param), allow_unused = True, retain_graph = True
    )
    q_grad_obs, q_grad_act, q_grad_v, q_grad_q = autograd.grad(
        q_out.square().sum(), (obs_req, act_req, v_param, q_param), allow_unused = True
    )

    assert v_grad_obs.abs().sum() > 0.
    assert _is_zero_grad(v_grad_act)
    assert v_grad_v.abs().sum() > 0.
    assert _is_zero_grad(v_grad_q)

    assert q_grad_obs.abs().sum() > 0.
    assert q_grad_act.abs().sum() > 0.
    assert _is_zero_grad(q_grad_v)
    assert q_grad_q.abs().sum() > 0.

    model.eval()
    act_qgf = act.clone().detach().requires_grad_()
    q_qgf = eval_learned(model, [('actions', act_qgf), 'q'], 'q', prefilled = model.prefill([text, ('obs', obs)]))
    grad_act, = autograd.grad(q_qgf.square().sum(), act_qgf)
    assert grad_act.abs().sum() > 0.


def test_cls_attend_without_pos_variants_and_backends():
    manual_seed(29)

    # LASER, MoT experts, qk_rmsnorm = False

    for attn_laser, qk_norm, use_mot in ((True, True, False), (False, False, True)):
        model = Transfusion(
            num_text_tokens = 12,
            modalities = dict(
                obs = Modality(dim_latent = 4, default_shape = (2,), expert = use_mot),
                cls_np = Modality(num_learned_tokens = 2, attend_without_pos = True, expert = use_mot),
                summary_np = Modality(num_learned_tokens = 1, attended_by = 'all', attend_without_pos = True, expert = use_mot),
            ),
            prob_uncond = 0.,
            transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2, attn_laser = attn_laser, qk_rmsnorm = qk_norm),
        )

        seq_text, seq_obs = tensor((1, 2, 3)), randn(2, 4)
        loss, toks = model([[seq_text, 'summary_np', ('obs', seq_obs), 'cls_np']], return_learned_tokens = True)
        (cls_out,) = toks.get('cls_np')
        (loss + cls_out.square().sum()).backward()
        assert isfinite(loss)
        assert isfinite(cls_out).all()

        model.eval()
        with no_grad():
            ref = eval_learned(model, [seq_text, 'summary_np', ('obs', seq_obs), 'cls_np'], 'cls_np')
            ctx = model.prefill([seq_text, 'summary_np', ('obs', seq_obs)])
            got = eval_learned(model, 'cls_np', 'cls_np', prefilled = ctx)
            assert allclose(ref, got, atol = 1e-4)

    # hardware accelerator forward / backward / prefill parity (MPS, Triton, FlexAttention)

    targets = tuple(
        (torch.device(dev_name), backend)
        for avail, dev_name, backend in (
            (is_mps_transfusion_available(), 'mps', 'mps'),
            (cuda_available and is_triton_transfusion_available(), 'cuda', 'triton'),
            (cuda_available and exists(flex_attention), 'cuda', 'flex'),
        )
        if avail
    )

    if not targets:
        return

    cpu_model = Transfusion(
        num_text_tokens = 12,
        modalities = dict(
            obs = Modality(dim_latent = 6, default_shape = (2,)),
            actions = Modality(dim_latent = 4, default_shape = (2,)),
            v = Modality(num_learned_tokens = 1, attend_to = ('text', 'obs'), attend_without_pos = True),
            q = Modality(num_learned_tokens = 2, attend_to = ('text', 'obs', 'actions'), attend_without_pos = True),
            summary = Modality(num_learned_tokens = 2, attended_by = 'all', attend_without_pos = True),
        ),
        block_causal = True,
        prob_uncond = 0.,
        transformer = dict(dim = 32, depth = 2, dim_head = 16, heads = 2, attn_backend = 'default'),
    )
    t_cpu, obs_cpu, act_cpu = tensor((1, 2, 3)), randn(2, 6), randn(2, 4)
    times_cpu = tensor(((0.3, 0.7),))

    for dev, backend in targets:
        acc_model = deepcopy(cpu_model).to(dev)
        acc_model.transformer.attn_backend = backend
        cpu_model.train()

        for mid in (
            (),
            (Chunk('summary', attend_without_pos = 'from'),),
            (Chunk('summary', attend_without_pos = 'to'),),
            ('summary',),
        ):
            obs_c, act_c = obs_cpu.clone().requires_grad_(), act_cpu.clone().requires_grad_()
            obs_d, act_d = obs_cpu.to(dev).detach().requires_grad_(), act_cpu.to(dev).detach().requires_grad_()
            seq_c = [t_cpu, *mid, ('obs', obs_c), 'v', ('actions', act_c), 'q']
            seq_d = [t_cpu.to(dev), *mid, ('obs', obs_d), 'v', ('actions', act_d), 'q']

            with patch('torch.randn_like', side_effect = zeros_like):
                loss_c, toks_c = cpu_model([seq_c], times = times_cpu, return_learned_tokens = True)
                loss_d, toks_d = acc_model([seq_d], times = times_cpu.to(dev), return_learned_tokens = True)

            (v_c,), (q_c,) = toks_c.get('v'), toks_c.get('q')
            (v_d,), (q_d,) = toks_d.get('v'), toks_d.get('q')

            assert allclose(loss_c, loss_d.cpu(), atol = 1e-4)
            assert allclose(v_c, v_d.cpu(), atol = 1e-4)
            assert allclose(q_c, q_d.cpu(), atol = 1e-4)

            grads_c = autograd.grad(loss_c + v_c.square().sum() + q_c.square().sum(), (obs_c, act_c))
            grads_d = autograd.grad(loss_d + v_d.square().sum() + q_d.square().sum(), (obs_d, act_d))
            for g_c, g_d in zip(grads_c, grads_d):
                assert allclose(g_c, g_d.cpu(), atol = 2e-4)

        # empty-row positional pass edge case: leading 'to'-only summary with prepend_sos = False
        obs_c, obs_d = obs_cpu.clone().requires_grad_(), obs_cpu.to(dev).detach().requires_grad_()
        sum_to = Chunk('summary', attend_without_pos = 'to')
        (lead_c,) = cpu_model.forward_learned_tokens([sum_to, ('obs', obs_c), 'v'], prepend_sos = False).get('v')
        (lead_d,) = acc_model.forward_learned_tokens([sum_to, ('obs', obs_d), 'v'], prepend_sos = False).get('v')
        assert allclose(lead_c, lead_d.cpu(), atol = 1e-4)
        (g_lead_c,), (g_lead_d,) = autograd.grad(lead_c.square().sum(), obs_c), autograd.grad(lead_d.square().sum(), obs_d)
        assert allclose(g_lead_c, g_lead_d.cpu(), atol = 2e-4)

        cpu_model.eval()
        acc_model.eval()
        with no_grad():
            ctx_d = acc_model.prefill([t_cpu.to(dev), 'summary', ('obs', obs_cpu.to(dev))])
            v_cpu = eval_learned(cpu_model, [t_cpu, 'summary', ('obs', obs_cpu), 'v'], 'v')
            q_cpu = eval_learned(cpu_model, [t_cpu, 'summary', ('obs', obs_cpu), ('actions', act_cpu), 'q'], 'q')
            v_dev = eval_learned(acc_model, 'v', 'v', prefilled = ctx_d).cpu()
            q_dev = eval_learned(acc_model, [('actions', act_cpu.to(dev)), 'q'], 'q', prefilled = ctx_d).cpu()
            assert allclose(v_cpu, v_dev, atol = 1e-4)
            assert allclose(q_cpu, q_dev, atol = 1e-4)


@pytest.mark.parametrize('block_causal', (True, False))
def test_mixture_of_transformers_experts(block_causal: bool):
    torch.manual_seed(13)

    # 1. ergonomic `expert = True` for dedicated experts across continuous, discrete, and learned token blocks

    model = Transfusion(
        num_text_tokens = 12,
        modalities = dict(
            obs = Modality(dim_latent = 6, default_shape = (2,)),
            order = Modality(num_tokens = 4, default_shape = (2,), num_dim = 1, expert = True),
            actions = Modality(dim_latent = 4, default_shape = (2,), expert = True),
            v = Modality(num_learned_tokens = 2, attend_to = ('text', 'obs'), expert = True, head = nn.Linear(24, 5)),
            q = Modality(num_learned_tokens = 1, attend_to = ('text', 'obs', 'actions'), expert = True, head = nn.Linear(24, 5)),
        ),
        block_causal = block_causal,
        prob_uncond = 0.,
        transformer = dict(dim = 24, depth = 2, dim_head = 12, heads = 2),
    )

    assert model.expert_keys == ('default', 'actions', 'order', 'v', 'q') and model.num_experts == 5
    assert len(model.muon_parameters()) > 0

    text, order_toks, obs, act = tensor([1, 2, 3]), tensor([0, 2]), randn(2, 6), randn(2, 4)
    exp_param = lambda name: model.transformer.layers[0][1].fn.experts[model.expert_key_to_id[name]].to_qk.weight
    exp_names = ('default', 'actions', 'order', 'v', 'q')

    # strict gradient isolation across MoT experts (including discrete `order`)
    loss, tok_out = model([[text, ('obs', obs), 'v', ('actions', act), 'q', ('order', order_toks)]], return_learned_tokens = True)
    g_loss = torch.autograd.grad(loss, tuple(exp_param(k) for k in exp_names), allow_unused = True, retain_graph = True)
    assert all(g.abs().sum() > 0. for g in g_loss[:3]) and _is_zero_grad(g_loss[3]) and _is_zero_grad(g_loss[4])

    g_v = torch.autograd.grad(tok_out['v'][0].square().sum(), tuple(exp_param(k) for k in exp_names), allow_unused = True, retain_graph = True)
    assert g_v[0].abs().sum() > 0. and _is_zero_grad(g_v[1]) and _is_zero_grad(g_v[2]) and g_v[3].abs().sum() > 0. and _is_zero_grad(g_v[4])

    g_q = torch.autograd.grad(tok_out['q'][0].square().sum(), tuple(exp_param(k) for k in exp_names), allow_unused = True)
    assert g_q[0].abs().sum() > 0. and g_q[1].abs().sum() > 0. and _is_zero_grad(g_q[2]) and _is_zero_grad(g_q[3]) and g_q[4].abs().sum() > 0.

    # cached prefill + forward_learned_tokens + continuous & discrete sampling parity with MoT experts
    model.eval()
    with torch.no_grad():
        full_out = model.forward_learned_tokens([[text, ('order', order_toks), ('obs', obs), 'v', ('actions', act), 'q']])
        ctx = model.prefill([text, ('order', order_toks), ('obs', obs)])
        v_cached = model.forward_learned_tokens(['v'], prefilled = ctx)['v'][0]
        q_cached = model.forward_learned_tokens([('actions', act), 'q'], prefilled = ctx)['q'][0]
        assert torch.allclose(v_cached, full_out['v'][0], atol = 1e-5)
        assert torch.allclose(q_cached, full_out['q'][0], atol = 1e-5)

        init_noise = randn(2, 4)
        for cfg in (1., 2.):
            skw = dict(max_length = 4, force_modality_at_start = ('actions', (2,)), init_modality_noise = init_noise, modality_steps = 3, cfg_scale = cfg, return_without_prompt = True)
            a_uncached = model.sample_one([text, ('order', order_toks), ('obs', obs)], cache_kv = False, **skw)[0].tensor
            a_cached = model.sample_one([text, ('order', order_toks), ('obs', obs)], cache_kv = True, **skw)[0].tensor
            a_prefill = model.sample_one(prefilled = ctx, **skw)[0].tensor
            a_many = model.sample_many([[text, ('order', order_toks), ('obs', obs)]], show_pbar = False, **skw)[0][0].tensor
            assert torch.allclose(a_uncached, a_cached, atol = 1e-4)
            assert torch.allclose(a_uncached, a_prefill, atol = 1e-4)
            assert torch.allclose(a_uncached, a_many, atol = 1e-4)

        # greedy discrete decoding parity across uncached, cached, prefill, and sample_many
        dkw = dict(max_length = 4, force_modality_at_start = ('order', (2,)), text_temperature = 0., return_without_prompt = True)
        d_uncached = model.sample_one([text, ('obs', obs)], cache_kv = False, **dkw)[0].tensor
        d_cached = model.sample_one([text, ('obs', obs)], cache_kv = True, **dkw)[0].tensor
        d_many = model.sample_many([[text, ('obs', obs)]], show_pbar = False, **dkw)[0][0].tensor
        assert torch.equal(d_uncached, d_cached) and torch.equal(d_uncached, d_many)

    # 2. shared V/Q critic expert + top-level `modality_experts` shorthands (bool, sequence, dict, legacy)
    shared_critic = Transfusion(
        num_text_tokens = 12,
        modalities = dict(
            obs = Modality(dim_latent = 6, default_shape = (2,)),
            actions = Modality(dim_latent = 4, default_shape = (2,)),
            v = Modality(num_learned_tokens = 1, attend_to = ('text', 'obs')),
            q = Modality(num_learned_tokens = 1, attend_to = ('text', 'obs', 'actions')),
        ),
        modality_experts = dict(actions = True, v = 'critic', q = 'critic'),
        block_causal = block_causal,
        prob_uncond = 0.,
        transformer = dict(dim = 24, depth = 2, dim_head = 12, heads = 2),
    )
    assert shared_critic.expert_keys == ('default', 'actions', 'critic') and shared_critic.num_experts == 3
    s_loss, s_toks = shared_critic([[text, ('obs', obs), 'v', ('actions', act), 'q']], return_learned_tokens = True)
    critic_w = shared_critic.transformer.layers[0][1].fn.experts[shared_critic.expert_key_to_id['critic']].to_qk.weight
    assert _is_zero_grad(torch.autograd.grad(s_loss, critic_w, allow_unused = True, retain_graph = True)[0])
    assert torch.autograd.grad(s_toks['v'][0].square().sum(), critic_w, retain_graph = True)[0].abs().sum() > 0.
    assert torch.autograd.grad(s_toks['q'][0].square().sum(), critic_w)[0].abs().sum() > 0.

    all_sep = Transfusion(
        num_text_tokens = 10,
        modalities = dict(order = Modality(num_tokens = 3, expert = False), audio = Modality(dim_latent = 4), image = Modality(dim_latent = 6)),
        modality_experts = True,
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    )
    assert all_sep.expert_keys == ('default', 'audio', 'image')

    seq_sep = Transfusion(
        num_text_tokens = 10,
        modalities = dict(order = Modality(num_tokens = 3), audio = Modality(dim_latent = 4), image = Modality(dim_latent = 6)),
        modality_experts = ('audio', 'image'),
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    )
    assert seq_sep.expert_keys == ('default', 'audio', 'image')

    legacy_mot = Transfusion(
        num_text_tokens = 10,
        dim_latent = 4,
        modality_default_shape = (2,),
        modality_experts = True,
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    )
    assert legacy_mot.expert_keys == ('default', 0) and legacy_mot.num_experts == 2
    assert torch.isfinite(legacy_mot([[tensor([1, 2]), randn(2, 4)]]))


# custom triton (cuda) & metal (mps) flash attention parity

def _ref_attention(q, k, v, mask = None, attn_bias = None, softclamp_value = None, return_lse = False):
    k = repeat_interleave_to_match(k, q, dim = 1)
    v = repeat_interleave_to_match(v, q, dim = 1)

    sim = einsum(q.float(), k.float(), 'b h i d, b h j d -> b h i j') * (q.shape[-1] ** -0.5)
    if exists(attn_bias):
        sim = sim + attn_bias.float()
    if exists(softclamp_value):
        sim = torch.tanh(sim / softclamp_value) * softclamp_value
    if exists(mask):
        sim = sim.masked_fill(~mask, float('-inf'))

    all_masked = sim.isinf().all(dim = -1, keepdim = True)
    attn = sim.masked_fill(all_masked, 0.).softmax(dim = -1).masked_fill(all_masked, 0.)
    out = einsum(attn, v.float(), 'b h i j, b h j d -> b h i d').to(q.dtype)
    if not return_lse:
        return out
    lse = torch.where(all_masked.squeeze(-1), float('inf'), torch.logsumexp(sim.masked_fill(all_masked, 0.), dim = -1) / math.log(2.0))
    return out, lse


def _assert_backend_modes_parity(attn_fn, device, *, test_bias = False):
    torch.manual_seed(0)

    def check(q, k, v, ref_mask, *, atol_f = 5e-4, atol_b = 2e-3, **kw):
        q1, k1, v1 = (t.detach().clone().requires_grad_() for t in (q, k, v))
        q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
        do = randn((*q.shape[:-1], v.shape[-1]), device = device, dtype = q.dtype)

        out = attn_fn(q1, k1, v1, **kw)
        ref = _ref_attention(q2, k2, v2, mask = ref_mask, attn_bias = kw.get('attn_bias'), softclamp_value = kw.get('softclamp_value'))
        out.backward(do)
        ref.backward(do)

        assert torch.allclose(out, ref, atol = atol_f, rtol = atol_f)
        for g1, g2 in ((q1.grad, q2.grad), (k1.grad, k2.grad), (v1.grad, v2.grad)):
            assert torch.allclose(g1, g2, atol = atol_b, rtol = atol_b)

    # 1. causal + softclamp (including D=128)
    for dim_head in (64, 128):
        B, H, N = 2, 4, 135
        q, k, v = (randn(B, H, N, dim_head, device = device) * 0.5 for _ in range(3))
        i = torch.arange(N, device = device)
        causal_mask = einx.greater_equal('i, j -> 1 1 i j', i, i)
        check(q, k, v, causal_mask, causal = True, softclamp_value = 50.)

    # 2. GQA + D_QK != D_V (+ optional attn_bias)
    q = randn(2, 8, 72, 40, device = device) * 0.5
    k = randn(2, 2, 84, 40, device = device) * 0.5
    v = randn(2, 2, 84, 56, device = device) * 0.5
    kw = dict(attn_bias = randn(2, 8, 72, 84, device = device) * 0.2) if test_bias else {}
    check(q, k, v, None, softclamp_value = 30., **kw)

    # 3. row_end & block_causal with excluded spans
    B, H, N, D = 2, 4, 140, 64
    q, k, v = (randn(B, H, N, D, device = device) * 0.5 for _ in range(3))
    seq = torch.arange(N, device = device)
    row_end = repeat(seq + 1, 'n -> b n', b = B).clone()
    row_end[:, 20:50] = 50
    excluded = torch.zeros(B, N, device = device, dtype = torch.bool)
    excluded[:, 12] = True
    ex_either = einx.logical_or('b i, b j -> b i j', excluded, excluded)
    ex_self = einx.logical_and('b i, i j -> b i j', excluded, einx.equal('i, j -> i j', seq, seq))

    re_mask = (einx.less('j, b i -> b i j', seq, row_end) & ~ex_either) | ex_self
    check(q, k, v, rearrange(re_mask, 'b i j -> b 1 i j'), row_end = row_end, is_excluded = excluded, softclamp_value = 50.)

    clean_re = row_end.clamp(max = 96)
    noisy_blk = torch.full((B, N), -1, device = device, dtype = torch.int32)
    noisy_blk[:, 96:120], noisy_blk[:, 120:] = 0, 1
    clean_re[:, 96:120], clean_re[:, 120:] = 36, 80
    same_noisy = einx.greater_equal('b i, -> b i 1', noisy_blk, 0) & einx.equal('b i, b j -> b i j', noisy_blk, noisy_blk)
    bc_mask = ((einx.less('j, b i -> b i j', seq, clean_re) | same_noisy) & ~ex_either) | ex_self
    check(q, k, v, rearrange(bc_mask, 'b i j -> b 1 i j'), clean_row_end = clean_re, noisy_block_id = noisy_blk, is_excluded = excluded, softclamp_value = 50.)

    # 4. chunk graph: 64-bit (C=12), 128-bit (C=96), >128 byte fallback (C=140) + q_offset
    roles = tensor([ROLE_CAUSAL, ROLE_BIDIR, ROLE_NOISY, ROLE_SUFFIX_FRAME], device = device, dtype = torch.int32)
    for num_chunks in (12, 96, 140):
        Nq, Nk = 110, 130
        q_off = Nk - Nq
        qc, kc, vc = (randn(2, 4, n, 64, device = device) * 0.5 for n in (Nq, Nk, Nk))
        tok_cid = randint(0, num_chunks, (2, Nk), device = device, dtype = torch.int32)
        tok_role = roles[randint(0, 4, (2, Nk), device = device)]
        tok_cid[:, -2:], tok_role[:, -2:] = -1, ROLE_PAD
        c_attn = randint(0, 2, (2, num_chunks, num_chunks), device = device).bool()
        c_attn[0, 0, :] = False  # all-masked chunk
        ref_c = build_chunk_dense_attn_mask(tok_cid, tok_role, c_attn, q_offset = q_off)
        check(qc, kc, vc, rearrange(ref_c, 'b i j -> b 1 i j'), tok_chunk_id = tok_cid, tok_role = tok_role, chunk_attn = c_attn, q_offset = q_off, softclamp_value = 50.)

    # 5. dense mask + key mask
    qd, kd, vd = (randn(2, 4, n, 64, device = device) * 0.5 for n in (72, 88, 88))
    dense_m = randint(0, 2, (2, 1, 72, 88), device = device).bool()
    dense_m[:, :, 3, :] = False
    key_m = torch.ones(2, 88, device = device, dtype = torch.bool)
    key_m[:, -8:] = False
    check(qd, kd, vd, einx.logical_and('b h i j, b j -> b h i j', dense_m, key_m), attn_mask = dense_m, key_mask = key_m, softclamp_value = 50.)


def _assert_transfusion_backend_toggle(device, backends, *, block_causal):
    torch.manual_seed(42)

    model = Transfusion(
        num_text_tokens = 16,
        modalities = dict(
            obs = Modality(dim_latent = 8, default_shape = (2, 2)),
            actions = Modality(dim_latent = 4, default_shape = (3,), expert = True),
            v = Modality(num_learned_tokens = 1, attend_to = ('text', 'obs'), expert = True),
            q = Modality(num_learned_tokens = 1, attend_to = ('text', 'obs', 'actions'), expert = True),
        ),
        block_causal = block_causal,
        prob_uncond = 0.,
        transformer = dict(dim = 64, depth = 2, dim_head = 32, heads = 2, attn_backend = 'default'),
    ).to(device)

    obs0, act0 = randn(2, 2, 8, device = device), randn(3, 4, device = device)
    obs1, act1 = randn(2, 2, 8, device = device), randn(3, 4, device = device)
    batch = [
        [tensor([1, 3, 5], device = device), ('obs', obs0), 'v', ('actions', act0), 'q'],
        [tensor([2, 4], device = device), ('obs', obs1, False), ('obs', obs0), ('actions', act1), 'q'],
    ]
    times = tensor([[0.3, 0.7], [0.4, 0.8]], device = device)
    params = [p for p in model.parameters() if p.requires_grad]

    def run(backend):
        # one-flag toggle on the exact same model weights
        model.transformer.attn_backend = backend
        model.train()
        torch.manual_seed(99)
        loss, tok_out = model(batch, times = times, return_learned_tokens = True)
        grads = torch.autograd.grad(
            loss + tok_out['v'][0].sum() + tok_out['q'][0].sum(),
            params,
            allow_unused = True
        )

        # cached prefill + forward_learned_tokens with q_offset > 0
        model.eval()
        ctx = model.prefill([tensor([1, 3, 5], device = device), ('obs', obs0)])
        q_cached = model.forward_learned_tokens([[('actions', act0), 'q']], prefilled = ctx)['q'][0]
        return loss.detach(), tok_out['v'][0].detach(), tok_out['q'][0].detach(), grads, q_cached.detach()

    ref_loss, ref_v, ref_q, ref_grads, ref_cached = run('default')

    for backend in backends:
        loss, v_out, q_out, grads, q_cached = run(backend)
        assert torch.allclose(loss, ref_loss, atol = 1e-4), f'{backend} loss mismatch'
        assert torch.allclose(v_out, ref_v, atol = 2e-4), f'{backend} V CLS mismatch'
        assert torch.allclose(q_out, ref_q, atol = 2e-4), f'{backend} Q CLS mismatch'
        assert torch.allclose(q_cached, ref_cached, atol = 2e-4), f'{backend} cached forward_cls mismatch'
        for g, g_ref in zip(grads, ref_grads):
            if exists(g) and exists(g_ref):
                assert torch.allclose(g, g_ref, atol = 5e-4), f'{backend} grad mismatch max={(g - g_ref).abs().max()}'

    # autocast mixed-precision parity (verifies RMSNorm + rotary dtype preservation on fused flash backends)
    amp_dtype = torch.bfloat16 if device.type == 'cuda' else torch.float16
    model.train()
    with torch.amp.autocast(device.type, dtype = amp_dtype):
        model.transformer.attn_backend = 'default'
        torch.manual_seed(99)
        amp_ref, _ = model(batch, times = times, return_learned_tokens = True)
        for backend in backends:
            model.transformer.attn_backend = backend
            torch.manual_seed(99)
            amp_out, _ = model(batch, times = times, return_learned_tokens = True)
            assert torch.allclose(amp_out, amp_ref, atol = 5e-2), f'{backend} autocast ({amp_dtype}) loss mismatch'


@pytest.mark.parametrize('block_causal', (False, True))
def test_triton_vs_flex_attention_parity(block_causal):
    if not (cuda_available and is_triton_transfusion_available() and exists(flex_attention)):
        return pytest.skip('requires CUDA + Triton + FlexAttention')

    # toggle between 'default', 'flex', 'triton', and 'flash' with one flag
    _assert_transfusion_backend_toggle(torch.device('cuda'), ('flex', 'triton', 'flash'), block_causal = block_causal)


def test_triton_transfusion_attention_modes():
    if not (cuda_available and is_triton_transfusion_available()):
        return pytest.skip('requires CUDA + Triton')

    dev = torch.device('cuda')
    _assert_backend_modes_parity(triton_transfusion_attention, dev, test_bias = True)

    # differentiable return_lse (fwd + bwd w.r.t. both out and lse, including empty rows and lse-only grad)
    q = (randn(2, 2, 40, 32, device = dev) * 0.5).requires_grad_()
    k = (randn(2, 2, 16, 32, device = dev) * 0.5).requires_grad_()
    v = (randn(2, 2, 16, 32, device = dev) * 0.5).requires_grad_()
    out, lse = triton_transfusion_attention(q, k, v, causal = True, softclamp_value = 30., return_lse = True)
    assert lse.requires_grad

    i = torch.arange(40, device = dev)[:, None]
    j = torch.arange(16, device = dev)[None, :]
    cm = (j <= i + (16 - 40))[None, None]
    qr, kr, vr = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ref, ref_lse = _ref_attention(qr, kr, vr, mask = cm, softclamp_value = 30., return_lse = True)
    valid_rows = isfinite(ref_lse)
    assert allclose(out, ref, atol = 1e-3, rtol = 1e-3)
    assert allclose(lse[valid_rows], ref_lse[valid_rows], atol = 1e-3, rtol = 1e-3)

    w_o, w_l = randn(out.shape, device = dev), randn(lse.shape, device = dev)
    grads_tri = autograd.grad((out * w_o).sum() + (lse[valid_rows] * w_l[valid_rows]).sum(), (q, k, v), retain_graph = True)
    grads_ref = autograd.grad((ref * w_o).sum() + (ref_lse[valid_rows] * w_l[valid_rows]).sum(), (qr, kr, vr), retain_graph = True)
    for gt, gr in zip(grads_tri, grads_ref):
        assert allclose(gt, gr, atol = 2e-3, rtol = 2e-3)

    # lse-only gradient (grad_out = None)
    lse_tri_g = autograd.grad((lse[valid_rows] * w_l[valid_rows]).sum(), (q, k))
    lse_ref_g = autograd.grad((ref_lse[valid_rows] * w_l[valid_rows]).sum(), (qr, kr))
    for gt, gr in zip(lse_tri_g, lse_ref_g):
        assert allclose(gt, gr, atol = 2e-3, rtol = 2e-3)


@pytest.mark.parametrize('block_causal', (False, True))
def test_mps_transfusion_attention_parity(block_causal):
    if not is_mps_transfusion_available():
        return pytest.skip('requires Apple Silicon MPS')

    # toggle between 'default', 'mps', and 'flash' with one flag
    _assert_transfusion_backend_toggle(torch.device('mps'), ('mps', 'flash'), block_causal = block_causal)


def test_mps_transfusion_attention_modes():
    if not is_mps_transfusion_available():
        return pytest.skip('requires Apple Silicon MPS')

    _assert_backend_modes_parity(mps_transfusion_attention, torch.device('mps'), test_bias = False)

@pytest.mark.parametrize('depth', (2, 3))
def test_unet_skips_false(depth):
    model = Transfusion(
        num_text_tokens = 16,
        modalities = dict(x = Modality(dim_latent = 4, default_shape = (1,))),
        transformer = dict(dim = 16, depth = depth, heads = 2, dim_head = 8, unet_skips = False),
    )
    loss = model([[('x', randn(1, 4))]])
    loss.backward()
    assert torch.isfinite(loss)


def test_velocity_guide_fn_uncond_prompts_and_expert_parameters():
    torch.manual_seed(7)

    model = Transfusion(
        num_text_tokens = 4,
        modalities = dict(
            state = Modality(dim_latent = 6, default_shape = (1,)),
            adv = Modality(dim_latent = 1, default_shape = (1,), expert = 'action'),
            action = Modality(dim_latent = 4, default_shape = (1,), expert = 'action'),
            q_action = Modality(dim_latent = 4, default_shape = (1,), expert = 'q'),
            q = Modality(num_learned_tokens = 1, attend_to = ('state', 'q_action'), head = nn.Linear(16, 1), expert = 'q'),
        ),
        odeint_kwargs = dict(method = 'euler'),
        transformer = dict(dim = 16, depth = 2, heads = 2, dim_head = 8, unet_skips = False),
    )
    model.eval()

    # 1. expert_parameters partitions 100% of parameters into strictly disjoint groups
    groups = [model.expert_parameters(k) for k in model.expert_keys]
    id_sets = [{id(p) for p in g} for g in groups]
    all_ids = {id(p) for p in model.parameters()}
    assert set().union(*id_sets) == all_ids
    assert sum(len(s) for s in id_sets) == len(all_ids)

    # 2. continuous uncond_prompts + differentiable QGF velocity_guide_fn parity across sample_one / sample_many / prefill
    states = randn(2, 1, 6)
    q_hi = torch.full((2, 1, 1), 0.95)
    q_lo = torch.full((2, 1, 1), -1.0)
    noise = randn(1, 4)

    prompts = [[('state', s), ('adv', q)] for s, q in zip(states, q_hi)]
    unconds = [[('state', s), ('adv', q)] for s, q in zip(states, q_lo)]

    seen_calls = []

    def qgf_guide(x, v, t, *, modality, batch_indices):
        seen_calls.append((modality, tuple(x.shape), batch_indices))
        clean_a = (x + (1. - t) * v).detach().requires_grad_(True)
        q_toks = model.forward_learned_tokens([
            [('state', states[i]), ('q_action', a), 'q']
            for i, a in zip(batch_indices, clean_a)
        ])['q']
        q_sum = torch.stack(q_toks).sum()
        grad_a = torch.autograd.grad(q_sum, clean_a)[0]
        return v + 0.1 * grad_a

    # sample_many (batched) vs sample_one(cache_kv = False) vs sample_one(cache_kv = True) vs prefill + extend_prefill
    out_many = model.sample_many(
        prompts,
        max_length = 0,
        force_modality_at_start = ('action', (1,)),
        init_modality_noise = noise,
        modality_steps = 5,
        cfg_scale = 2.5,
        uncond_prompts = unconds,
        velocity_guide_fn = qgf_guide,
        return_without_prompt = True,
        return_unprocessed_modalities = True,
        show_pbar = False,
    )
    assert seen_calls and all(m == 'action' and sh == (2, 1, 4) and idx == (0, 1) for m, sh, idx in seen_calls)

    out_one_nocache = model.sample_one(
        prompts[0],
        max_length = 0,
        cache_kv = False,
        force_modality_at_start = ('action', (1,)),
        init_modality_noise = noise,
        modality_steps = 5,
        cfg_scale = 2.5,
        uncond_prompt = unconds[0],
        velocity_guide_fn = qgf_guide,
        return_without_prompt = True,
        return_unprocessed_modalities = True,
    )
    out_one_cache = model.sample_one(
        prompts[0],
        max_length = 0,
        cache_kv = True,
        force_modality_at_start = ('action', (1,)),
        init_modality_noise = noise,
        modality_steps = 5,
        cfg_scale = 2.5,
        uncond_prompt = unconds[0],
        velocity_guide_fn = qgf_guide,
        return_without_prompt = True,
        return_unprocessed_modalities = True,
    )
    ctx_full = model.prefill(prompts[0], uncond_prompt = unconds[0])
    out_prefill = model.sample_one(
        prefilled = ctx_full,
        max_length = 0,
        force_modality_at_start = ('action', (1,)),
        init_modality_noise = noise,
        modality_steps = 5,
        cfg_scale = 2.5,
        velocity_guide_fn = qgf_guide,
        return_without_prompt = True,
        return_unprocessed_modalities = True,
    )
    ctx_state = model.prefill([('state', states[0])])
    out_extend = model.sample_one(
        [('adv', q_hi[0])],
        uncond_prompt = [('adv', q_lo[0])],
        prefilled = ctx_state,
        max_length = 0,
        force_modality_at_start = ('action', (1,)),
        init_modality_noise = noise,
        modality_steps = 5,
        cfg_scale = 2.5,
        velocity_guide_fn = qgf_guide,
        return_without_prompt = True,
        return_unprocessed_modalities = True,
    )

    ref = out_many[0][0].tensor
    assert torch.allclose(out_one_nocache[0].tensor, ref, atol = 1e-4)
    assert torch.allclose(out_one_cache[0].tensor, ref, atol = 1e-4)
    assert torch.allclose(out_prefill[0].tensor, ref, atol = 1e-4)
    assert torch.allclose(out_extend[0].tensor, ref, atol = 1e-4)

    # unguided differs from guided (verifies gradient actually steers trajectory)
    out_unguided = model.sample_one(
        prompts[0],
        max_length = 0,
        cache_kv = True,
        force_modality_at_start = ('action', (1,)),
        init_modality_noise = noise,
        modality_steps = 5,
        cfg_scale = 2.5,
        uncond_prompt = unconds[0],
        return_without_prompt = True,
        return_unprocessed_modalities = True,
    )
    assert not torch.allclose(out_unguided[0].tensor, ref, atol = 1e-5)

    # 3. minimal 3-arg velocity_guide_fn on generate_modality_only
    mod_only = Transfusion(
        num_text_tokens = 0,
        dim_latent = 4,
        modality_default_shape = (2,),
        odeint_kwargs = dict(method = 'euler'),
        transformer = dict(dim = 16, depth = 1, heads = 2, dim_head = 8),
    )
    torch.manual_seed(11)
    base_gen = mod_only.generate_modality_only(batch_size = 2, modality_steps = 2)
    torch.manual_seed(11)
    guided_gen = mod_only.generate_modality_only(batch_size = 2, modality_steps = 2, velocity_guide_fn = lambda x, v, t: v + 1.0)
    assert torch.allclose(guided_gen - base_gen, torch.ones_like(base_gen), atol = 1e-4)

    # 4. heterogeneous batch in sample_many passes per-sample modality & batch_indices
    het_calls = []
    out_het = model.sample_many(
        prompts,
        max_length = 0,
        force_modality_at_start = ('action', (1,)),
        modality_steps = 3,
        cfg_scale = 1.0,
        velocity_guide_fn = lambda x, v, t, *, modality, batch_indices: (het_calls.append((modality, batch_indices)), v)[1],
        return_without_prompt = True,
        return_unprocessed_modalities = True,
        show_pbar = False,
    )
    assert len(out_het) == 2 and het_calls and all(m == 'action' and idx == (0, 1) for m, idx in het_calls)


def test_mot_sample_many_routes_without_custom_attn_rules():
    torch.manual_seed(13)

    model = Transfusion(
        num_text_tokens = 12,
        modalities = dict(
            state = Modality(dim_latent = 4, default_shape = (1,)),
            action = Modality(dim_latent = 3, default_shape = (2,), expert = 'action'),
        ),
        odeint_kwargs = dict(method = 'euler'),
        transformer = dict(dim = 16, depth = 2, heads = 2, dim_head = 8),
    )
    assert model.num_experts == 2
    model.eval()

    prompt = [('state', randn(1, 4))]
    noise = randn(2, 3)

    out_nocache = model.sample_one(
        prompt,
        max_length = 0,
        cache_kv = False,
        force_modality_at_start = ('action', (2,)),
        init_modality_noise = noise,
        modality_steps = 4,
        cfg_scale = 1.0,
        return_without_prompt = True,
        return_unprocessed_modalities = True,
    )
    out_cache = model.sample_one(
        prompt,
        max_length = 0,
        cache_kv = True,
        force_modality_at_start = ('action', (2,)),
        init_modality_noise = noise,
        modality_steps = 4,
        cfg_scale = 1.0,
        return_without_prompt = True,
        return_unprocessed_modalities = True,
    )
    assert torch.allclose(out_nocache[0].tensor, out_cache[0].tensor, atol = 1e-4)

    # perturbing the 'action' expert weights must change the cached MoT decode output
    with torch.no_grad():
        for p in model.expert_parameters('action'):
            p.add_(0.5)
    out_perturbed = model.sample_one(
        prompt,
        max_length = 0,
        cache_kv = True,
        force_modality_at_start = ('action', (2,)),
        init_modality_noise = noise,
        modality_steps = 4,
        cfg_scale = 1.0,
        return_without_prompt = True,
        return_unprocessed_modalities = True,
    )
    assert not torch.allclose(out_cache[0].tensor, out_perturbed[0].tensor, atol = 1e-3)


def test_prefill_many_and_prefilled_velocity_guidance():
    torch.manual_seed(29)

    model = Transfusion(
        num_text_tokens = 16,
        modalities = dict(
            obs    = Modality(dim_latent = 4, default_shape = (2,)),
            adv    = Modality(dim_latent = 1, default_shape = (1,), expert = 'action'),
            action = Modality(dim_latent = 3, default_shape = (1,), expert = 'action'),
            q      = Modality(num_learned_tokens = 1, attend_to = ('text', 'obs', 'action'), head = nn.Linear(16, 1), expert = 'critic'),
        ),
        odeint_kwargs = dict(method = 'euler'),
        transformer = dict(dim = 16, depth = 2, heads = 2, dim_head = 8),
    ).eval()

    # 1. variable-length batched prefill_many + extend_prefill_many exact parity with individual prefill / extend_prefill
    prompts_a = [
        [tensor([1, 2]), ('obs', randn(2, 4))],
        [tensor([3, 4, 5, 6, 7]), ('obs', randn(2, 4))],
        [tensor([8]), ('obs', randn(2, 4))],
    ]
    adv_hi = [[('adv', torch.full((1, 1), 0.9))] for _ in range(3)]
    adv_lo = [[('adv', torch.full((1, 1), -1.0))] for _ in range(3)]

    ctxs_many = model.prefill_many(prompts_a, cache_uncond = True)
    ctxs_each = [model.prefill(p, cache_uncond = True) for p in prompts_a]

    for cm, ce in zip(ctxs_many, ctxs_each):
        assert cm.seq_len == ce.seq_len and cm.tokens_seen == ce.tokens_seen
        assert torch.allclose(cm.cache, ce.cache, atol = 1e-5)
        assert torch.allclose(cm.uncond_cache, ce.uncond_cache, atol = 1e-5)
        assert torch.allclose(cm.last_logits, ce.last_logits, atol = 1e-5)

    ext_many = model.extend_prefill_many(ctxs_many, adv_hi, uncond_prompts = adv_lo, force_modality_at_start = ('action', (1,)))
    ext_each = [
        model.extend_prefill(ce, ah, uncond_prompt = al, force_modality_at_start = ('action', (1,)))
        for ce, ah, al in zip(ctxs_each, adv_hi, adv_lo)
    ]

    for em, ee in zip(ext_many, ext_each):
        assert em.seq_len == ee.seq_len and em.tokens_seen == ee.tokens_seen
        assert torch.allclose(em.cache, ee.cache, atol = 1e-5)
        assert torch.allclose(em.uncond_cache, ee.uncond_cache, atol = 1e-5)
        assert torch.allclose(em.last_logits, ee.last_logits, atol = 1e-5)

    # 2. zero-prefix-recompute `velocity_guide_fn(..., prefilled = ...)` matches uncached `forward_learned_tokens`
    #    both when auto-prefilled (`prefilled = None`) and when extending explicit `prefilled` contexts
    noise = randn(1, 3)

    def uncached_guide(x, v, t, *, batch_indices):
        clean_a = (x + (1. - t) * v).detach().requires_grad_(True)
        q_toks = model.forward_learned_tokens(
            [[*prompts_a[i], ('action', a), 'q'] for i, a in zip(batch_indices, clean_a)]
        )['q']
        q_sum = torch.stack(q_toks).sum()
        return v + 0.25 * torch.autograd.grad(q_sum, clean_a)[0]

    seen_prefilled = []

    def cached_guide(x, v, t, *, prefilled):
        seen_prefilled.append(len(prefilled))
        clean_a = (x + (1. - t) * v).detach().requires_grad_(True)
        q_toks = model.forward_learned_tokens(
            [[('action', a), 'q'] for a in clean_a],
            prefilled = prefilled,
        )['q']
        q_sum = torch.stack(q_toks).sum()
        return v + 0.25 * torch.autograd.grad(q_sum, clean_a)[0]

    common_kw = dict(
        max_length = 0,
        force_modality_at_start = ('action', (1,)),
        init_modality_noise = noise,
        modality_steps = 4,
        cfg_scale = 2.0,
        return_without_prompt = True,
        return_unprocessed_modalities = True,
        show_pbar = False,
    )

    ref_many = model.sample_many(prompts_a, velocity_guide_fn = uncached_guide, **common_kw)
    auto_many = model.sample_many(prompts_a, velocity_guide_fn = cached_guide, **common_kw)
    pref_many = model.sample_many(prefilled = ctxs_many, velocity_guide_fn = cached_guide, **common_kw)
    one_auto = model.sample_one(
        prompts_a[1],
        velocity_guide_fn = cached_guide,
        **{k: v for k, v in common_kw.items() if k != 'show_pbar'},
    )

    assert seen_prefilled and all(n in (1, 3) for n in seen_prefilled)
    for i in range(3):
        assert torch.allclose(auto_many[i][0].tensor, ref_many[i][0].tensor, atol = 1e-4)
        assert torch.allclose(pref_many[i][0].tensor, ref_many[i][0].tensor, atol = 1e-4)
    assert torch.allclose(one_auto[0].tensor, ref_many[1][0].tensor, atol = 1e-4)


@pytest.mark.parametrize('block_causal', (True, False))
@pytest.mark.parametrize('model_output_clean', (False, True))
@pytest.mark.parametrize('modality_processing', ('auto', 'flat', 'naive'))
def test_dual_timestep_self_flow(block_causal: bool, model_output_clean: bool, modality_processing: str):
    torch.manual_seed(37)

    model = Transfusion(
        num_text_tokens = 16,
        block_causal = block_causal,
        model_output_clean = model_output_clean,
        modality_processing = modality_processing,
        prob_uncond = 0.2,
        modalities = dict(
            audio = Modality(dim_latent = 4, default_shape = (8,), num_dim = 1, add_pos_emb = True, normalize_latent = True),
            image = Modality(dim_latent = 6, channel_first = True, default_shape = (4, 4), num_dim = 2, add_pos_emb = True, normalize_latent = True),
        ),
        transformer = dict(dim = 24, depth = 4, heads = 2, dim_head = 12),
    )

    wrapper = SelfMaskedRepTraining(
        model,
        use_dual_timestep = True,
        dual_timestep_mask_ratio = 0.25,
        dual_timestep_prob = 1.0,
        rep_loss_weight = 0.5,
    )

    # heterogeneous shapes across samples exercise both stacked and flat_packed execution paths
    batch = [
        [tensor([1, 2]), ('audio', randn(8, 4)), ('image', randn(6, 4, 4))],
        [tensor([3, 4, 5]), ('image', randn(6, 3, 4)), ('audio', randn(6, 4))],
    ]

    # capture times_cond passed to student and teacher transformers
    seen_times = []
    h_s = model.transformer.register_forward_pre_hook(lambda m, a, kw: seen_times.append(('student', kw['times'].detach().clone())), with_kwargs = True)
    h_t = wrapper.teacher.ema_model.transformer.register_forward_pre_hook(lambda m, a, kw: seen_times.append(('teacher', kw['times'].detach().clone())), with_kwargs = True)
    try:
        total_loss, (student_loss, self_flow_loss) = wrapper(batch)
    finally:
        h_s.remove()
        h_t.remove()

    total_loss.backward()
    wrapper.update_teacher()

    assert torch.isfinite(total_loss) and torch.isfinite(student_loss) and torch.isfinite(self_flow_loss)
    assert len(seen_times) == 2 and seen_times[0][0] == 'student' and seen_times[1][0] == 'teacher'

    s_t, t_t = seen_times[0][1], seen_times[1][1]
    assert s_t.shape == t_t.shape
    # teacher timesteps must be >= student timesteps everywhere on the noisy continuous tokens (0 -> 1 cleaner convention)
    assert (t_t >= s_t - 1e-6).all()
    # student must exhibit genuinely heterogeneous per-token timesteps (dual-timestep asymmetry)
    assert (t_t - s_t).abs().max() > 1e-3

    # Welford normalizer buffers stayed synced between student and teacher on step 1
    for s_norm, t_norm in zip(model.modality_normalizers, wrapper.teacher.ema_model.modality_normalizers):
        assert torch.allclose(s_norm.mean, t_norm.mean) and torch.allclose(s_norm.var, t_norm.var)

    # align_masked_only = True also runs cleanly
    wrapper_masked = SelfMaskedRepTraining(model, use_dual_timestep = True, align_masked_only = True, rep_loss_weight = 0.5)
    loss_m, _ = wrapper_masked(batch)
    loss_m.backward()
    assert torch.isfinite(loss_m)


def test_per_token_times_and_masked_inpainting():
    torch.manual_seed(41)

    model = Transfusion(
        num_text_tokens = 0,
        dim_latent = 4,
        channel_first_latent = True,
        modality_default_shape = (4, 4),
        modality_num_dim = 2,
        add_pos_emb = True,
        odeint_kwargs = dict(method = 'euler'),
        transformer = dict(dim = 16, depth = 2, heads = 2, dim_head = 8),
    )

    imgs = randn(2, 4, 4, 4)
    tok_times = torch.rand(2, 4, 4)
    loss = model.forward_modality(imgs, times = tok_times)
    loss.backward()
    assert torch.isfinite(loss)

    # SelfMaskedRepTraining on pure continuous tensor (forward_modality)
    sf = SelfMaskedRepTraining(model, use_dual_timestep = True, rep_loss_weight = 0.5)
    sf_loss, (_, rep_loss) = sf(imgs)
    sf_loss.backward()
    assert torch.isfinite(sf_loss) and torch.isfinite(rep_loss)

    # zero-shot masked inpainting preserves known region exactly while generating unknown region
    model.eval()
    known_mask = torch.zeros(4, 4, dtype = torch.bool)
    known_mask[:2, :] = True
    out = model.generate_modality_only(
        modality_steps = 4,
        known_modality = imgs,
        known_mask = known_mask,
        return_unprocessed_modalities = True,
    )
    assert out.shape == imgs.shape
    assert torch.allclose(out[:, :, :2, :], imgs[:, :, :2, :], atol = 1e-5)
    assert not torch.allclose(out[:, :, 2:, :], imgs[:, :, 2:, :], atol = 1e-3)


@pytest.mark.parametrize('block_causal', (True, False))
@pytest.mark.parametrize('modality_processing', ('auto', 'naive'))
def test_self_flow_single_modality_selection(block_causal: bool, modality_processing: str):
    torch.manual_seed(53)

    model = Transfusion(
        num_text_tokens = 10,
        block_causal = block_causal,
        modality_processing = modality_processing,
        modalities = dict(
            order = Modality(num_tokens = 3, default_shape = (3,), num_dim = 1),
            audio = Modality(dim_latent = 2, default_shape = (16,), num_dim = 1, add_pos_emb = True, normalize_latent = True),
            image = Modality(dim_latent = 16, channel_first = True, default_shape = (7, 7), num_dim = 2, add_pos_emb = True, normalize_latent = True),
        ),
        transformer = dict(dim = 24, depth = 4, heads = 2, dim_head = 12),
    )

    # enable Self-Flow ONLY on 'image' (leaving 'audio' on standard uniform-t flow matching)
    wrapper = SelfMaskedRepTraining(
        model,
        modalities = 'image',
        dual_timestep_mask_ratio = 0.25,
        rep_loss_weight = 0.5,
    )

    batch = [
        [('order', tensor([0, 1, 2])), tensor([3]), ('audio', randn(16, 2)), ('image', randn(16, 7, 7))],
        [('order', tensor([0, 1, 2])), tensor([7]), ('audio', randn(16, 2)), ('image', randn(16, 7, 7))],
    ]

    seen_times = []
    h_s = model.transformer.register_forward_pre_hook(lambda m, a, kw: seen_times.append(kw['times'].detach().clone()), with_kwargs = True)
    h_t = wrapper.teacher.ema_model.transformer.register_forward_pre_hook(lambda m, a, kw: seen_times.append(kw['times'].detach().clone()), with_kwargs = True)

    seen_align = []
    orig_loss_fn = wrapper.loss_fn
    def capture_loss(pred, target):
        seen_align.append(pred.shape[0])
        return orig_loss_fn(pred, target)
    wrapper.loss_fn = capture_loss

    try:
        total_loss, (student_loss, self_flow_loss) = wrapper(batch)
    finally:
        h_s.remove()
        h_t.remove()

    total_loss.backward()
    wrapper.update_teacher()

    assert torch.isfinite(total_loss) and torch.isfinite(self_flow_loss)
    # alignment tokens must be strictly the 2 * 49 = 98 'image' tokens (0 'audio' tokens!)
    assert seen_align == [2 * 49]

    s_t, t_t = seen_times
    if block_causal:
        # noisy Z stream is the trailing 16 (audio) + 49 (image) = 65 tokens
        s_aud, t_aud = s_t[:, -65:-49], t_t[:, -65:-49]
        s_img, t_img = s_t[:, -49:], t_t[:, -49:]
    else:
        # extract the 16 audio and 49 image non-zero timestep positions dynamically
        nz = (t_t[0] > 0).nonzero(as_tuple = False).squeeze(-1)
        assert nz.numel() == 16 + 49
        aud_idx, img_idx = nz[:16], nz[16:]
        s_aud, t_aud = s_t[:, aud_idx], t_t[:, aud_idx]
        s_img, t_img = s_t[:, img_idx], t_t[:, img_idx]

    # 'audio' stays 100% uniform & identical across student and teacher
    assert torch.allclose(s_aud, t_aud, atol = 1e-6)
    assert (s_aud.max(dim = -1).values - s_aud.min(dim = -1).values).max().item() < 1e-6

    # 'image' gets heterogeneous dual-timestep on student and cleaner uniform timestep on teacher
    assert (t_img >= s_img - 1e-6).all()
    assert (t_img - s_img).abs().max() > 1e-3
    assert (t_img.max(dim = -1).values - t_img.min(dim = -1).values).max().item() < 1e-6

    # pair batch missing the active Self-Flow modality ('image') cleanly yields zero rep loss
    pair_no_img = [
        [('order', tensor([0, 1])), tensor([3]), ('audio', randn(16, 2))],
        [('order', tensor([1, 0])), ('audio', randn(16, 2)), tensor([7])],
    ]
    pair_loss, (_, pair_rep) = wrapper(pair_no_img)
    pair_loss.backward()
    assert torch.isfinite(pair_loss) and pair_rep.item() == 0.

    # both modalities via 'all' / tuple / per-modality mask_ratio dict
    for sf_kw in (
        dict(modalities = 'all'),
        dict(modalities = ('audio', 'image')),
        dict(dual_timestep_mask_ratio = dict(image = 0.25, audio = 0.5)),
    ):
        w = SelfMaskedRepTraining(model, **sf_kw)
        loss_both, (_, rep_both) = w(batch)
        loss_both.backward()
        assert torch.isfinite(loss_both) and torch.isfinite(rep_both)

    # unknown / non-continuous modality raises
    with pytest.raises(AssertionError):
        SelfMaskedRepTraining(model, modalities = 'order')


def test_logit_normal_time_dist():
    custom = LogitNormal(mean = 0., std = 1.)
    assert isinstance(custom, torch.distributions.Distribution)
    assert custom.sample((4,)).shape == (4,)
    assert torch.isfinite(custom.log_prob(tensor(0.3)))
    assert logit_normal_time_dist((4,)).shape == (4,)

    # model_output_clean defaults unspecified modalities to LogitNormal(-0.8, 0.8); Modality.time_dist wins
    model = Transfusion(
        num_text_tokens = 12,
        model_output_clean = True,
        modality_time_dist = dict(a = logit_normal_time_dist),
        modalities = dict(
            a = Modality(dim_latent = 6, default_shape = (3,), num_dim = 1),
            b = Modality(dim_latent = 4, default_shape = (2,), num_dim = 1),
            c = Modality(dim_latent = 4, default_shape = (2,), num_dim = 1, time_dist = custom),
        ),
        transformer = dict(dim = 24, depth = 1, dim_head = 12, heads = 2),
    )
    assert model.modality_time_dists == (logit_normal_time_dist, LogitNormal(-0.8, 0.8), custom)

    legacy = Transfusion(
        num_text_tokens = 12,
        dim_latent = (6, 4),
        modality_default_shape = ((3,), (2,)),
        modality_time_dist = (custom, logit_normal_time_dist),
        transformer = dict(dim = 24, depth = 1, dim_head = 12, heads = 2),
    )
    assert legacy.modality_time_dists == (custom, logit_normal_time_dist)

    batch = [[tensor([1, 2]), ('a', randn(3, 6)), ('b', randn(2, 4)), ('c', randn(2, 4))]]
    assert torch.isfinite(model(batch))


def test_model_output_clean_latent_space_parity():
    torch.manual_seed(0)

    model = Transfusion(
        num_text_tokens = 12,
        model_output_clean = True,
        prob_uncond = 0.,
        reconstruction_loss_weight = 0.1,
        modalities = dict(
            a = Modality(dim_latent = 6, default_shape = (3,), num_dim = 1, add_pos_emb = True),
            b = Modality(dim_latent = 4, channel_first = True, default_shape = (2, 2), num_dim = 2, add_pos_emb = True),
        ),
        transformer = dict(dim = 24, depth = 1, dim_head = 12, heads = 2),
    ).eval()

    # nonzero output bias exercises latent-space clean -> flow conversion
    for proj in model.model_to_latent_projs:
        for layer in proj.modules():
            if isinstance(layer, nn.Linear) and exists(layer.bias):
                nn.init.constant_(layer.bias, 0.35)

    batch = [
        [tensor([1, 2]), ('a', randn(3, 6)), tensor([3]), ('b', randn(4, 2, 2))],
        [tensor([4, 5]), ('a', randn(2, 6)), ('b', randn(4, 2, 2)), tensor([6])],
    ]
    times = tensor([[0.3, 0.75], [0.55, 0.85]])

    for block_causal in (False, True):
        strategy_losses = []

        for strategy in ('naive', 'grouped', 'flat', 'hybrid', 'auto'):
            candidate = deepcopy(model)
            candidate.block_causal = block_causal
            candidate.modality_processing = strategy

            with patch('torch.randn_like', side_effect = torch.zeros_like):
                loss = candidate(batch, times = times)

            loss.backward()
            strategy_losses.append(loss.item())

        ref_loss, *other_losses = strategy_losses
        assert all(abs(other - ref_loss) < 1e-4 for other in other_losses)

    modality_loss = model(randn(2, 3, 6), modality_type = 'a')
    modality_loss.backward()
    assert torch.isfinite(modality_loss)

    prompt = [tensor([1, 2])]
    sample_kwargs = dict(
        force_modality_at_start = ('b', (2, 2)),
        init_modality_noise = randn(4, 4),
        max_length = 4,
        modality_steps = 4,
        cfg_scale = 2.0,
        return_without_prompt = True
    )

    sampled_no_cache = model.sample_one(prompt, cache_kv = False, **sample_kwargs)[0].tensor
    sampled_cached = model.sample_one(prompt, cache_kv = True, **sample_kwargs)[0].tensor
    assert torch.allclose(sampled_no_cache, sampled_cached, atol = 1e-5)


def test_self_flow_edge_cases_and_uniform_chunk_layout():
    import transfusion_pytorch.attn_rules as ar

    # 1. SelfMaskedRepTraining syncs uninitialized WelfordNormalizer whose buffer shape changes on first step
    m_norm = Transfusion(
        num_text_tokens = 12,
        modalities = dict(img = Modality(dim_latent = 8, default_shape = (2, 2), normalize_latent = WelfordNormalizer(dim = -1))),
        transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2),
    )
    sf_norm = SelfMaskedRepTraining(m_norm)
    loss, _ = sf_norm([[randint(0, 12, (4,)), ('img', randn(2, 2, 8))] for _ in range(2)])
    loss.backward()
    assert torch.isfinite(loss)

    # 2. text-only batch under dual-timestep Self-Flow yields zero rep loss (never aligns text tokens)
    m_txt = Transfusion(
        num_text_tokens = 12,
        dim_latent = 8,
        modality_default_shape = (2, 2),
        transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2),
    )
    sf_txt = SelfMaskedRepTraining(m_txt)
    _, (_, rep_loss) = sf_txt([[randint(0, 12, (5,))], [randint(0, 12, (4,))]])
    assert rep_loss.item() == 0.0

    # 3. UNet (per_token=False) with dual_prob=0 and align_masked_only=True yields zero rep loss
    m_unet = Transfusion(
        num_text_tokens = 8,
        dim_latent = 4,
        channel_first_latent = True,
        modality_default_shape = (4, 4),
        pre_post_transformer_enc_dec = (
            nn.Conv2d(4, 16, 3, 2, 1),
            nn.ConvTranspose2d(16, 4, 3, 2, 1, output_padding = 1),
        ),
        transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2),
    )
    sf_unet = SelfMaskedRepTraining(m_unet, dual_timestep_prob = 0.0, align_masked_only = True)
    _, (_, unet_rep) = sf_unet([[randint(0, 8, (4,)), (0, randn(4, 4, 4))] for _ in range(2)])
    assert unet_rep.item() == 0.0

    # 4. block_causal=False + Self-Flow keeps withheld context prompt clean (t = 1.0) across strategies
    for strat in ('auto', 'flat', 'naive'):
        m_ctx = Transfusion(
            num_text_tokens = 12,
            dim_latent = 8,
            modality_default_shape = (2, 2),
            block_causal = False,
            prob_uncond = 0.,
            modality_processing = strat,
            transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2),
        )
        sf_ctx = SelfMaskedRepTraining(m_ctx)
        seen_times = []
        h = m_ctx.transformer.register_forward_pre_hook(lambda mod, a, kw: seen_times.append(kw['times'].detach().clone()), with_kwargs = True)
        try:
            sf_ctx([[randint(0, 12, (3,)), (0, randn(2, 2, 8), 0.), (0, randn(2, 2, 8))]])
        finally:
            h.remove()

        t = seen_times[0][0]
        nz = (t > 0).nonzero(as_tuple = False).squeeze(-1)
        first_img_t = t[nz[:4]]
        assert torch.allclose(first_img_t, torch.ones_like(first_img_t))

    # 5. default-rules MoT bypasses chunk stream entirely; custom-rules MoT hits O(1) uniform chunk layout fast path
    called = []
    orig_uniform = ar.is_uniform_chunk_layout

    def spy_uniform(*a, **kw):
        res = orig_uniform(*a, **kw)
        called.append(res)
        return res

    ar.is_uniform_chunk_layout = spy_uniform
    try:
        m_mot = Transfusion(
            num_text_tokens = 8,
            modalities = dict(img = Modality(dim_latent = 4, default_shape = (2, 2), expert = True)),
            transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
        )
        m_mot([[randint(0, 8, (4,)), ('img', randn(2, 2, 4))] for _ in range(4)])
        assert called == []

        m_mot_rules = Transfusion(
            num_text_tokens = 8,
            modalities = dict(
                img = Modality(dim_latent = 4, default_shape = (2, 2), expert = True),
                cls = Modality(num_learned_tokens = 1, attend_to = ('text', 'img'), expert = True),
            ),
            transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
        )
        m_mot_rules([[randint(0, 8, (4,)), ('img', randn(2, 2, 4)), 'cls'] for _ in range(4)], return_learned_tokens = True)
    finally:
        ar.is_uniform_chunk_layout = orig_uniform

    assert called and called[0] is True


def test_attn_plan_validation_dense_broadcast_and_backend_fallback():
    from transfusion_pytorch.triton_transfusion_attention import TransfusionAttnPlan, normalize_attn_bias

    # 1. from_dense broadcasts 2D, (1, Q, K), and (1, H, Q, K) masks cleanly with (B, K) key_mask
    km = randint(0, 2, (3, 12)).bool()
    am2 = randint(0, 2, (10, 12)).bool()
    p2 = TransfusionAttnPlan.from_dense(attn_mask = am2, key_mask = km)
    assert torch.equal(p2.dense_mask.bool(), am2[None, :, :] & km[:, None, :])

    am3 = randint(0, 2, (1, 10, 12)).bool()
    p3 = TransfusionAttnPlan.from_dense(attn_mask = am3, key_mask = km)
    assert torch.equal(p3.dense_mask.bool(), am3 & km[:, None, :])

    am4 = randint(0, 2, (1, 2, 10, 12)).bool()
    p4 = TransfusionAttnPlan.from_dense(attn_mask = am4, key_mask = km)
    assert torch.equal(p4.dense_mask.bool(), am4 & km[:, None, None, :])

    # 2. plan.validate & normalize_attn_bias reject mismatched shapes before launching GPU kernels
    with pytest.raises(AssertionError):
        TransfusionAttnPlan.from_row_end(torch.ones(2, 99, dtype = torch.int32)).validate(2, 4, 16, 16)

    with pytest.raises(AssertionError):
        TransfusionAttnPlan.from_dense(key_mask = torch.ones(2, 99, dtype = torch.bool)).validate(2, 4, 16, 16)

    with pytest.raises(AssertionError):
        normalize_attn_bias(randn(99, 16), 1, 2, 16, 16, torch.device('cpu'))

    if not is_mps_transfusion_available():
        return

    dev = torch.device('mps')

    # 3. MPS backend gracefully falls back when Self-Flow enables asymmetric dropout or dim_head > 256
    m_mps = Transfusion(
        num_text_tokens = 12,
        dim_latent = 8,
        modality_default_shape = (2, 2),
        transformer = dict(dim = 32, depth = 2, dim_head = 16, heads = 2, attn_backend = 'mps'),
    ).to(dev)
    sf_mps = SelfMaskedRepTraining(m_mps, use_asymmetric_dropout = True, student_dropout_rate = 0.1, teacher_dropout_rate = 0.0).to(dev)
    loss_sf, _ = sf_mps([[randint(0, 12, (4,), device = dev), (0, randn(2, 2, 8, device = dev))] for _ in range(2)])
    loss_sf.backward()
    assert torch.isfinite(loss_sf)

    m_big = Transfusion(
        num_text_tokens = 12,
        dim_latent = 8,
        modality_default_shape = (2, 2),
        transformer = dict(dim = 32, depth = 1, dim_head = 264, heads = 1, attn_backend = 'mps'),
    ).to(dev)
    loss_big = m_big([[randint(0, 12, (4,), device = dev), (0, randn(2, 2, 8, device = dev))]])
    loss_big.backward()
    assert torch.isfinite(loss_big)

    # 4. MPS return_lse is differentiable (fwd + bwd w.r.t. lse), and handles C=64/128 bit boundaries + N_q > N_k causal
    q = (randn(2, 2, 40, 32, device = dev) * 0.5).requires_grad_()
    k = (randn(2, 2, 16, 32, device = dev) * 0.5).requires_grad_()
    v = (randn(2, 2, 16, 32, device = dev) * 0.5).requires_grad_()
    out, lse = mps_transfusion_attention(q, k, v, causal = True, softclamp_value = 30., return_lse = True)
    assert lse.requires_grad

    i = torch.arange(40, device = dev)[:, None]
    j = torch.arange(16, device = dev)[None, :]
    cm = (j <= i + (16 - 40))[None, None]
    qr, kr, vr = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ref, ref_lse = _ref_attention(qr, kr, vr, mask = cm, softclamp_value = 30., return_lse = True)
    assert allclose(out, ref, atol = 1e-3, rtol = 1e-3)
    valid_rows = isfinite(ref_lse)
    assert allclose(lse[valid_rows], ref_lse[valid_rows], atol = 1e-3, rtol = 1e-3)

    w_o, w_l = randn(out.shape, device = dev), randn(lse.shape, device = dev)
    grads_mps = autograd.grad((out * w_o).sum() + (lse[valid_rows] * w_l[valid_rows]).sum(), (q, k, v))
    grads_ref = autograd.grad((ref * w_o).sum() + (ref_lse[valid_rows] * w_l[valid_rows]).sum(), (qr, kr, vr))
    for gm, gr in zip(grads_mps, grads_ref):
        assert allclose(gm, gr, atol = 2e-3, rtol = 2e-3)

    for num_chunks in (64, 128):
        qc = (randn(2, 2, 48, 32, device = dev) * 0.5).requires_grad_()
        kc = (randn(2, 2, 48, 32, device = dev) * 0.5).requires_grad_()
        vc = (randn(2, 2, 48, 32, device = dev) * 0.5).requires_grad_()
        tok_cid = randint(0, num_chunks, (2, 48), device = dev, dtype = torch.int32)
        tok_cid[:, 0] = num_chunks - 1
        tok_role = torch.full((2, 48), ROLE_BIDIR, device = dev, dtype = torch.int32)
        c_attn = randint(0, 2, (2, num_chunks, num_chunks), device = dev).bool()
        c_attn[:, :, num_chunks - 1] = True
        c_attn[:, num_chunks - 1, :] = True
        ref_m = build_chunk_dense_attn_mask(tok_cid, tok_role, c_attn)[:, None]
        out_c = mps_transfusion_attention(qc, kc, vc, tok_chunk_id = tok_cid, tok_role = tok_role, chunk_attn = c_attn)
        ref_c = _ref_attention(qc.detach(), kc.detach(), vc.detach(), mask = ref_m)
        assert torch.allclose(out_c, ref_c, atol = 1e-3, rtol = 1e-3)


def test_welford_combine_zero_counts_and_state_dict_reshape():
    torch.manual_seed(0)

    count, mean, m2 = welford_combine(tensor(0.), tensor([0.]), tensor([0.]), tensor(0.), tensor([0.]), tensor([0.]))
    assert torch.isfinite(mean).all() and torch.isfinite(m2).all() and count.item() == 0.

    norm = WelfordNormalizer(dim = -1)
    norm.update(randn(4, 3, 6))
    saved_mean = norm.mean.clone()

    norm.freeze()
    norm.normalize(randn(2, 6))
    assert exists(norm._frozen_stats_cache)

    norm.unfreeze()
    assert not exists(norm._frozen_stats_cache)

    loaded = WelfordNormalizer(data_shape = (3, 6), dim = -1)
    loaded.load_state_dict(norm.state_dict())
    assert torch.allclose(loaded.mean, saved_mean)

    count_before = loaded.count.item()
    loaded.update(randn(2, 6))
    assert loaded.count.item() == count_before + 2.
    assert loaded.mean.shape == (1, 6)

def test_self_masked_rep_training_teacher_params_encoder_and_dropout():
    torch.manual_seed(0)

    encoder_calls = [0]

    class CountingEncoder(nn.Module):
        def forward(self, x):
            encoder_calls[0] += 1
            return x

    model = Transfusion(
        num_text_tokens = 12,
        modalities = dict(
            img = Modality(dim_latent = 8, default_shape = (2, 2), encoder = CountingEncoder()),
            cls = Modality(num_learned_tokens = 2)
        ),
        transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2, dropout = 0.15),
    )
    trainer = SelfMaskedRepTraining(
        model,
        use_asymmetric_dropout = True,
        student_dropout_rate = 0.25,
        teacher_dropout_rate = 0.05
    )

    assert all(not name.startswith('teacher') for name, _ in trainer.named_parameters())

    batch = [[randint(0, 12, (4,)), ('img', randn(2, 2, 8)), 'cls'] for _ in range(2)]
    loss, _ = trainer(batch, return_breakdown = True, return_learned_tokens = True)
    loss.backward()

    assert torch.isfinite(loss)
    assert encoder_calls[0] == 1, f'expected frozen encoder to run once across student+teacher, got {encoder_calls[0]}'
    assert all(module.p == 0.15 for module in model.modules() if isinstance(module, nn.Dropout))

def test_attention_residual_fast_matches_stacked_reference():
    torch.manual_seed(0)

    attn_res = AttentionResidual(dim = 16)
    hiddens = [randn(2, 6, 16, requires_grad = True) for _ in range(4)]
    out_fast = attn_res(hiddens)
    out_fast.sum().backward()
    grads_fast = [h.grad.clone() for h in hiddens]

    ref = deepcopy(attn_res)
    ref_hiddens = [h.detach().clone().requires_grad_(True) for h in hiddens]
    stacked = torch.stack(ref_hiddens, dim = 2)
    keys = ref.norm_keys(stacked)
    sim = torch.einsum('b n l d, d -> b n l', keys, ref.pseudo_queries) * ref.scale
    out_ref = torch.einsum('b n l, b n l d -> b n d', sim.softmax(dim = -1), stacked)
    out_ref.sum().backward()

    assert torch.allclose(out_fast, out_ref, atol = 1e-5)
    for grad_fast, ref_h in zip(grads_fast, ref_hiddens):
        assert torch.allclose(grad_fast, ref_h.grad, atol = 1e-5)

@pytest.mark.parametrize('dim,heads', ((16, 1), (16, 2), (16, 4), (24, 3), (16, 16)))
def test_multihead_attention_residual_matches_reference(dim, heads):
    torch.manual_seed(0)

    attn_res = AttentionResidual(dim = dim, heads = heads)
    assert attn_res.pseudo_queries.shape == ((dim,) if heads == 1 else (heads, dim))

    # list input (forward_fast) vs vit-pytorch-style einsum reference
    hiddens = [randn(2, 5, dim, requires_grad = True) for _ in range(4)]
    dy = randn(2, 5, dim)
    out_fast = attn_res(hiddens)
    (out_fast * dy).sum().backward()
    grads_fast = [h.grad.clone() for h in hiddens]
    q_grad_fast = attn_res.pseudo_queries.grad.clone()
    g_grad_fast = attn_res.norm_keys.gamma.grad.clone()

    ref = deepcopy(attn_res)
    ref.zero_grad()
    ref_hiddens = [h.detach().clone().requires_grad_(True) for h in hiddens]
    stacked = torch.stack(ref_hiddens, dim = 2)
    keys = ref.norm_keys(stacked)
    q = ref.pseudo_queries.unsqueeze(0) if heads == 1 else ref.pseudo_queries
    sim = torch.einsum('b n l d, h d -> b n h l', keys, q) * ref.scale
    vals = stacked.unflatten(-1, (heads, dim // heads))
    out_ref = torch.einsum('b n h l, b n l h c -> b n h c', sim.softmax(dim = -1), vals).flatten(-2)
    (out_ref * dy).sum().backward()

    assert torch.allclose(out_fast, out_ref, atol = 1e-5)
    assert torch.allclose(q_grad_fast, ref.pseudo_queries.grad, atol = 1e-5)
    assert torch.allclose(g_grad_fast, ref.norm_keys.gamma.grad, atol = 1e-5)
    for gf, rh in zip(grads_fast, ref_hiddens):
        assert torch.allclose(gf, rh.grad, atol = 1e-5)

    # stacked tensor input (..., K, D)
    attn_res.zero_grad()
    stacked_in = torch.stack([h.detach().clone() for h in hiddens], dim = 2).requires_grad_(True)
    out_tensor = attn_res(stacked_in)
    (out_tensor * dy).sum().backward()
    assert torch.allclose(out_tensor, out_ref, atol = 1e-5)
    assert torch.allclose(attn_res.pseudo_queries.grad, ref.pseudo_queries.grad, atol = 1e-5)
    assert torch.allclose(stacked_in.grad, torch.stack([rh.grad for rh in ref_hiddens], dim = 2), atol = 1e-5)

def test_transformer_and_transfusion_multihead_attn_res():
    with pytest.raises(AssertionError):
        AttentionResidual(dim = 16, heads = 3)
    with pytest.raises(AssertionError):
        Transformer(dim = 16, depth = 2, heads = 2, dim_head = 8, attn_res_heads = 3)

    torch.manual_seed(0)
    model = Transfusion(
        num_text_tokens = 12,
        dim_latent = 8,
        channel_first_latent = False,
        modality_default_shape = (2, 2),
        modality_experts = True,
        transformer = dict(dim = 32, depth = 3, heads = 4, dim_head = 8, attn_res_heads = 4, flash = False),
    )
    assert all(
        ar.heads == 4 and ar.pseudo_queries.shape == (4, 32)
        for _, _, _, ar_list in model.transformer.layers
        for ar in ar_list
    )
    batch = [[torch.randint(0, 12, (4,)), randn(2, 2, 8)] for _ in range(2)]
    loss = model(batch)
    loss.backward()
    for _, _, _, ar_list in model.transformer.layers:
        for ar in ar_list:
            assert ar.pseudo_queries.grad is not None and ar.pseudo_queries.grad.abs().sum() > 0

def test_transformer_causal_mask_with_kv_cache_blocks_future_leakage():
    torch.manual_seed(0)

    transformer = Transformer(dim = 16, depth = 2, heads = 2, dim_head = 8).eval()
    prefix = randn(1, 4, 16)
    _, kv_cache = transformer(prefix, causal_mask = True, return_kv_cache = True)

    suffix_a = randn(1, 3, 16)
    suffix_b = suffix_a.clone()
    suffix_b[:, 1:] = randn(1, 2, 16)

    out_a = transformer(suffix_a, causal_mask = True, cache = kv_cache, decode_length = 3)
    out_b = transformer(suffix_b, causal_mask = True, cache = kv_cache, decode_length = 3)
    assert torch.allclose(out_a[:, 0], out_b[:, 0], atol = 1e-5)

def test_modality_integer_expert_zero_creates_separate_expert():
    model = Transfusion(
        num_text_tokens = 8,
        modalities = dict(img = Modality(dim_latent = 4, default_shape = (2, 2), expert = 0)),
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    )
    assert model.num_experts == 2

def test_chunk_attn_rules_attended_by_and_cross_attn_none():
    model = Transfusion(
        num_text_tokens = 8,
        modalities = dict(
            img = Modality(dim_latent = 4, default_shape = (2, 2)),
            cls = Modality(num_learned_tokens = 1)
        ),
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    )

    metas = [
        ChunkMeta(attn_mod_id = 0, kind = 'text', user_chunk_idx = 0),
        ChunkMeta(attn_mod_id = model.attn_mod_key_to_id['cls'], kind = 'learned', spec = ChunkAttnSpec(attended_by = 'img'), user_chunk_idx = 1),
        ChunkMeta(attn_mod_id = 0, kind = 'text', spec = ChunkAttnSpec(attend_to = 'all'), user_chunk_idx = 2),
        ChunkMeta(attn_mod_id = model.attn_mod_key_to_id['img'], kind = 'continuous', spec = ChunkAttnSpec(cross_attn = 'none'), user_chunk_idx = 3),
    ]
    matrix = build_sample_chunk_attn(metas, model._effective_attn_rules_cpu(), model.attn_mod_key_to_id, model._attn_cross_levels)

    assert not matrix[2, 1].item() # text attend_to='all' must not override cls attended_by='img'
    assert not matrix[3, 0].item() and not matrix[3, 2].item() # cross_attn='none' blocks cross-chunk

def test_forward_text_and_discrete_accept_bare_kv_cache():
    torch.manual_seed(0)

    model = Transfusion(
        num_text_tokens = 8,
        modalities = dict(tok = Modality(num_tokens = 6, default_shape = (3,), num_dim = 1)),
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    ).eval()

    _, (text_kv, _) = model.forward_text(randint(0, 8, (1, 4)), return_loss = False, return_kv_cache = True)
    text_logits = model.forward_text(randint(0, 8, (1, 1)), return_loss = False, cache = text_kv)
    assert text_logits.shape[:2] == (1, 1)

    _, (discrete_kv, _) = model.forward_discrete(randint(0, 6, (1, 3)), modality_type = 'tok', return_loss = False, return_kv_cache = True)
    discrete_logits = model.forward_discrete(randint(0, 6, (1, 1)), modality_type = 'tok', return_loss = False, cache = discrete_kv)
    assert discrete_logits.shape[:2] == (1, 1)

def test_standard_mot_compiled_matches_naive():
    torch.manual_seed(0)

    model_compiled = Transfusion(
        num_text_tokens = 12,
        modalities = dict(img = Modality(dim_latent = 4, default_shape = (2, 2), expert = True)),
        block_causal = True,
        prob_uncond = 0.,
        transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2),
    ).eval()
    model_naive = deepcopy(model_compiled)
    model_naive.modality_processing = 'naive'

    batch = [[randint(0, 12, (4,)), ('img', randn(2, 2, 4))] for _ in range(2)]
    times = tensor([[0.3], [0.7]])

    with patch('torch.randn_like', side_effect = torch.zeros_like):
        assert torch.allclose(model_compiled(batch, times = times), model_naive(batch, times = times), atol = 1e-5)

@pytest.mark.parametrize('method', ('euler', 'midpoint', 'rk4', 'dopri5'))
def test_single_step_ode_sampling(method):
    torch.manual_seed(0)

    model = Transfusion(
        num_text_tokens = 8,
        dim_latent = 4,
        modality_default_shape = (2, 2),
        odeint_kwargs = dict(method = method),
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    ).eval()

    generated = model.generate_modality_only(batch_size = 2, modality_steps = 1)
    assert generated.shape == (2, 2, 2, 4) and torch.isfinite(generated).all()

    sampled = model.sample_many(
        [randint(0, 8, (2,)), randint(0, 8, (3,))],
        max_length = 4,
        force_modality_at_start = 0,
        modality_steps = 1,
        text_temperature = 0.
    )
    assert len(sampled) == 2

def test_cfg_uncond_prompt_with_different_length_and_prefill():
    torch.manual_seed(0)

    model = Transfusion(
        num_text_tokens = 8,
        dim_latent = 4,
        modality_default_shape = (2, 2),
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    ).eval()

    cond_prompt = randint(0, 8, (5,))
    uncond_prompt = randint(0, 8, (2,))

    ctx = model.prefill(cond_prompt, uncond_prompt = uncond_prompt, cache_uncond = True)
    assert ctx.uncond_seq_len != ctx.seq_len
    sampled = model.sample_many(
        [None],
        prefilled = [ctx],
        max_length = 4,
        force_modality_at_start = 0,
        modality_steps = 2,
        cfg_scale = 2.0,
        text_temperature = 0.
    )
    assert len(sampled) == 1

    ctx_without_uncond = model.prefill(cond_prompt, cache_uncond = False)
    sampled_attached = model.sample_many(
        [None],
        prefilled = [ctx_without_uncond],
        uncond_prompts = [uncond_prompt],
        max_length = 4,
        force_modality_at_start = 0,
        modality_steps = 2,
        cfg_scale = 2.0,
        text_temperature = 0.
    )
    assert len(sampled_attached) == 1

def test_downsampling_projection_sampling_parity():
    torch.manual_seed(0)

    model = Transfusion(
        num_text_tokens = 8,
        dim_latent = 4,
        channel_first_latent = True,
        modality_default_shape = (4, 4),
        pre_post_transformer_enc_dec = (
            nn.Conv2d(4, 16, 3, 2, 1),
            nn.ConvTranspose2d(16, 4, 3, 2, 1, output_padding = 1),
        ),
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    ).eval()

    prompt = randint(0, 8, (2,))
    init_noise = randn(16, 4)

    one = model.sample_one(prompt, max_length = 4, force_modality_at_start = 0, modality_steps = 2, init_modality_noise = init_noise, text_temperature = 0.)
    many = model.sample_many([prompt], max_length = 4, force_modality_at_start = 0, modality_steps = 2, init_modality_noise = init_noise, text_temperature = 0.)[0]

    mod_one = next(item[1] for item in one if isinstance(item, tuple))
    mod_many = next(item[1] for item in many if isinstance(item, tuple))
    assert mod_one.shape == (4, 4, 4) and mod_many.shape == (4, 4, 4)
    assert torch.allclose(mod_one, mod_many, atol = 1e-4)

def test_batched_ar_session_matches_sample_one():
    torch.manual_seed(0)

    model = Transfusion(
        num_text_tokens = 12,
        dim_latent = 4,
        modality_default_shape = (2, 2),
        transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2),
    ).eval()

    # force pure text generation by zeroing special-token logit weights
    with torch.no_grad():
        model.to_text_logits.weight[12:].zero_()

    prompt_a = randint(0, 12, (3,))
    prompt_b = randint(0, 12, (5,))

    ref_a = model.sample_one(prompt_a, max_length = 12, text_temperature = 0., cache_kv = False)
    ref_b = model.sample_one(prompt_b, max_length = 12, text_temperature = 0., cache_kv = False)

    # poison torch.empty with NaN to ensure uneven prompt padding gaps are zeroed before attention
    orig_empty = torch.empty

    def nan_empty(*args, **kwargs):
        out = orig_empty(*args, **kwargs)
        return out.fill_(float('nan')) if out.is_floating_point() else out

    with patch('torch.empty', side_effect = nan_empty):
        batched = model.sample_many([prompt_a, prompt_b], max_length = 12, text_temperature = 0.)

    assert torch.equal(ref_a[0], batched[0][0])
    assert torch.equal(ref_b[0], batched[1][0])

def test_sample_many_custom_attn_rules_self_matches_sample_one():
    torch.manual_seed(0)

    model = Transfusion(
        num_text_tokens = 8,
        modalities = dict(img = Modality(dim_latent = 4, default_shape = (2, 2))),
        attn_rules = {('img', 'img'): 'self'},
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    ).eval()

    prompt = [randint(0, 8, (2,)), ('img', randn(2, 2, 4))]
    init_noise = randn(4, 4)

    one = model.sample_one(prompt, max_length = 4, force_modality_at_start = 'img', modality_steps = 2, init_modality_noise = init_noise, text_temperature = 0., cache_kv = False)
    many = model.sample_many([prompt], max_length = 4, force_modality_at_start = 'img', modality_steps = 2, init_modality_noise = init_noise, text_temperature = 0.)[0]

    gen_one = [item[1] for item in one if isinstance(item, tuple)][-1]
    gen_many = [item[1] for item in many if isinstance(item, tuple)][-1]
    assert torch.allclose(gen_one, gen_many, atol = 1e-4)

@pytest.mark.skipif(not is_mps_transfusion_available(), reason = 'requires mps transfusion attention')
def test_mps_strided_view_forward_and_backward_parity():
    torch.manual_seed(0)

    device = torch.device('mps')
    q_base = randn(2, 32, 4, 32, device = device, requires_grad = True)
    k_base = randn(2, 32, 4, 32, device = device, requires_grad = True)
    v_base = randn(2, 32, 4, 32, device = device, requires_grad = True)

    out_strided = mps_transfusion_attention(q_base.transpose(1, 2), k_base.transpose(1, 2), v_base.transpose(1, 2), causal = True)
    out_strided.sum().backward()

    q_ref = q_base.detach().transpose(1, 2).contiguous().requires_grad_(True)
    k_ref = k_base.detach().transpose(1, 2).contiguous().requires_grad_(True)
    v_ref = v_base.detach().transpose(1, 2).contiguous().requires_grad_(True)
    causal_mask = torch.ones((32, 32), device = device, dtype = torch.bool).tril()[None, None]
    out_ref = _ref_attention(q_ref, k_ref, v_ref, mask = causal_mask)
    out_ref.sum().backward()

    assert torch.allclose(out_strided, out_ref, atol = 1e-3, rtol = 1e-3)
    assert torch.allclose(q_base.grad.transpose(1, 2), q_ref.grad, atol = 2e-3, rtol = 2e-3)
    assert torch.allclose(k_base.grad.transpose(1, 2), k_ref.grad, atol = 2e-3, rtol = 2e-3)
    assert torch.allclose(v_base.grad.transpose(1, 2), v_ref.grad, atol = 2e-3, rtol = 2e-3)

@param('device_dtype', (
    ('cpu', torch.bfloat16),
    pytest.param(('mps', torch.float16), marks = pytest.mark.skipif(not is_mps_transfusion_available(), reason = 'requires mps')),
))
@param('modality_processing', ('auto', 'naive'))
@param('block_causal', (False, True))
def test_e2e_low_precision_training_and_sampling(
    device_dtype: tuple[str, torch.dtype],
    modality_processing: str,
    block_causal: bool
):
    torch.manual_seed(0)
    device, dtype = device_dtype

    norm = WelfordNormalizer(data_shape = (4,), dim = -1)
    norm.count.fill_(70_000.0)
    norm.mean.fill_(1.5)
    norm.m2.fill_(70_000.0 * 4.0)

    model = Transfusion(
        num_text_tokens = 12,
        modalities = dict(img = Modality(dim_latent = 4, default_shape = (2, 2), num_dim = 2, add_pos_emb = True, normalize_latent = norm)),
        modality_processing = modality_processing,
        model_output_clean = True,
        reconstruction_loss_weight = 0.5,
        velocity_consistency_loss_weight = 0.5,
        transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2, attn_backend = 'mps' if device == 'mps' else 'default'),
    ).to(device = device, dtype = dtype)

    assert norm.count.dtype == torch.float32 and norm.count.item() == 70_000.0

    ema = model.create_ema()
    ssl = SelfMaskedRepTraining(model, student_layer = 0, teacher_layer = 1)
    batch = [
        [randint(0, 12, (3,), device = device), ('img', randn(2, 2, 4, device = device, dtype = dtype)), randint(0, 12, (2,), device = device)],
        [randint(0, 12, (2,), device = device), ('img', randn(2, 2, 4, device = device, dtype = dtype))],
    ]

    loss, _ = ssl(batch, block_causal = block_causal, velocity_consistency_ema_model = ema, return_breakdown = True)
    assert torch.isfinite(loss)
    loss.backward()

    loss_mod = model.forward_modality(randn(2, 2, 2, 4, device = device, dtype = dtype), modality_type = 'img', velocity_consistency_ema_model = ema)
    assert torch.isfinite(loss_mod)
    loss_mod.backward()

    model.eval()
    prompt = [tensor([1, 2], device = device), ('img', randn(2, 2, 4, device = device, dtype = dtype))]
    out_one = model.sample_one(prompt, max_length = 4, force_modality_at_start = 'img', modality_steps = 2, cfg_scale = 2.0, cache_kv = False, return_without_prompt = True)
    out_many = model.sample_many([prompt], max_length = 4, force_modality_at_start = 'img', modality_steps = 2, cfg_scale = 2.0, return_without_prompt = True)
    gen = model.generate_modality_only(batch_size = 2, modality_type = 'img', modality_steps = 2)
    assert out_one[0].tensor.dtype == dtype and torch.isfinite(out_one[0].tensor).all()
    assert out_many[0][0].tensor.dtype == dtype and torch.isfinite(out_many[0][0].tensor).all()
    assert gen.dtype == dtype and torch.isfinite(gen).all()

    if device == 'mps' and modality_processing == 'auto' and not block_causal:
        laser_model = Transfusion(
            num_text_tokens = 12,
            dim_latent = 4,
            modality_default_shape = (2, 2),
            transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2, attn_laser = True, attn_backend = 'mps'),
        ).to('mps')
        with torch.autocast('mps', dtype = torch.float16):
            loss_laser = laser_model([[randint(0, 12, (3,), device = 'mps'), randn(2, 2, 4, device = 'mps')]])
        assert torch.isfinite(loss_laser)
        loss_laser.backward()

@param('cache_uncond', (False, True))
@param('attn_rules', (None, {('img', 'img'): 'self'}))
def test_e2e_prefill_cfg_chunk_rules_and_learned_tokens(cache_uncond: bool, attn_rules):
    torch.manual_seed(0)

    model = Transfusion(
        num_text_tokens = 16,
        modalities = dict(
            img = Modality(dim_latent = 4, default_shape = (2,), self_attn = 'causal'),
            tok = Modality(num_tokens = 6, default_shape = (2,), num_dim = 1),
            p1 = Modality(num_learned_tokens = 3, self_attn = 'causal', pos_width = 3, attended_by = ('p2',)),
            p2 = Modality(num_learned_tokens = 2, self_attn = 'causal', pos_width = 2),
            c1 = Modality(num_learned_tokens = 2, self_attn = 'causal', attended_by = 'all'),
        ),
        attn_rules = attn_rules,
        transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2),
    )

    # e2e dataloader + training (including bare learned-token sample)
    dl = model.create_dataloader([[tensor([1, 2]), ('img', randn(2, 4)), ('tok', randint(0, 6, (2,))), 'c1'], 'c1'], batch_size = 2)
    loss = model(next(iter(dl)))
    assert torch.isfinite(loss)
    loss.backward()

    model.eval()
    t1, t2, img_x = tensor([1, 2]), tensor([3, 4]), randn(2, 4)

    # bare tensor kv-cache parity
    _, cache_tuple = model([[t1]], return_kv_cache = True, return_loss = False)
    out_t = model([[tensor([4])]], cache = cache_tuple, decode_length = 1, decoding_text_or_modality = 'text', return_loss = False)
    out_b = model([[tensor([4])]], cache = cache_tuple[0], decode_length = 1, decoding_text_or_modality = 'text', return_loss = False)
    assert torch.allclose(out_t, out_b, atol = 1e-6)

    # prefilled learned-token parity (causal self_attn, out-of-order p-to-p, excluded & learned-to-learned Chunk)
    suffix = [Chunk('p2', attend_to = ('img', 'p1'), cross_attn = 'full'), 'p1', Chunk('p1', loss_weight = False)]
    ref_l = model.forward_learned_tokens([[t1, 'c1', ('img', img_x), *suffix]], context_time = 1.0)
    ctx_l = model.prefill([t1, Chunk('p1', attended_by = 'p2', pos_width = 0), 'c1', ('img', img_x)], context_time = 1.0)
    pre_l = model.forward_learned_tokens([suffix], prefilled = ctx_l, context_time = 1.0)
    for key in ('p1', 'p2'):
        assert torch.allclose(ref_l[key][0], pre_l[key][0], atol = 1e-5)

    # prefill + standalone uncond_prompt CFG parity + self-rule isolation + commit_context_time
    up, init_n = [tensor([9, 8])], randn(2, 4)
    skw = dict(force_modality_at_start = 'img', cfg_scale = 2.0, max_length = 6, modality_steps = 3, init_modality_noise = init_n, return_without_prompt = True)
    ref_cfg = model.sample_one([t1, t2], uncond_prompt = up, cache_kv = False, **skw)[0].tensor
    ctx_cfg = model.prefill([t1, t2], cache_uncond = cache_uncond)
    got_cfg = model.sample_one(prefilled = ctx_cfg, uncond_prompt = up, **skw)[0].tensor
    assert torch.allclose(ref_cfg, got_cfg, atol = 1e-4)

    if exists(attn_rules):
        ctx_a = model.prefill([t1, ('img', img_x)], force_modality_at_start = 'img')
        ctx_b = model.prefill([t1, ('img', img_x * 5.0)], force_modality_at_start = 'img')
        iso_kw = dict(max_length = 4, modality_steps = 2, init_modality_noise = init_n, cfg_scale = 1., return_without_prompt = True)
        out_a = model.sample_one(prefilled = ctx_a, **iso_kw)[0].tensor
        out_b = model.sample_one(prefilled = ctx_b, **iso_kw)[0].tensor
        assert torch.allclose(out_a, out_b, atol = 1e-5)
    else:
        img_pert = img_x.clone()
        img_pert[1] += 10.0
        fm_a = model.forward_modality(img_x.unsqueeze(0), times = tensor([0.5]), return_loss = False)
        fm_b = model.forward_modality(img_pert.unsqueeze(0), times = tensor([0.5]), return_loss = False)
        assert torch.allclose(fm_a[:, 0], fm_b[:, 0], atol = 1e-6)

    seen_ctx_times = []
    def guide_fn(x, v, t, prefilled):
        seen_ctx_times.extend(ctx.context_time for ctx in prefilled)
        return v

    model.sample_many([[t1, ('img', img_x)]], max_length = 4, force_modality_at_start = 'img', modality_steps = 2, commit_context_time = 0.25, velocity_guide_fn = guide_fn)
    assert seen_ctx_times and all(ct == 0.25 for ct in seen_ctx_times)
    model.sample_one([t1, ('img', img_x)], max_length = 4, force_modality_at_start = 'tok', commit_context_time = 0.25, cache_kv = False)

@param('modality_processing', ('auto', 'flat', 'naive'))
@param('requires_batch_dim', (True, False))
def test_e2e_encoder_decoder_modes(modality_processing: str, requires_batch_dim: bool):
    torch.manual_seed(0)

    class ContEncDec(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.1))

        def forward(self, x):
            assert x.ndim == (3 if requires_batch_dim else 2)
            return self.net(x)

    class DiscEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.drop = nn.Dropout(0.1)

        def forward(self, x):
            return torch.zeros(self.drop(x).shape[:-1], dtype = torch.long, device = x.device)

    enc, dec, d_enc = ContEncDec().train(), ContEncDec().train(), DiscEnc().train()
    model = Transfusion(
        num_text_tokens = 16,
        modalities = dict(
            img = Modality(dim_latent = 4, default_shape = (2,), encoder = enc, decoder = dec),
            tok = Modality(num_tokens = 6, encoder = d_enc),
        ),
        modality_encoder_decoder_requires_batch_dim = requires_batch_dim,
        modality_processing = modality_processing,
        reconstruction_loss_weight = 0.5,
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    ).train()

    loss = model([
        [tensor([1, 2]), ('img', randn(2, 4)), ('tok', randn(3, 4))],
        [tensor([3]), ('img', randn(3, 4))],
    ])
    assert torch.isfinite(loss)
    loss.backward()
    assert enc.training and dec.training and d_enc.training

    loss_fm = model.forward_modality(randn(2, 2, 4), modality_type = 'img')
    assert torch.isfinite(loss_fm)
    loss_fm.backward()
    assert enc.training and dec.training

    gen = model.generate_modality_only(batch_size = 2, modality_type = 'img', modality_steps = 2)
    assert gen.shape == (2, 2, 4) and torch.isfinite(gen).all()
    model.sample_one([tensor([1, 2]), ('img', randn(2, 4))], max_length = 4, force_modality_at_start = 'img', modality_steps = 2)
    assert enc.training and dec.training

# explorative modeling (Gladstone et al., arXiv:2607.27372) - per-block winner-takes-all in block-causal transfusion

@param('strategy', ('naive', 'grouped', 'flat', 'hybrid', 'auto'))
@param('model_output_clean', (False, True))
def test_block_causal_explorative_modeling_exact_equivalence(strategy, model_output_clean):
    torch.manual_seed(42)
    xm_k = 3

    s0_a = randn(3, 2, 4)
    s0_b = randn(2, 2, 4)
    s1_a = randn(3, 2, 4)
    s1_wh = randn(2, 2, 4)

    noises_per_blk = [[torch.randn_like(blk) for _ in range(xm_k)] for blk in (s0_a, s0_b, s1_a)]

    model = Transfusion(
        num_text_tokens = 32,
        modalities = dict(
            img = Modality(dim_latent = 4, add_pos_emb = True, default_shape = (3, 2))
        ),
        model_output_clean = model_output_clean,
        reconstruction_loss_weight = 0.25 if model_output_clean else 0.,
        prob_uncond = 0.,
        block_causal = True,
        xm_candidates = xm_k,
        xm_antithetic_noise = False,
        modality_processing = strategy,
        transformer = dict(dim = 32, depth = 2, heads = 4, dim_head = 8)
    ).eval()

    t0, t1, t2, t3 = randint(0, 32, (4,)), randint(0, 32, (3,)), randint(0, 32, (5,)), randint(0, 32, (2,))
    w0 = tensor([0.5, 1.5, 2.0, 0.2, 1.0, 0.8])
    w_real = [w0, 2.5, 1.5]
    batch = [
        [t0, ('img', s0_a, w_real[0]), t1, ('img', s0_b, w_real[1])],
        [t2, ('img', s1_wh, 0.), ('img', s1_a, w_real[2]), t3]
    ]
    times = tensor([[0.3, 0.7], [1.0, 0.45]])

    state = dict(mode = 'xm', cand = 0, blk_idx = 0, active_blks = [0, 1, 2], call = 0)

    def fake_sample_xm(latent, noise_dist, *, batched = True, **kwargs):
        if state['mode'] == 'ref':
            idx = state['active_blks'][state['blk_idx']]
            state['blk_idx'] += 1
            return noises_per_blk[idx][state['cand']].to(device = latent.device, dtype = latent.dtype)

        if strategy == 'naive':
            idx = state['blk_idx']
            state['blk_idx'] += 1
            return torch.stack(noises_per_blk[idx], dim = 0).to(device = latent.device, dtype = latent.dtype)

        if not batched:
            parts = [noises_per_blk[idx][ci].reshape(-1, 4) for idx in range(3) for ci in range(xm_k)]
            return torch.cat(parts, dim = 0).to(device = latent.device, dtype = latent.dtype)

        call = state['call']
        state['call'] += 1

        if call == 0:
            out = torch.cat((torch.stack(noises_per_blk[0], dim = 0), torch.stack(noises_per_blk[2], dim = 0)), dim = 0)
        else:
            out = torch.stack(noises_per_blk[1], dim = 0)

        return out.to(device = latent.device, dtype = latent.dtype)

    with patch.object(mp, '_sample_xm_noise', side_effect = fake_sample_xm):
        loss_xm, bd_xm = model(batch, times = times, return_breakdown = True)

        if strategy == 'flat':
            plan = next(iter(model._forward_plan_cache.store.values()))
            assert any(gp.mode == 'flat' for gp in plan.groups)

        # reference: K separate xm_candidates = 1 passes, selecting min per block independently

        model.modality_processing = 'naive'
        ref_losses_per_blk = [[None] * xm_k for _ in range(3)]
        ref_recons_per_blk = [[None] * xm_k for _ in range(3)]
        ref_text_loss = None

        for c in range(xm_k):
            state.update(mode = 'ref', cand = c, blk_idx = 0, active_blks = [0, 1, 2], call = 0)
            _, bd_c = model(batch, times = times, xm_candidates = 1, return_breakdown = True)

            if not exists(ref_text_loss):
                ref_text_loss = bd_c.text
            else:
                assert torch.allclose(bd_c.text, ref_text_loss, atol = 1e-5)

            for blk_i in range(3):
                w_b = [w_real[j] if j == blk_i else 0. for j in range(3)]
                b_iso = [
                    [t0, ('img', s0_a, w_b[0]), t1, ('img', s0_b, w_b[1])],
                    [t2, ('img', s1_wh, 0.), ('img', s1_a, w_b[2]), t3]
                ]
                state.update(mode = 'ref', cand = c, blk_idx = 0, active_blks = [blk_i], call = 0)
                _, bd_iso = model(b_iso, times = times, xm_candidates = 1, return_breakdown = True)

                ref_losses_per_blk[blk_i][c] = bd_iso.flow[0]
                if model_output_clean:
                    ref_recons_per_blk[blk_i][c] = bd_iso.recon[0][0]

    best_blk_losses, best_blk_recons = [], []

    for blk_i in range(3):
        min_val, argmin_c = torch.stack(ref_losses_per_blk[blk_i]).min(dim = 0)
        best_blk_losses.append(min_val)
        if model_output_clean:
            best_blk_recons.append(ref_recons_per_blk[blk_i][int(argmin_c.item())])

    ref_flow = sum(best_blk_losses)
    assert torch.allclose(bd_xm.text, ref_text_loss, atol = 1e-4, rtol = 1e-4)
    assert torch.allclose(bd_xm.flow[0], ref_flow, atol = 1e-4, rtol = 1e-4)

    if model_output_clean:
        for blk_i in range(3):
            assert torch.allclose(bd_xm.recon[0][blk_i], best_blk_recons[blk_i], atol = 1e-4, rtol = 1e-4)
        return

    ref_total = ref_text_loss + ref_flow
    assert torch.allclose(loss_xm, ref_total, atol = 1e-4, rtol = 1e-4)

    params = [p for p in model.parameters() if p.requires_grad]
    g_xm = torch.autograd.grad(loss_xm, params, allow_unused = True)
    g_ref = torch.autograd.grad(ref_total, params, allow_unused = True)
    assert any(exists(g) for g in g_xm)

    for a, b in zip(g_xm, g_ref):
        assert exists(a) == exists(b)
        if exists(a):
            assert torch.allclose(a, b, atol = 1e-3, rtol = 1e-3)

@param('use_custom_rules', (False, True))
@param('use_mot', (False, True))
def test_block_causal_explorative_modeling_zero_candidate_leakage(use_custom_rules, use_mot):
    torch.manual_seed(7)

    model = Transfusion(
        num_text_tokens = 24,
        modalities = dict(img = Modality(dim_latent = 4, default_shape = (3,), add_pos_emb = True)),
        prob_uncond = 0.,
        block_causal = True,
        xm_candidates = 2,
        xm_antithetic_noise = False,
        attn_rules = {('img', 'text'): 'none'} if use_custom_rules else None,
        modality_experts = use_mot,
        transformer = dict(dim = 32, depth = 2, heads = 4, dim_head = 8)
    ).eval()

    x0, x1 = randn(3, 4), randn(3, 4)
    batch = [[randint(0, 24, (4,)), ('img', x0), randint(0, 24, (3,)), ('img', x1)]]
    times = tensor([[0.4, 0.6]])

    # candidate 0 wins decisively; wildly perturbing candidate 1 must leave text_loss and flow_loss invariant

    n0 = torch.zeros(2, 3, 4)
    n1_a = torch.full((2, 3, 4), 5.0)
    n1_b = torch.full((2, 3, 4), -12.0)

    def run_with_cand1(n1_val):
        noises = rearrange(torch.stack((n0, n1_val), dim = 1), 'g k l d -> (g k) l d')
        with patch.object(mp, '_sample_xm_noise', return_value = noises):
            return model(batch, times = times, return_breakdown = True)

    loss_a, bd_a = run_with_cand1(n1_a)
    loss_b, bd_b = run_with_cand1(n1_b)

    assert torch.allclose(bd_a.text, bd_b.text, atol = 1e-6)
    assert torch.allclose(bd_a.flow[0], bd_b.flow[0], atol = 1e-6)
    assert torch.allclose(loss_a, loss_b, atol = 1e-6)

def test_block_causal_explorative_modeling_guards_and_integrations():
    # strictly requires block_causal = True and causal transfusion path

    with pytest.raises(AssertionError):
        Transfusion(
            num_text_tokens = 16,
            dim_latent = 4,
            block_causal = False,
            xm_candidates = 2,
            transformer = dict(dim = 16, depth = 1)
        )

    model = Transfusion(
        num_text_tokens = 16,
        dim_latent = 4,
        modality_default_shape = (3, 2),
        channel_first_latent = True,
        add_pos_emb = True,
        block_causal = True,
        xm_candidates = 2,
        xm_antithetic_noise = True,
        transformer = dict(dim = 16, depth = 2, heads = 2, dim_head = 8)
    )
    batch = [
        [randint(0, 16, (4,)), randn(4, 3, 2), randn(4, 2, 2)],
        [randint(0, 16, (3,)), randn(4, 3, 2)]
    ]

    with pytest.raises(AssertionError):
        model(batch, block_causal = False)

    with pytest.raises(AssertionError):
        model(randn(2, 4, 3, 2)) # bare continuous tensor -> forward_modality is disallowed when xm_candidates > 1

    # non-loss forward, pure text, velocity consistency, Self-Flow, and sampling all work seamlessly

    model(randn(2, 4, 3, 2), times = tensor([0.5, 0.5]), return_loss = False)
    model(randint(0, 16, (2, 8))).backward()
    model.zero_grad()

    ema = model.create_ema()
    model(batch, velocity_consistency_ema_model = ema).backward()
    model.zero_grad()

    sf = SelfMaskedRepTraining(model)
    sf_loss, _ = sf(batch)
    sf_loss.backward()

    model.sample_many(
        [[randint(0, 16, (2,))]],
        force_modality_at_start = (0, (3, 2)),
        modality_steps = 2,
        max_length = 6
    )

@pytest.mark.skipif(not torch.backends.mps.is_available(), reason = 'MPS not available')
@param('use_custom_rules', (False, True))
def test_block_causal_explorative_modeling_mps_kernel_parity(use_custom_rules):
    torch.manual_seed(11)
    device = torch.device('mps')

    model_kwargs = dict(
        num_text_tokens = 24,
        modalities = dict(img = Modality(dim_latent = 4, default_shape = (4,), add_pos_emb = True)),
        prob_uncond = 0.,
        block_causal = True,
        xm_candidates = 3,
        xm_antithetic_noise = True,
        attn_rules = {('img', 'text'): 'none'} if use_custom_rules else None
    )
    model_sdpa = Transfusion(
        **model_kwargs,
        transformer = dict(dim = 32, depth = 2, heads = 4, dim_head = 8, use_mps_attn = False)
    ).to(device).eval()

    model_mps = Transfusion(
        **model_kwargs,
        transformer = dict(dim = 32, depth = 2, heads = 4, dim_head = 8, use_mps_attn = True)
    ).to(device).eval()

    model_mps.load_state_dict(model_sdpa.state_dict())

    batch = [
        [randint(0, 24, (4,), device = device), ('img', randn(4, 4, device = device)), ('img', randn(4, 4, device = device))],
        [randint(0, 24, (3,), device = device), ('img', randn(4, 4, device = device)), ('img', randn(4, 4, device = device))]
    ]
    times = tensor([[0.3, 0.7], [0.4, 0.8]], device = device)
    fixed_noise = randn(12, 4, 4, device = device)

    dispatched_modes = []
    orig_mps_attn = tf_mod.mps_transfusion_attention

    def spy_mps_attn(*args, **kwargs):
        dispatched_modes.append(kwargs['plan'].mode)
        return orig_mps_attn(*args, **kwargs)

    with patch.object(mp, '_sample_xm_noise', return_value = fixed_noise), \
         patch.object(tf_mod, 'mps_transfusion_attention', side_effect = spy_mps_attn):
        loss_sdpa = model_sdpa(batch, times = times)
        loss_sdpa.backward()

        loss_mps = model_mps(batch, times = times)
        loss_mps.backward()

    expected_mode = MASK_CHUNK if use_custom_rules else MASK_BLOCK_CAUSAL
    assert dispatched_modes == [expected_mode, expected_mode]
    assert torch.allclose(loss_sdpa, loss_mps, atol = 1e-4, rtol = 1e-4)

    for (name, p1), (_, p2) in zip(model_sdpa.named_parameters(), model_mps.named_parameters()):
        if not exists(p1.grad) and not exists(p2.grad):
            continue
        assert torch.allclose(p1.grad, p2.grad, atol = 1e-3, rtol = 1e-3), f'grad mismatch on {name}'

def _tiny_tf(modalities, depth = 1, dropout = 0., **kwargs):
    tf_kw = dict(dim = 16, depth = depth, heads = 2, dim_head = 8, dropout = dropout, use_mps_attn = False, use_flex_attn = False)
    return Transfusion(num_text_tokens = 8, modalities = modalities, transformer = tf_kw, **kwargs)

def test_causal_continuous_block_causal_zero_leakage():
    torch.manual_seed(0)
    for xm_k in (1, 2):
        model = _tiny_tf(
            dict(act = Modality(dim_latent = 4, default_shape = (5,), self_attn = 'causal')),
            depth = 2, block_causal = True, xm_candidates = xm_k, prob_uncond = 0.
        ).eval()
        txt, x = randint(0, 8, (2,)), randn(5, 4)
        x_a, x_b = x.clone(), x.clone()
        x_b[4] += 100.0

        with patch('torch.randn_like', side_effect = torch.zeros_like):
            pf_a = model([[txt, ('act', x_a)]], times = tensor([[0.0]]), return_only_pred_flows = True)[0][0]
            pf_b = model([[txt, ('act', x_b)]], times = tensor([[0.0]]), return_only_pred_flows = True)[0][0]
            pf_c = model([[txt, ('act', x_a)]], times = tensor([[0.5]]), return_only_pred_flows = True)[0][0]
            pf_d = model([[txt, ('act', x_b)]], times = tensor([[0.5]]), return_only_pred_flows = True)[0][0]

        assert torch.allclose(pf_a, pf_b, atol = 1e-6)
        assert torch.allclose(pf_c[:4], pf_d[:4], atol = 1e-6)
        assert (pf_c[4] - pf_d[4]).abs().max().item() > 1e-3

def test_attn_rules_kernel_roles_and_p_cycles():
    from transfusion_pytorch.attn_rules import ROLE_PREFIX_FRAME, ROLE_NOISY_CAUSAL, resolve_p_stream_rotary

    torch.manual_seed(0)

    # verify all 7 roles on whichever custom kernel backend is available (MPS or Triton)

    for avail, dev_name, fn in (
        (is_mps_transfusion_available(), 'mps', mps_transfusion_attention),
        (is_triton_transfusion_available(), 'cuda', triton_transfusion_attention)
    ):
        if not avail:
            continue
        device = torch.device(dev_name)
        roles = tensor(
            [ROLE_CAUSAL, ROLE_PREFIX_FRAME, ROLE_CAUSAL, ROLE_BIDIR, ROLE_SUFFIX_FRAME, ROLE_NOISY_CAUSAL, ROLE_NOISY, ROLE_PAD] * 4,
            device = device, dtype = torch.int32
        )
        cids = tensor([0, 1, 1, 2, 1, 1, 2, 3] * 4, device = device, dtype = torch.int32)
        chunk_attn = torch.ones((1, 4, 4), device = device, dtype = torch.bool)
        plan = TransfusionAttnPlan.from_chunk_attn(cids.unsqueeze(0), roles.unsqueeze(0), chunk_attn)
        dense_mask = build_chunk_dense_attn_mask(cids.unsqueeze(0), roles.unsqueeze(0), chunk_attn)

        q = randn(1, 2, 32, 16, device = device, requires_grad = True)
        k = randn(1, 2, 32, 16, device = device, requires_grad = True)
        v = randn(1, 2, 32, 16, device = device, requires_grad = True)

        out = fn(q, k, v, plan = plan)
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask = dense_mask.unsqueeze(1))
        assert torch.allclose(out, ref, atol = 1e-4)

        out.square().sum().backward()
        grads = (q.grad.clone(), k.grad.clone(), v.grad.clone())
        q.grad = k.grad = v.grad = None
        ref.square().sum().backward()
        for g, gr in zip(grads, (q.grad, k.grad, v.grad)):
            assert torch.allclose(g, gr, atol = 1e-3)

    # Chunk(..., attend_chunks = ...) preserves self_attn = 'none' and mutual P-cycles converge

    metas = [
        ChunkMeta(attn_mod_id = 0, kind = 'text', user_chunk_idx = 0),
        ChunkMeta(attn_mod_id = 1, kind = 'learned', user_chunk_idx = 1, spec = ChunkAttnSpec(attend_chunks = (0,)))
    ]
    mat = build_sample_chunk_attn(metas, tensor([[2, 0], [2, 0]]), {'text': 0, 'q': 1}, (2, 2))
    assert mat[1, 0].item() is True and mat[1, 1].item() is False

    p_mat = tensor([[True, False, False], [True, True, True], [True, True, True]])
    assert all(s.max().item() <= 10 for s in resolve_p_stream_rotary([(1, 2, 1), (2, 2, 1)], p_mat, [5, -1, -1], device = torch.device('cpu')))

def test_velocity_consistency_zero_loss_oracle():
    from transfusion_pytorch.self_flow import DualTimestepContext

    torch.manual_seed(0)
    for strat, bc, xm_k, clean_out in (('auto', True, 1, False), ('flat', True, 3, True), ('naive', True, 3, False), ('auto', False, 1, True)):
        m = _tiny_tf(
            dict(img = Modality(dim_latent = 4, default_shape = (2, 2))),
            modality_processing = strat, block_causal = bc, xm_candidates = xm_k, model_output_clean = clean_out,
            prob_uncond = 0.5, block_causal_context_noise = 0.2 if bc else 0.0, velocity_consistency_loss_weight = 1.0
        )
        batch = [[randint(0, 8, (3,)), ('img', randn(2, 2, 4))] for _ in range(2)]
        _, bd = m(batch, velocity_consistency_ema_model = deepcopy(m), velocity_consistency_delta_time = 0.0, return_breakdown = True)
        assert bd.velocity[0].item() < 1e-9

    for strat in ('auto', 'naive'):
        m_vc = _tiny_tf(
            dict(img = Modality(dim_latent = 4, default_shape = (2, 2), normalize_latent = True)),
            modality_processing = strat, velocity_consistency_loss_weight = 1.0, prob_uncond = 0.
        )
        ema_vc = m_vc.create_ema()
        _, bd = m_vc(
            [[tensor([1, 2]), ('img', randn(2, 2, 4) * 50. + 100.)]],
            velocity_consistency_ema_model = ema_vc.ema_model, velocity_consistency_delta_time = 0., return_breakdown = True
        )
        assert bd.velocity[0].item() < 1e-9

    m_fm = _tiny_tf(dict(img = Modality(dim_latent = 4, default_shape = (4,))), velocity_consistency_loss_weight = 1.0)
    _, (_, v_loss, _) = m_fm.forward_modality(
        randn(2, 4, 4), modality_type = 'img', velocity_consistency_ema_model = deepcopy(m_fm),
        velocity_consistency_delta_time = 0.0, dual_timestep_ctx = DualTimestepContext(), return_loss_breakdown = True
    )
    assert v_loss.item() < 1e-9

def test_self_flow_dropout_attention_and_time_schedule_edge_cases():
    from transfusion_pytorch.transfusion import softcap_score_mod, Attention

    torch.manual_seed(0)
    m_rep = _tiny_tf(dict(img = Modality(dim_latent = 4, default_shape = (2,))), depth = 2, prob_uncond = 0.5)
    rep = SelfMaskedRepTraining(m_rep, student_layer = 1, teacher_layer = 1, use_dual_timestep = False, ema_beta = 0.0).train()
    rep.student_predict_head = nn.Identity()
    rep.teacher.ema_model.load_state_dict(m_rep.state_dict())
    _, (_, rep_loss) = rep(
        [[randint(0, 8, (2,)), ('img', randn(2, 4))], [randint(0, 8, (4,)), ('img', randn(2, 4))]],
        return_loss_breakdown = True
    )
    assert rep_loss.item() < 1e-6

    m_drop = _tiny_tf(dict(img = Modality(dim_latent = 4, default_shape = (2,))), depth = 2, dropout = 0.2, prob_uncond = 0.).train()
    assert not m_drop.transformer.uses_custom_attn_plan(randn(1, 2, 16))
    assert not m_drop.transformer.uses_flex_attn(randn(1, 2, 16))

    rep_drop = SelfMaskedRepTraining(
        m_drop, student_layer = 1, teacher_layer = 1, use_dual_timestep = False,
        use_asymmetric_dropout = True, student_dropout_rate = 0.5, teacher_dropout_rate = 0.25
    )
    rep_drop.student_predict_head = nn.Identity()
    rep_drop.teacher.ema_model.load_state_dict(m_drop.state_dict())
    b_drop = [[randint(0, 8, (3,)), ('img', randn(2, 4))]]
    assert rep_drop.train()(b_drop, return_loss_breakdown = True)[1][1].item() > 1e-4
    assert rep_drop.eval()(b_drop, return_loss_breakdown = True)[1][1].item() < 1e-6

    assert softcap_score_mod(50.0) is softcap_score_mod(50.0)
    attn = Attention(dim = 16, dim_head = 8, heads = 2, use_flex_attn = False, use_mps_attn = False)
    x_in = randn(1, 4, 16, requires_grad = True)
    mask = torch.ones((1, 4, 4), dtype = torch.bool)
    mask[0, 2, :] = False
    out_attn = attn(x_in, attn_mask = mask)
    assert torch.all(out_attn[0, 2] == 0.0) and torch.all(torch.autograd.grad(out_attn[0, 2].sum(), x_in)[0] == 0.0)

    seen_shapes = []
    def cf_noise(shape, device, dtype):
        seen_shapes.append(tuple(shape))
        return torch.zeros(shape, device = device, dtype = dtype)

    m_t = _tiny_tf(dict(img = Modality(dim_latent = 4, default_shape = (2, 2), channel_first = True, noise_dist = cf_noise))).eval()
    b_2m = [[randint(0, 8, (2,)), ('img', randn(4, 2, 2)), ('img', randn(4, 2, 2))]]
    l_1d, t_1d = m_t(b_2m, times = tensor([0.4]), return_times = True)
    l_2d, _ = m_t(b_2m, times = tensor([[0.4, 0.4]]), return_times = True)
    assert torch.allclose(l_1d, l_2d, atol = 1e-5) and t_1d.shape == (1, 2)
    assert seen_shapes and all(s[-3:] == (2, 2, 4) for s in seen_shapes)
    assert torch.isfinite(m_t(b_2m, num_modalities_to_times_fn = lambda n: torch.full((n.shape[0],), 0.3, device = n.device)))

def test_learned_tokens_sampling_reachability_and_preframed_rotary():
    torch.manual_seed(0)
    m_lt = _tiny_tf(dict(img = Modality(dim_latent = 4, default_shape = (2,)), ctx = Modality(num_learned_tokens = 2, attended_by = 'all'))).eval()
    lt_prompt = [randint(0, 8, (2,)), 'ctx']
    assert torch.equal(
        m_lt.sample_one(lt_prompt, max_length = 2, text_temperature = 0., cache_kv = False)[-1],
        m_lt.sample_many([lt_prompt], max_length = 2, text_temperature = 0.)[0][-1]
    )

    m_lt2 = _tiny_tf(dict(a = Modality(num_learned_tokens = 1), b = Modality(num_learned_tokens = 1))).eval()
    res = m_lt2.forward_learned_tokens([[Chunk(randint(0, 8, (2,)), tag = 't'), Chunk('a', tag = 'a'), Chunk('b', attend_chunks = ('a',), tag = 'b')]])
    assert res['a'][0].shape == (1, 1, 16) and res['b'][0].shape == (1, 1, 16)
    with pytest.raises(AssertionError, match = 'prefilled prefix'):
        m_lt2.forward_learned_tokens(
            [['a']], prefilled = m_lt2.prefill([randint(0, 8, (2,))]),
            chunk_attn_mask = torch.ones((1, 2, 2), dtype = torch.bool)
        )

    m_pr = _tiny_tf(dict(img = Modality(dim_latent = 4, default_shape = (2,)), q = Modality(num_learned_tokens = 2))).eval()
    img_x = randn(2, 4)
    res_pf = m_pr.forward_learned_tokens([['q']], prefilled = m_pr.prefill([tensor([1, 2]), ('img', img_x)]))['q'][0]
    res_raw = m_pr.forward_learned_tokens([[tensor([1, 2]), ('img', img_x), 'q']])['q'][0]
    pre_in = [tensor([m_pr.sos_id]), *m_pr.prepare_prompt_parts([tensor([1, 2]), ('img', img_x)]), 'q']
    _, lt_pre = m_pr([pre_in], return_loss = False, return_embed = True, return_learned_tokens = True)
    assert torch.allclose(res_pf, res_raw, atol = 1e-5) and torch.allclose(lt_pre['q'][0], res_raw, atol = 1e-5)

def test_prefill_extend_strip_forced_and_ignore_chunks():
    torch.manual_seed(0)
    enc_calls = [0]
    class CountingEnc(nn.Module):
        def forward(self, x):
            enc_calls[0] += 1
            return x

    m_pf = _tiny_tf(dict(img = Modality(dim_latent = 4, default_shape = (2,), encoder = CountingEnc()))).eval()
    prompt_pf = [randint(0, 8, (2,)), ('img', randn(2, 4))]
    ctx = m_pf.prefill(prompt_pf, cache_uncond = True, force_modality_at_start = ('img', (2,)))
    assert enc_calls[0] == 1
    ctx_unforced = m_pf.prefill(prompt_pf)
    stripped = ctx.strip_forced_prefix()
    assert torch.allclose(stripped.last_logits, ctx_unforced.last_logits, atol = 1e-5)
    assert stripped.sample[-1][-1].item() == m_pf.eom_ids[0]

    ctx_no_u = m_pf.prefill([randint(0, 8, (2,))])
    ctx_ext_u = m_pf.extend_prefill(ctx_no_u, [('img', randn(2, 4))], cache_uncond = True)
    assert not exists(ctx_no_u.uncond_cache) and exists(ctx_ext_u.uncond_cache) and ctx_ext_u.uncond_seq_len == ctx_ext_u.seq_len

    m_s = _tiny_tf(dict(img = Modality(dim_latent = 4, default_shape = (2,)))).eval()
    pf_som = m_s.prefill([tensor([1, 2, m_s.som_ids[0]])])
    assert pf_som.strip_forced_prefix().seq_len == pf_som.seq_len - 1

    pf_b = m_s.prefill([tensor([1, 2])], cache_uncond = True)
    pf_eu = m_s.extend_prefill(pf_b, None, uncond_prompt = [tensor([3, 4])])
    assert pf_eu.seq_len == pf_b.seq_len and pf_eu.uncond_seq_len == pf_b.uncond_seq_len + 2

    pf_fc, u_p = m_s.prefill([tensor([1, 2])], force_modality_at_start = 'img'), [tensor([3, 4])]
    kw = dict(max_length = 2, modality_steps = 2, cfg_scale = 2.5, return_without_prompt = True)
    torch.manual_seed(9)
    o_fcm = m_s.sample_many(prefilled = [pf_fc], uncond_prompts = [u_p], **kw)[0]
    torch.manual_seed(9)
    o_fc1 = m_s.sample_one([tensor([1, 2])], uncond_prompt = u_p, force_modality_at_start = 'img', cache_kv = False, **kw)
    assert torch.allclose(o_fcm[0].tensor, o_fc1[0].tensor, atol = 1e-5)

    img_x = randn(2, 4)
    p1 = [Chunk(('img', img_x)), Chunk(tensor([1, 2]), ignore_chunks = [0])]
    p2 = [Chunk(('img', img_x * 100. + 50.)), Chunk(tensor([1, 2]), ignore_chunks = [0])]
    pf1, pf2 = m_s.prefill(p1, cache_uncond = True), m_s.prefill(p2)
    e1 = m_s([m_s.prepare_prompt_sample(p1, None)[0]], times = tensor([[1.0]]), return_loss = False, return_embed = True)[0]
    e2 = m_s([m_s.prepare_prompt_sample(p2, None)[0]], times = tensor([[1.0]]), return_loss = False, return_embed = True)[0]
    assert torch.allclose(pf1.last_logits, pf2.last_logits, atol = 1e-6)
    assert torch.allclose(e1[:, -1], e2[:, -1], atol = 1e-6)
    assert torch.allclose(m_s.to_text_logits(e1[:, -1]), pf1.last_logits, atol = 1e-5)
    pf_base = m_s.prefill([Chunk(('img', img_x))], cache_uncond = False)
    ctx_ext = m_s.extend_prefill(pf_base, [Chunk(tensor([1, 2]), ignore_chunks = [0])], cache_uncond = True)
    assert torch.allclose(pf1.uncond_cache, ctx_ext.uncond_cache, atol = 1e-5)

def test_sampling_not_attended_chunk_decode_force_once_and_guide_sync():
    torch.manual_seed(0)
    img_x = randn(2, 4)
    m_s = _tiny_tf(dict(img = Modality(dim_latent = 4, default_shape = (2,)))).eval()
    pa, pb = [('img', img_x, False), tensor([1, 2])], [('img', img_x * 100. + 50., False), tensor([1, 2])]

    for cfg in (1.0, 3.0):
        kw = dict(max_length = 2, force_modality_at_start = 'img', modality_steps = 2, cfg_scale = cfg, return_without_prompt = True)
        torch.manual_seed(7)
        oa_1 = m_s.sample_one(pa, cache_kv = False, **kw)
        torch.manual_seed(7)
        ob_1 = m_s.sample_one(pb, cache_kv = False, **kw)
        torch.manual_seed(7)
        oa_m = m_s.sample_many([pa], **kw)[0]
        torch.manual_seed(7)
        ob_m = m_s.sample_many([pb], **kw)[0]
        assert torch.allclose(oa_1[0].tensor, ob_1[0].tensor, atol = 1e-6)
        assert torch.allclose(oa_m[0].tensor, ob_m[0].tensor, atol = 1e-6)
        assert torch.allclose(oa_1[0].tensor, oa_m[0].tensor, atol = 1e-5)

    m_mot = _tiny_tf(dict(img = Modality(dim_latent = 4, default_shape = (2,))), modality_experts = True).eval()
    assert torch.isfinite(m_mot([[('img', img_x, False), tensor([1, 2])]], attn_rules = {}))

    dec_calls = [0]
    class TrackDec(nn.Module):
        def forward(self, x):
            dec_calls[0] += 1
            return x * 2.0

    m_ch = _tiny_tf(dict(img = Modality(dim_latent = 4, default_shape = (2,), normalize_latent = True, decoder = TrackDec())))
    m_ch([[tensor([1, 2]), ('img', randn(2, 4) * 5. + 10.)]])
    m_ch.eval()
    ch_prompt = [Chunk(tensor([1, 2]), tag = 't'), Chunk(('img', img_x), tag = 'i')]
    o_ch_n = m_ch.sample_one(ch_prompt, max_length = 2, text_temperature = 0., cfg_scale = 3.0, cache_kv = False, return_without_prompt = False)
    o_ch_c = m_ch.sample_one(ch_prompt, max_length = 2, text_temperature = 0., cfg_scale = 3.0, cache_kv = True, return_without_prompt = False)
    assert dec_calls[0] >= 2 and torch.equal(o_ch_n[-1], o_ch_c[-1])

    m_f = _tiny_tf(dict(img = Modality(dim_latent = 4, default_shape = (2,)))).eval()
    with torch.no_grad():
        m_f.to_text_logits.weight.zero_()
        m_f.to_text_logits.weight[m_f.som_ids[0]] = 10.0

    out_f = m_f.sample_many(
        [randint(0, 8, (1,))], max_length = 4, force_modality_at_start = ('img', (3,)),
        modality_steps = 1, text_temperature = 0., cfg_scale = 1., return_without_prompt = True
    )[0]
    cont_shapes = [it.tensor.shape for it in out_f if isinstance(it, ModalityItem)]
    assert cont_shapes[0] == (3, 4) and (len(cont_shapes) < 2 or cont_shapes[1] == (2, 4))

    seen_lens = []
    def record_len(x, v, t, *, prefilled, **_):
        seen_lens.append(prefilled[0].seq_len)
        return v

    pf_vg = m_f.prefill(randint(0, 8, (2,)))
    m_f.sample_one(
        prefilled = pf_vg, max_length = 2, text_temperature = 0., modality_steps = 1,
        cfg_scale = 1., velocity_guide_fn = record_len
    )
    assert seen_lens and seen_lens[0] == pf_vg.seq_len

    m_2m = _tiny_tf(dict(
        a = Modality(dim_latent = 4, default_shape = (4,), self_attn = 'causal'),
        b = Modality(dim_latent = 4, default_shape = (2,)),
        q = Modality(num_learned_tokens = 1)
    )).eval()
    with torch.no_grad():
        m_2m.to_text_logits.weight.zero_()
        m_2m.to_text_logits.weight[m_2m.som_ids[1]] = 10.0

    synced_ctxs = []
    def record_synced(x, v, t, *, modality, prefilled, **_):
        synced_ctxs.append((modality, prefilled[0]))
        return v

    pf_2m = m_2m.prefill([tensor([1, 2])], force_modality_at_start = 'a')
    m_2m.sample_many(
        prefilled = [pf_2m], max_length = 6, text_temperature = 0., modality_steps = 1,
        cfg_scale = 1., velocity_guide_fn = record_synced
    )
    assert len(synced_ctxs) == 2 and synced_ctxs[1][0] == 'b'
    # causal continuous modality `a` (length 4) must advance rotary by 1, matching fresh prefill + learned query
    synced_b = synced_ctxs[1][1]
    fresh_b = m_2m.prefill([synced_b.sample[0][1:], *synced_b.sample[1:]])
    assert synced_b.tokens_seen == fresh_b.tokens_seen == 6
    assert synced_b.chunk_rot_ends == fresh_b.chunk_rot_ends == (1, 3, 6)
    q_synced = m_2m.forward_learned_tokens([['q']], prefilled = synced_b)['q'][0]
    q_fresh = m_2m.forward_learned_tokens([['q']], prefilled = fresh_b)['q'][0]
    assert torch.allclose(q_synced, q_fresh, atol = 1e-5)

def test_discrete_modality_padding_rules_and_framing_weights():
    from transfusion_pytorch.transfusion import lower_discrete_item

    torch.manual_seed(0)
    m_disc = _tiny_tf(dict(tok = Modality(num_tokens = 10, encoder = nn.Identity())), depth = 2, modality_encoder_decoder_requires_batch_dim = False)
    dl, dbd = m_disc(tensor([[1, 2, m_disc.ignore_index], [3, 4, 5]]), modality_type = 'tok', return_breakdown = True)
    tl, tbd = m_disc(randint(0, 8, (2, 4)), return_breakdown = True)
    assert torch.isfinite(dl) and dbd.flow == [] and torch.allclose(dl, dbd.text)
    assert torch.isfinite(tl) and tbd.flow == [] and torch.allclose(tl, tbd.text)

    m_disc.eval()
    assert torch.allclose(
        m_disc(tensor([[1, 2]]), modality_type = 'tok'),
        m_disc(tensor([[1, 2, m_disc.ignore_index, m_disc.ignore_index]]), modality_type = 'tok'),
        atol = 1e-5
    )

    rep_d = SelfMaskedRepTraining(
        m_disc, student_layer = 1, teacher_layer = 1, use_dual_timestep = False,
        use_asymmetric_dropout = True, student_dropout_rate = 0.5, teacher_dropout_rate = 0.
    ).train()
    assert rep_d(tensor([[1, 2, 3, 4]]), modality_type = 'tok', return_loss_breakdown = True)[1][1].item() > 1e-4

    m_d2 = _tiny_tf(dict(tok = Modality(num_tokens = 10, default_shape = (2, 2), num_dim = 2, self_attn = 'full')), depth = 2)
    assert torch.isfinite(m_d2(tensor([[[1, 2], [3, 4]]]), modality_type = 'tok'))
    m_d2.eval()
    la = m_d2(tensor([[[1, 2], [3, 4]]]), modality_type = 'tok', return_loss = False)
    lb = m_d2(tensor([[[1, 2], [3, 9]]]), modality_type = 'tok', return_loss = False)
    assert la.shape == (1, 4, m_d2.to_text_logits.out_features) and (la[0, 0] - lb[0, 0]).abs().max().item() > 1e-4

    m_dw = _tiny_tf(dict(tok = Modality(num_tokens = 10, loss_weight = 0.5)))
    dmod = m_dw.get_discrete_modality_info('tok')
    _, w0 = lower_discrete_item(m_dw, tensor([1, 2]), dmod, tensor([0.0, 0.0]), frame = True)
    _, w2 = lower_discrete_item(m_dw, tensor([1, 2]), dmod, tensor([2.0, 2.0]), frame = True)
    assert w0[0].item() == 0.0 and w0[-1].item() == 0.0 and w2[0].item() == 0.5 and w2[1].item() == 1.0 and w2[-1].item() == 0.5

    for mod_kw, attn_rules, extra_kw in (
        (dict(num_tokens = 6, default_shape = (3,)), {('tok', 'text'): False}, {}),
        (dict(num_tokens = 6, default_shape = (3,), self_attn = 'self'), None, {}),
        (dict(num_tokens = 6, default_shape = (3,)), None, dict(modality_experts = True))
    ):
        m_dr = _tiny_tf(dict(tok = Modality(**mod_kw)), attn_rules = attn_rules, **extra_kw).eval()
        kw = dict(force_modality_at_start = 'tok', max_length = 3, text_temperature = 0., return_without_prompt = True)
        assert torch.equal(
            m_dr.sample_one([tensor([1, 2])], cache_kv = True, **kw)[0].tensor,
            m_dr.sample_one([tensor([1, 2])], cache_kv = False, **kw)[0].tensor
        )

def test_api_edge_cases_collate_keys_inpaint_and_cache_guard():
    from transfusion_pytorch.transfusion import collate_fn

    torch.manual_seed(0)
    collated = collate_fn([[(randn(2, 4), tensor([True, False]))]])
    assert len(collated) == 1 and isinstance(collated[0][0], tuple)

    m_int = _tiny_tf([Modality(num_tokens = 6), Modality(dim_latent = 4, default_shape = (2,)), Modality(dim_latent = 6, default_shape = (2,))])
    assert m_int.get_modality_info(1).dim_latent == 4 and m_int.get_modality_info(2).dim_latent == 6
    with pytest.raises(AssertionError):
        m_int.get_modality_info(0)

    m_inp = _tiny_tf(dict(img = Modality(dim_latent = 4))).eval()
    known, kmask = randn(1, 3, 4), tensor([True, False, True])
    inpainted = m_inp.generate_modality_only(modality_type = 'img', modality_steps = 2, known_modality = known, known_mask = kmask)
    assert inpainted.shape == (1, 3, 4) and torch.allclose(inpainted[:, kmask], known[:, kmask], atol = 1e-5)

    _, kv = m_inp([[randint(0, 8, (2,))]], return_loss = False, return_embed = True, return_kv_cache = True)
    with pytest.raises(AssertionError, match = 'cache'):
        m_inp(
            [[randint(0, 8, (3,))]], return_loss = False, return_embed = True,
            cache = kv, decode_length = 1, decoding_text_or_modality = 'text', attn_rules = {('img', 'text'): False}
        )

    # extend_prefill preserves Chunk user_chunk_idx when building uncond cache + empty trailing text + 0-dim pos_emb
    img_c = randn(2, 4)
    p_base = [tensor([1, 2]), tensor([3, 4]), ('img', img_c), Chunk(tensor([5, 6]), ignore_chunks = [2])]
    ext_ctx = m_inp.extend_prefill(m_inp.prefill(p_base), tensor([7]), cache_uncond = True)
    full_ctx = m_inp.prefill([*p_base, tensor([7])], cache_uncond = True)
    assert torch.allclose(ext_ctx.uncond_cache, full_ctx.uncond_cache, atol = 1e-5)

    assert len(m_inp.sample_many([[tensor([1, 2]), ('img', img_c), tensor([], dtype = torch.long)]], max_length = 2, text_temperature = 0.)) == 1

    m_0d = _tiny_tf(dict(vec = Modality(dim_latent = 4, default_shape = (), num_dim = 0, add_pos_emb = True))).eval()
    assert torch.isfinite(m_0d.forward_modality(randn(2, 4), modality_type = 'vec'))
    assert m_0d.generate_modality_only(batch_size = 1, modality_type = 'vec', modality_steps = 2).shape == (1, 4)

def _assert_trees_close(first_tree, second_tree, *, atol = 1e-5):
    if first_tree is None:
        assert second_tree is None
        return

    if torch.is_tensor(first_tree):
        assert torch.is_tensor(second_tree)
        assert first_tree.shape == second_tree.shape
        assert torch.allclose(first_tree, second_tree, atol = atol)
        return

    assert type(first_tree) is type(second_tree) and len(first_tree) == len(second_tree)
    for first_child, second_child in zip(first_tree, second_tree):
        _assert_trees_close(first_child, second_child, atol = atol)


def _make_intermediates_model(dim = 24, depth = 2, *, include_extras = False):
    modalities = dict(
        image = Modality(dim_latent = 8, default_shape = (2, 2), num_dim = 2),
        audio = Modality(dim_latent = 6, default_shape = (3,), num_dim = 1),
    )
    extra_kwargs = {}

    if include_extras:
        modalities.update(
            discrete = Modality(num_tokens = 5, default_shape = (3,)),
            class_token = Modality(num_learned_tokens = 2),
            register = Modality(num_learned_tokens = 3, attended_by = 'all'),
        )
        extra_kwargs['modality_experts'] = ('image',)

    transformer_kwargs = dict(dim = dim, depth = depth, heads = 4, dim_head = dim // 4, flash = False)
    if include_extras:
        transformer_kwargs['attn_res_heads'] = 2

    return Transfusion(
        num_text_tokens = 12,
        block_causal = True,
        prob_uncond = 0.,
        modalities = modalities,
        transformer = transformer_kwargs,
        **extra_kwargs
    )


def test_return_intermediates_uniform_and_block_causal():
    torch.manual_seed(0)
    depth, dim = 2, 24
    model = _make_intermediates_model(dim = dim, depth = depth).eval()

    first_text, second_text = randint(0, 12, (4,)), randint(0, 12, (4,))
    uniform_batch = [
        [first_text,  ('image', randn(2, 2, 8)), ('image', randn(2, 2, 8))],
        [second_text, ('image', randn(2, 2, 8)), ('image', randn(2, 2, 8))],
    ]

    # uniform batch keeps batch dim; clean and noisy mirror each sample 1-to-1 (text is None in .noisy)

    fixed_times = tensor([[0.2, 0.5], [0.3, 0.7]])
    torch.manual_seed(11)
    split_loss, intermediates = model(uniform_batch, times = fixed_times, return_intermediates = True)
    torch.manual_seed(11)
    unsplit_loss, unsplit_intermediates = model(uniform_batch, times = fixed_times, return_intermediates = True, split_intermediates = False)

    assert torch.allclose(split_loss, unsplit_loss, atol = 1e-6)
    assert len(intermediates.hiddens) == depth and len(intermediates.all_hiddens) == depth + 1
    assert isinstance(unsplit_intermediates.clean.last_hidden, torch.Tensor)
    assert isinstance(unsplit_intermediates.noisy.last_hidden, torch.Tensor)
    assert torch.allclose(intermediates.last_hidden, unsplit_intermediates.last_hidden, atol = 1e-6)

    assert intermediates.clean.keys == ['text', 'image', 'image']
    assert intermediates.clean.masks is None
    assert intermediates.clean.shape == [(2, 4, dim), (2, 4, dim), (2, 4, dim)]
    assert intermediates.noisy.shape == [None, (2, 4, dim), (2, 4, dim)]
    assert to_shapes(intermediates.clean.layer(0)) == intermediates.clean.shape
    assert to_shapes(intermediates.noisy.layer(0)) == intermediates.noisy.shape
    assert not torch.allclose(intermediates.clean.last_hidden[1], intermediates.noisy.last_hidden[1], atol = 1e-4)

    # at t = 1 (zero noise), clean and noisy streams match identically

    _, clean_time_intermediates = model(uniform_batch, times = torch.ones((2, 2)), return_intermediates = True)
    assert torch.allclose(clean_time_intermediates.clean.last_hidden[1], clean_time_intermediates.noisy.last_hidden[1], atol = 1e-5)
    assert torch.allclose(clean_time_intermediates.clean.layer(0)[2], clean_time_intermediates.noisy.layer(0)[2], atol = 1e-5)

    # strict diagonal omission proof across compiled, naive, and chunk attn_rules:
    # at t = 0.0, noisy inputs are pure noise, so any grad into clean inputs comes solely via attention

    def assert_no_diagonal_leak(**forward_kwargs):
        first_image = randn(2, 2, 8, requires_grad = True)
        second_image = randn(2, 2, 8, requires_grad = True)
        torch.manual_seed(7)

        _, leak_intermediates = model(
            [[first_text, ('image', first_image), ('image', second_image)]],
            times = tensor([[0.0, 0.0]]),
            return_intermediates = True,
            **forward_kwargs
        )
        _, noisy_first, noisy_second = leak_intermediates.noisy.last_hidden

        grad_first_to_first, grad_first_to_second = torch.autograd.grad(
            noisy_first.sum(), (first_image, second_image), retain_graph = True, allow_unused = True
        )
        grad_second_to_first, grad_second_to_second = torch.autograd.grad(
            noisy_second.sum(), (first_image, second_image), allow_unused = True
        )

        assert grad_first_to_first is None or grad_first_to_first.abs().max().item() == 0.
        assert grad_first_to_second is None or grad_first_to_second.abs().max().item() == 0.
        assert grad_second_to_first is not None and grad_second_to_first.abs().max().item() > 0.
        assert grad_second_to_second is None or grad_second_to_second.abs().max().item() == 0.

    for processing_strategy in ('auto', 'naive'):
        model.modality_processing = processing_strategy
        assert_no_diagonal_leak()

    model.modality_processing = 'auto'
    assert_no_diagonal_leak(attn_rules = {('image', 'text'): 'causal'})

    # early exit (stop_at_layer), text-only uniform batch (noisy is None), and xm_candidates = 3

    _, early_intermediates = model(uniform_batch, times = fixed_times, stop_at_layer = 0, return_intermediates = True)
    assert len(early_intermediates.clean.hiddens) == 1 and early_intermediates.clean.last_hidden is None
    assert early_intermediates.noisy.shape == [None, (2, 4, dim), (2, 4, dim)]

    _, text_only_intermediates = model([[first_text], [second_text]], return_intermediates = True)
    assert text_only_intermediates.noisy is None
    assert text_only_intermediates.clean.shape == [(2, 4, dim)]
    assert list(text_only_intermediates.iter_clean_noisy()) == []

    single_image_batch = [[first_text, ('image', randn(2, 2, 8))], [second_text, ('image', randn(2, 2, 8))]]
    _, cross_modal_intermediates = model(single_image_batch, times = tensor([[0.4], [0.6]]), xm_candidates = 3, return_intermediates = True)
    assert cross_modal_intermediates.clean.shape == [(2, 4, dim), (2, 4, dim)]
    assert cross_modal_intermediates.noisy.shape == [None, (2, 3, 4, dim)]
    assert to_shapes(list(cross_modal_intermediates.iter_clean_noisy())) == [((2, 4, dim), (2, 3, 4, dim))]


def test_return_intermediates_variable_and_interspersed():
    torch.manual_seed(0)
    depth, dim = 3, 32
    model = _make_intermediates_model(dim = dim, depth = depth, include_extras = True)

    variable_batch = [
        [
            randint(0, 12, (4,)),
            ('image', randn(2, 2, 8)),
            'register',
            ('discrete', randint(0, 5, (3,))),
            randint(0, 12, (2,)),
            ('image', randn(2, 3, 8), False),  # withheld -> present in clean, None in noisy
            'class_token',
        ],
        [
            ('audio', randn(5, 6)),
            randint(0, 12, (3,)),
            ('image', randn(2, 2, 8)),
            'class_token',
        ],
    ]

    fixed_times = tensor([[0.3, 0.7], [0.4, 0.6]])
    _, intermediates = model(variable_batch, times = fixed_times, return_intermediates = True)

    assert intermediates.clean.keys == [
        ['text', 'image', 'register', 'discrete', 'text', 'image', 'class_token'],
        ['audio', 'text', 'image', 'class_token'],
    ]
    assert intermediates.noisy.keys == intermediates.clean.keys

    assert intermediates.clean.shape == [
        [(4, dim), (4, dim), (3, dim), (3, dim), (2, dim), (6, dim), (2, dim)],
        [(5, dim), (3, dim), (4, dim), (2, dim)],
    ]
    assert intermediates.noisy.shape == [
        [None, (4, dim), None, None, None, None, None],
        [(5, dim), None, (4, dim), None],
    ]
    assert to_shapes(intermediates.clean.layer(1)) == intermediates.clean.shape
    assert to_shapes(intermediates.noisy.layer(1)) == intermediates.noisy.shape

    # verify pre-norm (`hiddens[-1]`) vs post-norm (`last_hidden`) per MoT expert across clean & noisy

    image_expert_id = model.expert_key_to_id['image']
    for stream in (intermediates.clean, intermediates.noisy):
        for keys_row, pre_norm_row, post_norm_row, initial_row in zip(
            stream.keys, stream.hiddens[-1], stream.last_hidden, stream.initial_embeds
        ):
            for key, pre_norm, post_norm, initial in zip(keys_row, pre_norm_row, post_norm_row, initial_row):
                if post_norm is None:
                    assert pre_norm is None and initial is None
                    continue

                norm_layer = model.transformer.norm[image_expert_id if key == 'image' else 0]
                assert initial.shape == post_norm.shape
                assert torch.allclose(norm_layer(pre_norm), post_norm, atol = 1e-5)
                assert not torch.allclose(pre_norm, post_norm, atol = 1e-4)

    # autograd flows through both clean and noisy mirrored intermediates

    model.zero_grad()
    (
        intermediates.clean.layer(1)[0][1].sum()
        + intermediates.noisy.last_hidden[0][1].sum()
        + intermediates.clean.last_hidden[1][0].sum()
    ).backward()
    assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in model.transformer.parameters())

    # compiled vs naive parity for both block_causal = False and block_causal = True

    model.eval()
    clean_times = torch.ones_like(fixed_times)

    for block_causal in (False, True):
        model.modality_processing = 'auto'
        _, compiled_intermediates = model(variable_batch, times = clean_times, block_causal = block_causal, return_intermediates = True)
        model.modality_processing = 'naive'
        _, naive_intermediates = model(variable_batch, times = clean_times, block_causal = block_causal, return_intermediates = True)
        model.modality_processing = 'auto'

        if not block_causal:
            assert compiled_intermediates.clean is None and compiled_intermediates.noisy is None
            _assert_trees_close(compiled_intermediates.last_hidden, naive_intermediates.last_hidden)
            _assert_trees_close(compiled_intermediates.layer(-1), naive_intermediates.layer(-1))
        else:
            _assert_trees_close(compiled_intermediates.clean.last_hidden, naive_intermediates.clean.last_hidden)
            _assert_trees_close(compiled_intermediates.noisy.last_hidden, naive_intermediates.noisy.last_hidden)

    # return_loss = False, return_embed = True, stop_at_layer

    logits, inference_intermediates = model(variable_batch, return_loss = False, return_intermediates = True)
    assert logits.shape[0] == 2 and inference_intermediates.clean is None and inference_intermediates.noisy is None
    assert inference_intermediates.shape == intermediates.clean.shape
    assert inference_intermediates.select('class_token').shape == (2, 2, dim)

    (embeddings, _), embed_intermediates = model(variable_batch, return_embed = True, return_intermediates = True)
    assert embeddings.shape[0] == 2 and embed_intermediates.clean is None and embed_intermediates.noisy is None
    assert embed_intermediates.select('discrete', combine = 'cat').shape == (3, dim)

    _, early_inference = model(variable_batch, return_loss = False, stop_at_layer = 1, return_intermediates = True)
    assert len(early_inference.hiddens) == 2 and early_inference.last_hidden is None
    assert early_inference.layer(1)[0][1].shape == (4, dim)

    # reordered sequences, mixed text-only sample, withheld mismatch, and separate_intermediates = True

    first_text, second_text = randint(0, 12, (4,)), randint(0, 12, (4,))
    reordered_batch = [
        [first_text, ('image', randn(2, 2, 8)), ('audio', randn(3, 6))],
        [('audio', randn(3, 6)), second_text, ('image', randn(2, 2, 8))],
    ]
    _, reordered = model(reordered_batch, return_intermediates = True, pad_text_intermediates = True)
    assert reordered.clean.shape == [[(4, dim), (4, dim), (3, dim)], [(3, dim), (4, dim), (4, dim)]]
    assert reordered.select('image').shape == {'clean': (2, 4, dim), 'noisy': (2, 4, dim)}

    mixed_text_only_batch = [[randint(0, 12, (3,)), ('image', randn(2, 2, 8))], [randint(0, 12, (5,))]]
    _, mixed_text_only = model(mixed_text_only_batch, return_intermediates = True)
    assert mixed_text_only.noisy.shape == [[None, (4, dim)], [None]]
    assert len(list(mixed_text_only.iter_clean_noisy())) == 1

    withheld_mismatch_batch = [
        [first_text, ('image', randn(2, 2, 8), False)],
        [second_text, ('image', randn(2, 2, 8))],
    ]
    _, withheld_mismatch = model(withheld_mismatch_batch, return_intermediates = True)
    assert withheld_mismatch.noisy.shape == [[None, None], [None, (4, dim)]]
    assert len(list(withheld_mismatch.iter_clean_noisy(modality = 'image'))) == 1

    uniform_batch = [
        [first_text, ('image', randn(2, 2, 8))],
        [second_text, ('image', randn(2, 2, 8))],
    ]
    _, forced_separate = model(uniform_batch, return_intermediates = True, separate_intermediates = True)
    assert forced_separate.clean.shape == [[(4, dim), (4, dim)], [(4, dim), (4, dim)]]
    assert forced_separate.noisy.shape == [[None, (4, dim)], [None, (4, dim)]]


def test_return_intermediates_pad_text_masks():
    torch.manual_seed(0)
    dim = 24
    model = _make_intermediates_model(dim = dim, depth = 2)

    short_text, long_text = randint(0, 12, (3,)), randint(0, 12, (6,))
    variable_text_batch = [
        [short_text, ('image', randn(2, 2, 8)), ('image', randn(2, 2, 8))],
        [long_text,  ('image', randn(2, 2, 8)), ('image', randn(2, 2, 8))],
    ]

    # default (pad_text_intermediates = False) -> per-sample list without batch dim

    _, unpadded = model(variable_text_batch, return_intermediates = True)
    assert unpadded.clean.shape == [[(3, dim), (4, dim), (4, dim)], [(6, dim), (4, dim), (4, dim)]]
    assert unpadded.noisy.shape == [[None, (4, dim), (4, dim)], [None, (4, dim), (4, dim)]]

    # pad_text_intermediates = True -> keeps batch dim, zero-pads text with boolean .masks

    _, padded = model(variable_text_batch, return_intermediates = True, pad_text_intermediates = True)
    padded_text, _, _ = padded.clean.last_hidden
    text_mask, first_image_mask, second_image_mask = padded.clean.masks

    assert padded.clean.shape == [(2, 6, dim), (2, 4, dim), (2, 4, dim)]
    assert to_shapes(padded.clean.masks) == [(2, 6), None, None]
    assert padded.noisy.masks is None
    assert first_image_mask is None and second_image_mask is None
    assert text_mask.dtype == torch.bool
    assert text_mask[0].tolist() == [True, True, True, False, False, False]
    assert text_mask[1].tolist() == [True] * 6
    assert torch.all(padded_text[0, 3:] == 0.)
    assert torch.all(padded.clean.layer(0)[0][0, 3:] == 0.)

    # padded positions produce zero gradients into model weights

    model.zero_grad()
    padded_text[0, 3:].sum().backward()
    assert all(param.grad is None or param.grad.abs().max().item() == 0. for param in model.parameters())

    # select('text') preserves .mask across stack / cat / unbind / to(dtype = float64)

    selected_text = padded.clean.select('text')
    assert selected_text.shape == (2, 6, dim) and torch.equal(selected_text.mask, text_mask)
    assert selected_text.stack().mask.shape == (2, 1, 6)
    assert selected_text.stack().cat().mask.shape == (2, 6)
    assert selected_text.unbind(dim = 0)[0].mask.tolist() == [True, True, True, False, False, False]

    cast_padded = padded.detach().clone().to(dtype = torch.float64).cpu()
    assert cast_padded.clean.last_hidden[0].dtype == torch.float64
    assert cast_padded.clean.masks[0].dtype == torch.bool

    # multi-occurrence variable text + mixed padded/unpadded text keep exact 1-to-1 mask alignment

    multi_text_batch = [
        [randint(0, 12, (3,)), ('image', randn(2, 2, 8)), randint(0, 12, (4,))],
        [randint(0, 12, (5,)), ('image', randn(2, 2, 8)), randint(0, 12, (1,))],
    ]
    _, multi_text = model(multi_text_batch, return_intermediates = True, pad_text_intermediates = True)
    assert multi_text.clean.shape == [(2, 5, dim), (2, 4, dim), (2, 4, dim)]
    assert to_shapes(multi_text.clean.masks) == [(2, 5), None, (2, 4)]

    concat_multi_text = multi_text.clean.select('text', combine = 'cat')
    assert concat_multi_text.shape == (2, 9, dim)
    assert concat_multi_text.mask[0].tolist() == [True, True, True, False, False, True, True, True, True]
    assert concat_multi_text.mask[1].tolist() == [True, True, True, True, True, True, False, False, False]

    mixed_pad_batch = [
        [randint(0, 12, (3,)), ('image', randn(2, 2, 8)), randint(0, 12, (2,))],
        [randint(0, 12, (5,)), ('image', randn(2, 2, 8)), randint(0, 12, (2,))],
    ]
    _, mixed_pad = model(mixed_pad_batch, return_intermediates = True, pad_text_intermediates = True)
    assert to_shapes(mixed_pad.clean.masks) == [(2, 5), None, None]

    mixed_text_cat = mixed_pad.clean.select('text', combine = 'cat')
    assert mixed_text_cat.shape == (2, 7, dim)
    assert mixed_text_cat.mask[0].tolist() == [True, True, True, False, False, True, True]
    assert mixed_text_cat.mask[1].tolist() == [True] * 7


def test_return_intermediates_researcher_helpers():
    torch.manual_seed(0)
    depth, dim = 2, 24
    model = _make_intermediates_model(dim = dim, depth = depth).eval()

    first_text, second_text = randint(0, 12, (4,)), randint(0, 12, (4,))
    uniform_batch = [
        [first_text,  ('image', randn(2, 2, 8)), ('image', randn(2, 2, 8))],
        [second_text, ('image', randn(2, 2, 8)), ('image', randn(2, 2, 8))],
    ]
    _, intermediates = model(uniform_batch, times = tensor([[0.2, 0.5], [0.3, 0.7]]), return_intermediates = True)

    # .select() across stream pairs and single streams (auto / stack / cat / list)

    image_pair = intermediates.select('image')
    assert image_pair.shape == {'clean': (2, 2, 4, dim), 'noisy': (2, 2, 4, dim)}
    assert to_shapes(image_pair.layer(0)) == {'clean': (2, 2, 4, dim), 'noisy': (2, 2, 4, dim)}
    assert to_shapes(image_pair.stack_hiddens(dim = 1)) == {'clean': (2, depth, 2, 4, dim), 'noisy': (2, depth, 2, 4, dim)}
    assert image_pair.cat().shape == {'clean': (2, 8, dim), 'noisy': (2, 8, dim)}
    assert to_shapes(image_pair.unbind(dim = 1)) == [
        {'clean': (2, 4, dim), 'noisy': (2, 4, dim)},
        {'clean': (2, 4, dim), 'noisy': (2, 4, dim)},
    ]
    assert stack_intermediates(image_pair.unbind(dim = 1), dim = 1).shape == {'clean': (2, 2, 4, dim), 'noisy': (2, 2, 4, dim)}
    assert intermediates.clean.select('image', combine = 'cat').shape == (2, 8, dim)
    assert intermediates.clean.select('text', combine = 'stack').shape == (2, 1, 4, dim)
    assert intermediates.select('text').noisy is None

    image_listed = intermediates.clean.select('image', combine = 'list')
    assert image_listed.shape == [(2, 4, dim), (2, 4, dim)]
    assert torch.allclose(image_listed.stack().last_hidden, image_pair.clean.last_hidden, atol = 1e-6)
    assert torch.allclose(image_listed.cat().last_hidden, image_pair.clean.cat().last_hidden, atol = 1e-6)

    unbound_clean = image_pair.clean.unbind(dim = 1)
    assert torch.allclose(stack_intermediates(unbound_clean, dim = 1).last_hidden, image_pair.clean.last_hidden, atol = 1e-6)
    assert torch.allclose(cat_intermediates(unbound_clean, dim = -2).last_hidden, image_pair.clean.cat().last_hidden, atol = 1e-6)

    # .modality_keys, .by_modality(), and .noisy.stack() skip all-None slots cleanly

    assert intermediates.noisy.modality_keys == ('image',)
    assert set(intermediates.noisy.by_modality()) == {'image'}
    assert intermediates.noisy.stack().shape == (2, 2, 4, dim)

    by_modality = intermediates.by_modality()
    assert set(by_modality) == {'text', 'image'}
    assert by_modality['image'].shape == {'clean': (2, 2, 4, dim), 'noisy': (2, 2, 4, dim)}

    # .iter_clean_noisy() yields 1-to-1 diffused pairs (with optional modality filter & return_keys = True)

    keyed_pairs = list(intermediates.iter_clean_noisy(clean_layer = 0, noisy_layer = 0, return_keys = True))
    assert to_shapes(keyed_pairs) == [
        ('image', (2, 4, dim), (2, 4, dim)),
        ('image', (2, 4, dim), (2, 4, dim)),
    ]

    # .stack_hiddens() and .map() preserve exact nested structure

    assert to_shapes(intermediates.clean.stack_hiddens(dim = 1)) == [(2, depth, 4, dim), (2, depth, 4, dim), (2, depth, 4, dim)]
    assert to_shapes(intermediates.noisy.stack_hiddens(dim = 1, layers = (0,), include_initial = True, include_last = True)) == [
        None, (2, 3, 4, dim), (2, 3, 4, dim)
    ]
    assert image_pair.clean.stack_hiddens(dim = 1).shape == (2, depth, 2, 4, dim)

    pooled = intermediates.map(lambda hidden: hidden.mean(dim = -2))
    assert pooled.clean.shape == [(2, dim), (2, dim), (2, dim)]
    assert pooled.noisy.shape == [None, (2, dim), (2, dim)]

    # variable & unequal occurrence shapes: auto list / cat packing / strict stack asserts

    unequal_batch = [
        [first_text,  ('image', randn(2, 2, 8)), ('image', randn(2, 3, 8))],
        [second_text, ('image', randn(2, 2, 8)), ('image', randn(2, 3, 8))],
    ]
    _, unequal = model(unequal_batch, return_intermediates = True)
    assert unequal.clean.select('image').shape == [(2, 4, dim), (2, 6, dim)]
    assert unequal.clean.select('image', combine = 'cat').shape == (2, 10, dim)

    ragged_batch = [[first_text, ('image', randn(2, 2, 8))], [randint(0, 12, (6,))]]
    _, ragged = model(ragged_batch, return_intermediates = True)
    assert ragged.select('image', combine = 'cat').shape == {'clean': (4, dim), 'noisy': (4, dim)}
    assert to_shapes(ragged.clean.stack_hiddens(dim = 0)) == [[(depth, 4, dim), (depth, 4, dim)], [(depth, 6, dim)]]

    # strict asserts on invalid operations & feature-dim cat guard

    single_image = intermediates.clean.select('image').unbind(dim = 1)[0]
    for invalid_call in (
        lambda: intermediates.select('nonexistent'),
        lambda: intermediates.select('image', combine = 'invalid'),
        lambda: unequal.clean.select('image', combine = 'stack'),
        lambda: ragged.clean.select('image', combine = 'stack'),
        lambda: LayerIntermediates().stack(),
        lambda: LayerIntermediates().cat(),
        lambda: LayerIntermediates().unbind(),
        lambda: LayerIntermediates().layer(0),
        lambda: single_image.cat(dim = 1),
        lambda: single_image.cat(dim = -1),
        lambda: image_pair.clean.cat(dim = 2),
        lambda: LayerIntermediates(hiddens = [randn(2, 4, dim)]).stack_hiddens(include_last = True),
        lambda: LayerIntermediates(hiddens = [randn(2, 4, dim)]).stack_hiddens(include_initial = True),
    ):
        with pytest.raises(AssertionError):
            invalid_call()


def test_return_intermediates_fast_paths_and_kv_decode():
    torch.manual_seed(0)
    depth, dim = 2, 24
    model = _make_intermediates_model(dim = dim, depth = depth, include_extras = True).eval()

    # single-tensor fast paths: bare Tensor when uniform, list[Tensor] when ragged or separated

    _, text_intermediates = model(randint(0, 12, (2, 7)), return_intermediates = True)
    assert text_intermediates.clean is None and text_intermediates.noisy is None
    assert isinstance(text_intermediates.last_hidden, torch.Tensor)
    assert text_intermediates.shape == (2, 6, dim)
    assert text_intermediates.select('text').shape == (2, 6, dim)

    _, modality_intermediates = model(randn(2, 2, 2, 8), modality_type = 'image', return_intermediates = True)
    assert modality_intermediates.clean is None and modality_intermediates.noisy is None
    assert isinstance(modality_intermediates.last_hidden, torch.Tensor)
    assert modality_intermediates.shape == (2, 4, dim)

    _, separated_modality = model(randn(2, 2, 2, 8), modality_type = 'image', return_intermediates = True, separate_intermediates = True)
    assert separated_modality.shape == [(4, dim), (4, dim)]
    assert separated_modality.select('image').shape == (2, 4, dim)

    _, discrete_unpadded = model(randint(0, 5, (2, 3)), modality_type = 'discrete', return_intermediates = True)
    assert discrete_unpadded.shape == (2, 3, dim)

    discrete_padded_ragged = tensor([[1, 2, 3, model.ignore_index], [0, 4, model.ignore_index, model.ignore_index]])
    _, discrete_ragged = model(discrete_padded_ragged, modality_type = 'discrete', return_intermediates = True)
    assert discrete_ragged.shape == [(3, dim), (2, dim)]

    discrete_padded_uniform = tensor([[1, 2, model.ignore_index], [0, 4, model.ignore_index]])
    _, discrete_uniform = model(discrete_padded_uniform, modality_type = 'discrete', return_intermediates = True)
    assert discrete_uniform.shape == (2, 2, dim)

    # KV-cache decode (text and modality)

    _, kv_cache = model([[randint(0, 12, (3,))]], return_loss = False, return_kv_cache = True)

    _, kv_text = model(
        [[randint(0, 12, (1,))]], cache = kv_cache, decode_length = 1,
        decoding_text_or_modality = 'text', return_intermediates = True
    )
    assert kv_text.clean is None and kv_text.noisy is None
    assert kv_text.shape == [(1, 1, dim)]
    assert kv_text.select('text').shape == (1, 1, dim)

    _, kv_modality = model(
        [[('image', randn(2, 2, 8))]], times = tensor([[0.5]]), cache = kv_cache, decode_length = 4,
        decoding_text_or_modality = 'modality', return_embed = True, return_intermediates = True
    )
    assert kv_modality.clean is None and kv_modality.noisy is None
    assert kv_modality.shape == [(1, 4, dim)]
    assert kv_modality.select('image').shape == (1, 4, dim)

    # legacy integer modality keys + direct Transformer forward

    legacy_model = Transfusion(
        num_text_tokens = 10, dim_latent = (4, 6), modality_default_shape = ((2,), (3,)),
        transformer = dict(dim = 16, depth = 2, heads = 2, dim_head = 8, flash = False),
    ).eval()
    _, legacy = legacy_model([[randint(0, 10, (3,)), (0, randn(2, 4)), (1, randn(3, 6))]], return_intermediates = True)
    assert legacy.clean.keys == ['text', 0, 1]
    assert legacy.clean.shape == [(1, 3, 16), (1, 2, 16), (1, 3, 16)]
    assert legacy.noisy.shape == [None, (1, 2, 16), (1, 3, 16)]
    assert legacy.select(0).shape == {'clean': (1, 2, 16), 'noisy': (1, 2, 16)}
    assert legacy.select('text').noisy is None

    transformer_output, transformer_intermediates = legacy_model.transformer(randn(2, 5, 16), return_intermediates = True)
    assert len(transformer_intermediates.hiddens) == 2 and torch.equal(transformer_intermediates.last_hidden, transformer_output)
    assert torch.allclose(legacy_model.transformer.norm[0](transformer_intermediates.hiddens[-1]), transformer_intermediates.last_hidden, atol = 1e-6)

    # stride-2 encoder/decoder + block_causal_context_noise + prob_uncond + SelfMaskedRepTraining

    patched_model = Transfusion(
        num_text_tokens = 12,
        block_causal = True,
        block_causal_context_noise = 0.2,
        prob_uncond = 1.0,
        modalities = dict(
            image = Modality(
                dim_latent = 4,
                channel_first = True,
                default_shape = (4, 4),
                pre_post_enc_dec = (
                    nn.Conv2d(4, dim, kernel_size = 2, stride = 2),
                    nn.ConvTranspose2d(dim, 4, kernel_size = 2, stride = 2),
                ),
            )
        ),
        transformer = dict(dim = dim, depth = 2, heads = 4, dim_head = 6, flash = False),
    )
    first_text, second_text = randint(0, 12, (4,)), randint(0, 12, (4,))
    _, patched = patched_model(
        [[first_text, ('image', randn(4, 4, 4))], [second_text, ('image', randn(4, 4, 4))]],
        return_intermediates = True
    )
    assert patched.clean.shape == [(2, 4, dim), (2, 4, dim)]
    assert patched.noisy.shape == [None, (2, 4, dim)]

    self_supervised = SelfMaskedRepTraining(model, student_layer = 0, teacher_layer = 1)
    self_supervised_loss, _ = self_supervised(
        [[first_text, ('image', randn(2, 2, 8))], [second_text, ('image', randn(2, 2, 8))]],
        return_intermediates = True,
        pad_text_intermediates = True,
        separate_intermediates = True
    )
    assert self_supervised_loss.ndim == 0


def test_batched_modality_list_input_and_intermediates():
    torch.manual_seed(0)
    depth, dim = 2, 24
    model = _make_intermediates_model(dim = dim, depth = depth, include_extras = True).eval()

    batched_text = randint(0, 12, (2, 4))
    first_images = randn(2, 2, 2, 8)
    second_images = randn(2, 2, 2, 8)
    batched_discrete = randint(0, 5, (2, 3))
    custom_class_embeds = randn(2, 2, dim)

    batched_input = [
        batched_text,
        ('image', first_images),
        'register',
        ('discrete', batched_discrete),
        ModalityItem('image', second_images, 0.5),
        ('class_token', custom_class_embeds),
    ]
    per_sample_input = [
        [
            batched_text[index],
            ('image', first_images[index]),
            'register',
            ('discrete', batched_discrete[index]),
            ModalityItem('image', second_images[index], 0.5),
            ('class_token', custom_class_embeds[index]),
        ]
        for index in range(2)
    ]

    # exact numerical parity between batched-list input and per-sample list[list[...]]

    fixed_times = tensor([[0.2, 0.5], [0.3, 0.7]])
    torch.manual_seed(17)
    batched_loss, batched_intermediates = model(batched_input, times = fixed_times, return_intermediates = True)
    torch.manual_seed(17)
    per_sample_loss, per_sample_intermediates = model(per_sample_input, times = fixed_times, return_intermediates = True)

    assert torch.allclose(batched_loss, per_sample_loss, atol = 1e-6)
    _assert_trees_close(batched_intermediates.clean.last_hidden, per_sample_intermediates.clean.last_hidden, atol = 1e-6)
    _assert_trees_close(batched_intermediates.noisy.last_hidden, per_sample_intermediates.noisy.last_hidden, atol = 1e-6)

    # default intermediates mirror the batched modality list 1-to-1

    assert batched_intermediates.clean.keys == ['text', 'image', 'register', 'discrete', 'image', 'class_token']
    assert batched_intermediates.clean.shape == [(2, 4, dim), (2, 4, dim), (2, 3, dim), (2, 3, dim), (2, 4, dim), (2, 2, dim)]
    assert batched_intermediates.noisy.shape == [None, (2, 4, dim), None, None, (2, 4, dim), None]
    assert batched_intermediates.select('image').shape == {'clean': (2, 2, 4, dim), 'noisy': (2, 2, 4, dim)}

    # overrides work as usual: separate_intermediates = True, split_intermediates = False

    _, separated = model(batched_input, times = fixed_times, return_intermediates = True, separate_intermediates = True)
    assert separated.clean.shape == [
        [(4, dim), (4, dim), (3, dim), (3, dim), (4, dim), (2, dim)],
        [(4, dim), (4, dim), (3, dim), (3, dim), (4, dim), (2, dim)],
    ]
    assert separated.noisy.shape == [
        [None, (4, dim), None, None, (4, dim), None],
        [None, (4, dim), None, None, (4, dim), None],
    ]

    _, unsplit = model(batched_input, times = fixed_times, return_intermediates = True, split_intermediates = False)
    assert torch.is_tensor(unsplit.clean.last_hidden) and torch.is_tensor(unsplit.noisy.last_hidden)

    # inference (return_loss = False), return_embed, block_causal = False, xm_candidates, Chunk, and KV-cache decode

    _, inference = model(batched_input, return_loss = False, return_intermediates = True)
    assert inference.clean is None and inference.noisy is None
    assert inference.shape == batched_intermediates.clean.shape

    _, non_block_causal = model(batched_input, block_causal = False, return_intermediates = True)
    assert non_block_causal.clean is None and non_block_causal.noisy is None
    assert non_block_causal.shape == batched_intermediates.clean.shape

    _, cross_modal = model([batched_text, ('image', first_images)], times = tensor([[0.4], [0.6]]), xm_candidates = 3, return_intermediates = True)
    assert cross_modal.clean.shape == [(2, 4, dim), (2, 4, dim)]
    assert cross_modal.noisy.shape == [None, (2, 3, 4, dim)]

    chunked_input = [
        (batched_text, torch.ones(2, 4)),
        Chunk(('image', first_images), tag = 'observation', ignore = 'text'),
        Chunk('register', tag = 'registers', attended_by = 'all'),
    ]
    _, chunked = model(chunked_input, return_intermediates = True)
    assert chunked.clean.shape == [(2, 4, dim), (2, 4, dim), (2, 3, dim)]
    assert chunked.noisy.shape == [None, (2, 4, dim), None]

    # batched loss_weight variants: broadcast False, per-sample bool tensor, per-token weights, and autograd

    _, all_withheld = model([batched_text, ('image', first_images, False)], return_intermediates = True)
    assert all_withheld.clean.shape == [(2, 4, dim), (2, 4, dim)]
    assert all_withheld.noisy is None

    _, mixed_withheld = model([batched_text, ('image', first_images, tensor([True, False]))], return_intermediates = True)
    assert mixed_withheld.clean.shape == [[(4, dim), (4, dim)], [(4, dim), (4, dim)]]
    assert mixed_withheld.noisy.shape == [[None, (4, dim)], [None, None]]
    assert len(list(mixed_withheld.iter_clean_noisy(modality = 'image'))) == 1

    _, per_token_weighted = model([batched_text, ('image', first_images, torch.ones(2, 2, 2))], return_intermediates = True)
    assert per_token_weighted.clean.shape == [(2, 4, dim), (2, 4, dim)]
    assert per_token_weighted.noisy.shape == [None, (2, 4, dim)]

    grad_images = randn(2, 2, 2, 8, requires_grad = True)
    grad_loss, _ = model([batched_text, ('image', grad_images)], return_intermediates = True)
    grad_loss.backward()
    assert grad_images.grad is not None and grad_images.grad.abs().sum() > 0

    # single-element batched list, batch_size = 1, KV-cache decode, legacy bare float, and SelfMaskedRepTraining

    _, text_list = model([batched_text], return_intermediates = True)
    assert text_list.clean.shape == [(2, 4, dim)] and text_list.noisy is None

    _, batch_one = model([randint(0, 12, (1, 4)), ('image', randn(1, 2, 2, 8))], return_intermediates = True)
    assert batch_one.clean.shape == [(1, 4, dim), (1, 4, dim)] and batch_one.noisy.shape == [None, (1, 4, dim)]

    _, kv_cache = model([randint(0, 12, (2, 3))], return_loss = False, return_kv_cache = True)
    _, kv_text = model([randint(0, 12, (2, 1))], cache = kv_cache, decode_length = 1, decoding_text_or_modality = 'text', return_intermediates = True)
    assert kv_text.shape == [(2, 1, dim)]

    legacy_model = Transfusion(
        num_text_tokens = 10, dim_latent = 4, modality_default_shape = (2,),
        transformer = dict(dim = 16, depth = 2, heads = 2, dim_head = 8, flash = False),
    ).eval()
    _, legacy = legacy_model([randint(0, 10, (2, 3)), randn(2, 2, 4)], return_intermediates = True)
    assert legacy.clean.shape == [(2, 3, 16), (2, 2, 16)] and legacy.noisy.shape == [None, (2, 2, 16)]

    self_supervised = SelfMaskedRepTraining(model, student_layer = 0, teacher_layer = 1)
    self_supervised_loss, _ = self_supervised([batched_text, ('image', first_images)])
    assert self_supervised_loss.ndim == 0

    velocity_consistency_loss = model([batched_text, ('image', first_images)], velocity_consistency_ema_model = deepcopy(model))
    assert velocity_consistency_loss.ndim == 0 and torch.isfinite(velocity_consistency_loss)

    _, learned_tokens = model([batched_text, ('image', first_images), 'class_token'], return_loss = False, return_learned_tokens = True)
    assert len(learned_tokens['class_token']) == 2 and learned_tokens['class_token'][0].shape == (1, 2, dim)

    # strict guards on malformed batched lists

    for invalid_call in (
        lambda: model([[batched_text[0]], ('image', first_images)]),                          # mixed per-sample & batched
        lambda: model([batched_text, ('image', randn(3, 2, 2, 8))]),                          # mismatched batch sizes
        lambda: model(['register', 'class_token']),                                           # no tensors to infer batch size
        lambda: model([batched_text, ('image', first_images, tensor([True, False, True]))]),  # mismatched loss_weight batch
        lambda: model([batched_text, ('class_token', randn(2, dim))]),                        # wrong custom learned embed ndim
    ):
        with pytest.raises(AssertionError):
            invalid_call()

    with pytest.raises((AssertionError, BeartypeCallHintParamViolation)):
        model([randint(0, 12, (4,))])  # 1D unbatched text tensor rejected


def test_block_causal_omit_last_clean():
    torch.manual_seed(0)
    depth, dim = 2, 24
    model = _make_intermediates_model(dim = dim, depth = depth, include_extras = True).eval()

    batched_text = randint(0, 12, (2, 4))
    first_images = randn(2, 2, 2, 8)
    second_images = randn(2, 2, 2, 8)

    # 1. single trailing modality: omits C_last (+ <eom>/<eos>), saves tokens, exact noisy/flow parity

    single_batch = [batched_text, ('image', first_images)]
    single_times = tensor([[0.3], [0.7]])

    omitted_losses = []

    for strategy in ('auto', 'naive'):
        model.modality_processing = strategy

        torch.manual_seed(21)
        _, kept = model(single_batch, times = single_times, return_intermediates = True, block_causal_keep_last_clean = True)
        torch.manual_seed(21)
        omitted_loss, omitted = model(single_batch, times = single_times, return_intermediates = True, block_causal_keep_last_clean = False)
        omitted_losses.append(omitted_loss)

        torch.manual_seed(21)
        _, kept_unsplit = model(single_batch, times = single_times, return_intermediates = True, split_intermediates = False, block_causal_keep_last_clean = True)
        torch.manual_seed(21)
        _, omitted_unsplit = model(single_batch, times = single_times, return_intermediates = True, split_intermediates = False, block_causal_keep_last_clean = False)

        # clean stream drops the 4 image tokens + <eom> (5 tokens shorter)
        assert kept_unsplit.clean.shape[1] - omitted_unsplit.clean.shape[1] == 5
        assert omitted_unsplit.noisy.shape == kept_unsplit.noisy.shape

        assert omitted.clean.shape == [(2, 4, dim), None]
        assert omitted.noisy.shape == [None, (2, 4, dim)]
        _assert_trees_close(omitted.clean.last_hidden[0], kept.clean.last_hidden[0], atol = 1e-5)
        _assert_trees_close(omitted.noisy.last_hidden[1], kept.noisy.last_hidden[1], atol = 1e-5)

        selected_image = omitted.select('image')
        assert selected_image.shape == {'clean': None, 'noisy': (2, 4, dim)}
        assert set(omitted.by_modality()) == {'text', 'image'}
        assert list(omitted.iter_clean_noisy()) == []

    assert torch.allclose(omitted_losses[0], omitted_losses[1], atol = 1e-5)

    # 2. multi-occurrence modality (partial group clean scatter): keeps C_0, omits C_1, exact parity

    multi_batch = [batched_text, ('image', first_images), ('image', second_images)]
    multi_times = tensor([[0.2, 0.5], [0.3, 0.8]])

    for strategy in ('auto', 'naive'):
        model.modality_processing = strategy

        torch.manual_seed(31)
        _, kept_multi = model(multi_batch, times = multi_times, return_intermediates = True, block_causal_keep_last_clean = True)
        torch.manual_seed(31)
        _, omitted_multi = model(multi_batch, times = multi_times, return_intermediates = True, block_causal_keep_last_clean = False)

        assert omitted_multi.clean.shape == [(2, 4, dim), (2, 4, dim), None]
        assert omitted_multi.noisy.shape == [None, (2, 4, dim), (2, 4, dim)]
        _assert_trees_close(omitted_multi.clean.last_hidden[:2], kept_multi.clean.last_hidden[:2], atol = 1e-5)
        _assert_trees_close(omitted_multi.noisy.last_hidden, kept_multi.noisy.last_hidden, atol = 1e-5)
        assert to_shapes(list(omitted_multi.iter_clean_noisy())) == [((2, 4, dim), (2, 4, dim))]

    model.modality_processing = 'auto'

    # 3. trailing text / learned tokens keep C_last automatically; mixed batch mirrors per-sample cleanly

    _, with_learned = model([batched_text, ('image', first_images), 'class_token'], return_intermediates = True, block_causal_keep_last_clean = False)
    assert with_learned.clean.shape == [(2, 4, dim), (2, 4, dim), (2, 2, dim)]
    assert with_learned.noisy.shape == [None, (2, 4, dim), None]

    mixed_batch = [
        [batched_text[0], ('image', first_images[0])],
        [batched_text[1], ('image', first_images[1]), randint(0, 12, (3,))],
    ]
    _, mixed_omitted = model(mixed_batch, return_intermediates = True, block_causal_keep_last_clean = False)
    assert mixed_omitted.clean.shape == [[(4, dim), None], [(4, dim), (4, dim), (3, dim)]]
    assert mixed_omitted.noisy.shape == [[None, (4, dim)], [None, (4, dim), None]]
    assert len(list(mixed_omitted.iter_clean_noisy())) == 1

    # 4. flat strategy, xm_candidates, attn_rules, init-level flag + forward override, EMA, and SelfMaskedRepTraining

    heterogeneous_batch = [
        [batched_text[0], ('image', randn(2, 2, 8)), ('image', randn(2, 3, 8))],
        [batched_text[1], ('image', randn(2, 2, 8)), ('image', randn(3, 3, 8))],
    ]
    model.modality_processing = 'flat'
    _, flat_omitted = model(heterogeneous_batch, return_intermediates = True, block_causal_keep_last_clean = False)
    assert flat_omitted.clean.shape == [[(4, dim), (4, dim), None], [(4, dim), (4, dim), None]]
    assert flat_omitted.noisy.shape == [[None, (4, dim), (6, dim)], [None, (4, dim), (9, dim)]]
    model.modality_processing = 'auto'

    _, cross_modal = model(
        single_batch, times = single_times, xm_candidates = 3,
        attn_rules = {('image', 'text'): 'causal'},
        return_intermediates = True, block_causal_keep_last_clean = False
    )
    assert cross_modal.clean.shape == [(2, 4, dim), None]
    assert cross_modal.noisy.shape == [None, (2, 3, 4, dim)]

    omit_default_model = Transfusion(
        num_text_tokens = 12,
        block_causal = True,
        block_causal_keep_last_clean = False,
        block_causal_context_noise = 0.2,
        prob_uncond = 0.,
        modalities = dict(
            image = Modality(
                dim_latent = 4,
                channel_first = True,
                default_shape = (4, 4),
                add_pos_emb = True,
                pre_post_enc_dec = (
                    nn.Conv2d(4, dim, kernel_size = 2, stride = 2),
                    nn.ConvTranspose2d(dim, 4, kernel_size = 2, stride = 2),
                ),
            )
        ),
        transformer = dict(dim = dim, depth = 2, heads = 4, dim_head = 6, flash = False),
    )
    patched_batch = [batched_text, ('image', randn(2, 4, 4, 4))]
    patched_loss, patched_omitted = omit_default_model(patched_batch, return_intermediates = True)
    patched_loss.backward()
    assert patched_omitted.clean.shape == [(2, 4, dim), None]
    assert patched_omitted.noisy.shape == [None, (2, 4, dim)]

    _, overridden_kept = omit_default_model(patched_batch, return_intermediates = True, block_causal_keep_last_clean = True)
    assert overridden_kept.clean.shape == [(2, 4, dim), (2, 4, dim)]

    velocity_consistency_loss = omit_default_model(patched_batch, velocity_consistency_ema_model = deepcopy(omit_default_model))
    assert velocity_consistency_loss.ndim == 0 and torch.isfinite(velocity_consistency_loss)

    self_supervised = SelfMaskedRepTraining(omit_default_model, student_layer = 0, teacher_layer = 1)
    self_supervised_loss, _ = self_supervised(patched_batch)
    assert self_supervised_loss.ndim == 0 and torch.isfinite(self_supervised_loss)


def _rollout_next(model, prompt = None, *, seed = None, max_steps = 80, step_fn = None, **kw):
    if exists(seed):
        torch.manual_seed(seed)
    ctx, acc, steps = None, [], []
    for i in range(max_steps):
        call_kw = step_fn(i, ctx) if exists(step_fn) else kw
        delta, ctx = model.sample_next(prompt if not exists(ctx) else None, prefilled = ctx, **call_kw)
        steps.append(delta)
        acc.extend(delta)
        if ctx.is_done:
            break
    return acc, ctx, steps


@param('cfg_scale', (1.0, 2.5))
@param('text_temperature', (0.0, 0.9))
def test_step_by_step_sampling_parity(cfg_scale: float, text_temperature: float):
    torch.manual_seed(0)

    model = Transfusion(
        num_text_tokens = 10,
        block_causal = True,
        modalities = dict(
            img = Modality(dim_latent = 4, channel_first = True, default_shape = (2, 2), add_pos_emb = True),
            code = Modality(num_tokens = 6, default_shape = (2,)),
            act = Modality(num_tokens = 5),
        ),
        transformer = dict(dim = 32, depth = 2, heads = 4, dim_head = 8, flash = False),
    )

    # text -> continuous img -> text -> shaped discrete -> consecutive img -> var discrete -> text -> eos
    seq = [tensor([1, 2, 3, 4]), ('img', randn(4, 2, 2)), tensor([5, 6]), ('code', tensor([2, 4])), ('img', randn(4, 2, 2)), ('act', tensor([1, 3, 0])), tensor([7, 8])]
    opt = torch.optim.Adam(model.parameters(), lr = 3e-2)
    for _ in range(90):
        opt.zero_grad()
        model([seq], prob_uncond = 0.).backward()
        opt.step()

    model.eval()
    prompt = tensor([1, 2])
    prefix = [tensor([model.sos_id, 1, 2])]
    kw = dict(max_length = 64, text_temperature = text_temperature, text_min_p = 0., cfg_scale = cfg_scale, modality_steps = 4)

    torch.manual_seed(123)
    full_uncached = model.sample_one(prompt, cache_kv = False, show_pbar = False, **kw)
    torch.manual_seed(123)
    full_cached = model.sample_one(prompt, cache_kv = True, show_pbar = False, **kw)
    assert_samples_equal(full_uncached, full_cached)

    mod_types = [it.modality_type for it in full_cached if isinstance(it, ModalityItem)]
    assert 'img' in mod_types and ('code' in mod_types or 'act' in mod_types)
    assert torch.is_tensor(full_cached[-1]) and int(full_cached[-1][-1].item()) == model.eos_id

    # one modality at a time vs 1 text token at a time
    acc_mod, ctx_mod, steps_mod = _rollout_next(model, prompt, seed = 123, max_steps = 30, **kw)
    acc_tok, ctx_tok, steps_tok = _rollout_next(model, prompt, seed = 123, max_steps = 80, max_text_tokens = 1, **kw)

    assert ctx_mod.is_done and ctx_tok.is_done and len(steps_tok) > len(steps_mod)
    assert all(sum(isinstance(it, ModalityItem) for it in d) <= 1 for d in steps_mod)
    assert any(len(d) == 1 and torch.is_tensor(d[0]) and d[0].numel() == 1 for d in steps_tok)

    for acc, ctx in ((acc_mod, ctx_mod), (acc_tok, ctx_tok)):
        assert_samples_equal(full_cached, tf_mod.concat_contiguous_text([*prefix, *acc]))
        assert_samples_equal(full_cached, model._finalize_samples(ctx.sample, return_unprocessed_modalities = False))

    assert (ctx_mod.seq_len, ctx_mod.tokens_seen, ctx_mod.chunk_metas, ctx_mod.chunk_rot_ends) == (
        ctx_tok.seq_len, ctx_tok.tokens_seen, ctx_tok.chunk_metas, ctx_tok.chunk_rot_ends
    )
    assert torch.allclose(ctx_mod.cache, ctx_tok.cache, atol = 1e-5)
    assert torch.allclose(ctx_mod.last_logits, ctx_tok.last_logits, atol = 1e-5)

    # post-EOS no-op + return_prefilled = False + uncached step-limit parity + pre_forced_logits recovery
    noop, ctx_noop = model.sample_next(prefilled = ctx_mod, **kw)
    assert noop == [] and ctx_noop.is_done and ctx_noop.seq_len == ctx_mod.seq_len

    for step_kw in (dict(), dict(max_text_tokens = 1)):
        torch.manual_seed(123)
        u_step = model.sample_one(prompt, cache_kv = False, show_pbar = False, max_modalities = 1, return_only_generated = True, **step_kw, **kw)
        torch.manual_seed(123)
        c_step, c_ctx = model.sample_next(prompt, **step_kw, **kw)
        torch.manual_seed(123)
        bare_step = model.sample_next(prompt, return_prefilled = False, **step_kw, **kw)
        assert_samples_equal(u_step, c_step)
        assert_samples_equal(c_step, bare_step)

        if text_temperature == 0. and not step_kw and c_ctx.has_forced_tail:
            stripped = c_ctx.strip_forced_prefix()
            assert exists(c_ctx.pre_forced_logits) and stripped.seq_len == c_ctx.seq_len - 1
            resampled, _ = model.sample_next(prefilled = stripped, max_text_tokens = 1, **kw)
            assert torch.equal(resampled[0], c_step[0][-1:])

    if text_temperature == 0.:
        torch.manual_seed(77)
        ref_empty = model.sample_one(None, cache_kv = False, show_pbar = False, **{**kw, 'max_length': 48})
        acc_empty, _, _ = _rollout_next(model, None, seed = 77, max_steps = 30, **{**kw, 'max_length': 48})
        assert_samples_equal(ref_empty, tf_mod.concat_contiguous_text([tensor([model.sos_id]), *acc_empty]))


@param('cfg_scale', (1.0, 2.5))
def test_closed_loop_env_rollout(cfg_scale: float):
    torch.manual_seed(7)
    dec_calls = [0]

    class TrackDecoder(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.scale = nn.Parameter(torch.full((d,), 2.0))
        def forward(self, x):
            dec_calls[0] += 1
            return x * self.scale

    action_dec = TrackDecoder(5)
    model = Transfusion(
        num_text_tokens = 16,
        block_causal = True,
        modality_experts = True,
        modalities = dict(
            video = Modality(dim_latent = 8, channel_first = True, default_shape = (2, 2, 2)),
            obs = Modality(dim_latent = 8, channel_first = True, default_shape = (2, 2), encoder = nn.Conv2d(3, 8, 2, stride = 2), normalize_latent = True),
            actions = Modality(dim_latent = 5, default_shape = (4,), decoder = action_dec, normalize_latent = True, expert = 'action'),
            q = Modality(num_learned_tokens = 1, attend_to = ('video', 'obs', 'actions'), head = nn.Linear(32, 1), expert = 'q'),
        ),
        transformer = dict(dim = 32, depth = 2, heads = 4, dim_head = 8, flash = False),
    )

    model([[tensor([1, 2]), ('video', randn(8, 2, 2, 2)), ('obs', randn(3, 4, 4)), ('actions', randn(4, 5) * 3. + 1.)]])
    model.eval()

    text, demo_video = tensor([3, 7, 11]), randn(8, 2, 2, 2)
    demo_ctx = model.prefill([text, ('video', demo_video)], cache_uncond = True)
    obs_seq, noises = [randn(3, 4, 4) for _ in range(4)], [randn(4, 5) for _ in range(4)]

    ctx, saved_ctx_1, history_raw, actions = demo_ctx, None, [text, ('video', demo_video)], []
    orig_fwd, max_q_lens = model.transformer.forward, []
    step_kw = dict(force_modality_at_start = ('actions', (4,)), modality_steps = 4, cfg_scale = cfg_scale, return_without_prompt = True)

    for t in range(4):
        step_max_q, dec_calls[0] = 0, 0
        def spy(x, *a, **k):
            nonlocal step_max_q
            step_max_q = max(step_max_q, x.shape[1])
            return orig_fwd(x, *a, **k)

        with patch.object(model.transformer, 'forward', side_effect = spy):
            out_t, ctx = model.sample_next([('obs', obs_seq[t])], prefilled = ctx, init_modality_noise = noises[t], **step_kw)

        max_q_lens.append(step_max_q)
        assert dec_calls[0] == 1 and len(out_t) == 1 and out_t[0].modality_type == 'actions'
        actions.append(out_t[0].tensor)

        history_raw.append(('obs', obs_seq[t]))
        ref_t = model.sample_one(history_raw, init_modality_noise = noises[t], cache_kv = False, max_modalities = 1, show_pbar = False, **step_kw)
        assert torch.allclose(out_t[0].tensor, ref_t[0].tensor, atol = 1e-4)

        history_raw.append(('actions', out_t[0].tensor / action_dec.scale.detach()))
        assert torch.allclose(
            model.forward_learned_tokens(['q'], prefilled = ctx)['q'][0],
            model.forward_learned_tokens([[*history_raw, 'q']])['q'][0],
            atol = 1e-4
        )
        if t == 1:
            saved_ctx_1 = ctx

    # strictly O(1) per-step compute for both cond and CFG + immutable branching + batched rollout parity
    assert max(max_q_lens) < demo_ctx.seq_len
    if cfg_scale != 1.0:
        assert exists(ctx.uncond) and ctx.uncond.seq_len == ctx.seq_len

    saved_len, branch_noise = saved_ctx_1.seq_len, randn(4, 5)
    out_a, _ = model.sample_next([('obs', randn(3, 4, 4))], prefilled = saved_ctx_1, init_modality_noise = branch_noise, **step_kw)
    out_b, _ = model.sample_next([('obs', randn(3, 4, 4))], prefilled = saved_ctx_1, init_modality_noise = branch_noise, **step_kw)
    assert saved_ctx_1.seq_len == saved_len and not torch.allclose(out_a[0].tensor, out_b[0].tensor, atol = 1e-4)

    vec_ctxs = [demo_ctx, demo_ctx]
    for t in range(3):
        outs, vec_ctxs = model.sample_next_many([[('obs', obs_seq[t])], [('obs', randn(3, 4, 4))]], prefilled = vec_ctxs, init_modality_noise = noises[t], **step_kw)
        assert torch.allclose(outs[0][0].tensor, actions[t], atol = 1e-4)

    assert model.sample_many([], return_prefilled = True) == ([], [])


def test_step_by_step_batched_cfg_rules_and_guidance():
    torch.manual_seed(3)

    model = Transfusion(
        num_text_tokens = 12,
        model_output_clean = True,
        modality_experts = True,
        modalities = dict(
            img = Modality(dim_latent = 4, default_shape = (2,), self_attn = 'causal', attend_to = ('text', 'img'), expert = 'img'),
            tag = Modality(num_tokens = 5, default_shape = (1,), expert = 'tag'),
            seq = Modality(num_tokens = 4),
            q = Modality(num_learned_tokens = 1, attend_to = ('text', 'img'), head = nn.Linear(32, 1)),
        ),
        transformer = dict(dim = 32, depth = 2, heads = 4, dim_head = 8, flash = False),
    )

    batch = [
        [tensor([1, 2, 3])],                                                        # early EOS
        [tensor([4, 5]), ('img', randn(2, 4)), tensor([6]), ('tag', tensor([2]))],  # causal img + len-1 shaped discrete
        [tensor([7]), ('seq', tensor([1, 3])), ('img', randn(2, 4)), tensor([8])],  # var discrete + consecutive img
    ]
    opt = torch.optim.Adam(model.parameters(), lr = 3e-2)
    for _ in range(90):
        opt.zero_grad()
        model(batch, prob_uncond = 0.).backward()
        opt.step()
    model.eval()

    prompts = [tensor([1]), tensor([4]), tensor([7])]
    prefixes = [[tensor([model.sos_id, int(p.item())])] for p in prompts]
    kw = dict(text_temperature = 0., cfg_scale = 2.0, modality_steps = 3, max_length = 48)

    # 1. batched async-EOS parity (1-modality and 1-text-token) with custom attn_rules + MoT + model_output_clean
    torch.manual_seed(99)
    full_many = model.sample_many(prompts, show_pbar = False, **kw)

    for step_kw, max_steps in ((dict(), 30), (dict(max_text_tokens = 1), 80)):
        torch.manual_seed(99)
        ctxs, acc, saw_async = None, [[] for _ in prompts], False
        for _ in range(max_steps):
            deltas, ctxs = model.sample_next_many(prompts if not exists(ctxs) else None, prefilled = ctxs, **step_kw, **kw)
            for i, d in enumerate(deltas):
                acc[i].extend(d)
            saw_async |= any(c.is_done for c in ctxs) and not all(c.is_done for c in ctxs)
            if all(c.is_done for c in ctxs):
                break
        assert all(c.is_done for c in ctxs) and saw_async
        for i in range(len(prompts)):
            assert_samples_equal(full_many[i], tf_mod.concat_contiguous_text([*prefixes[i], *acc[i]]))

    # 2. explicit `uncond_prompt` CFG across 1-modality, 1-token, mixed text caps, direct `sample_one`, and post-EOS resume
    u_prompt = tensor([9, 10, 11])
    uc_kw = dict(text_temperature = 0., cfg_scale = 2.5, modality_steps = 3, max_length = 48)

    torch.manual_seed(42)
    ref_uc = model.sample_one(tensor([4]), uncond_prompt = u_prompt, cache_kv = False, show_pbar = False, **uc_kw)

    caps = (1, 2, None, 1, None)
    schedules = (
        lambda i, c: dict(uncond_prompt = u_prompt if not exists(c) else None, **uc_kw),
        lambda i, c: dict(uncond_prompt = u_prompt if not exists(c) else None, max_text_tokens = 1, **uc_kw),
        lambda i, c: dict(uncond_prompt = u_prompt if not exists(c) else None, max_text_tokens = caps[i % len(caps)], **uc_kw),
    )
    for sched in schedules:
        acc, ctx_u, _ = _rollout_next(model, tensor([4]), seed = 42, max_steps = 60, step_fn = sched)
        assert ctx_u.is_done
        assert_samples_equal(ref_uc, tf_mod.concat_contiguous_text([tensor([model.sos_id, 4]), *acc]))

    # direct `sample_one(..., max_modalities = 1, return_prefilled = True)` + extending finished context resets `is_done`
    torch.manual_seed(42)
    ctx_d, acc_d = None, []
    for _ in range(30):
        d, ctx_d = model.sample_one(
            tensor([4]) if not exists(ctx_d) else None, prefilled = ctx_d,
            uncond_prompt = u_prompt if not exists(ctx_d) else None,
            max_modalities = 1, return_only_generated = True, return_prefilled = True, show_pbar = False, **uc_kw
        )
        acc_d.extend(d)
        if ctx_d.is_done:
            break
    assert_samples_equal(ref_uc, tf_mod.concat_contiguous_text([tensor([model.sos_id, 4]), *acc_d]))

    resumed_out, ctx_res = model.sample_next(tensor([1, 2]), prefilled = ctx_d, force_modality_at_start = ('img', (2,)), modality_steps = 2, cfg_scale = 1.0, return_without_prompt = True)
    assert len(resumed_out) == 1 and resumed_out[0].modality_type == 'img' and not ctx_res.is_done

    # commit_context_time < 1 parity (cached one-shot == 1-token step-by-step)
    cct_kw = dict(text_temperature = 0., cfg_scale = 2.0, modality_steps = 3, commit_context_time = 0.85, max_length = 48)
    torch.manual_seed(55)
    ref_cct = model.sample_one(tensor([4]), cache_kv = True, show_pbar = False, **cct_kw)
    acc_cct, ctx_cct, _ = _rollout_next(model, tensor([4]), seed = 55, max_steps = 60, max_text_tokens = 1, **cct_kw)
    assert ctx_cct.is_done
    assert_samples_equal(ref_cct, tf_mod.concat_contiguous_text([tensor([model.sos_id, 4]), *acc_cct]))

    # 3. prefilled-aware `velocity_guide_fn` parity (step-by-step == one-shot)
    lens_oneshot, lens_step = [], []
    def make_guide(log):
        def guide(x, v, t, *, prefilled, **_):
            log.append(prefilled[0].seq_len)
            return v + 0.1 * model.forward_learned_tokens(['q'], prefilled = prefilled)['q'][0].mean()
        return guide

    vg_kw = dict(text_temperature = 0., cfg_scale = 1.0, modality_steps = 3, max_length = 32)
    torch.manual_seed(17)
    ref_vg = model.sample_one(tensor([4]), velocity_guide_fn = make_guide(lens_oneshot), show_pbar = False, **vg_kw)
    acc_vg, ctx_vg, _ = _rollout_next(model, tensor([4]), seed = 17, max_steps = 30, velocity_guide_fn = make_guide(lens_step), **vg_kw)
    assert ctx_vg.is_done and len(lens_oneshot) > 0 and lens_oneshot == lens_step
    assert_samples_equal(ref_vg, tf_mod.concat_contiguous_text([tensor([model.sos_id, 4]), *acc_vg]))

    # 4. different-length explicit `uncond_prompt` multi-step CFG rollout stays O(1) and matches from-scratch
    u_diff = tensor([1, 2, 3, 4, 5])
    ctx_diff = model.prefill(tensor([4]), uncond_prompt = u_diff)
    h_cond, h_uncond = [tensor([4])], [u_diff]
    for step_i in range(3):
        n_i, obs_i = randn(2, 4), (('img', randn(2, 4)) if step_i > 0 else None)
        out_i, ctx_diff = model.sample_next([obs_i] if exists(obs_i) else None, prefilled = ctx_diff, force_modality_at_start = ('img', (2,)), init_modality_noise = n_i, modality_steps = 3, cfg_scale = 2.5, return_without_prompt = True)
        assert exists(ctx_diff.uncond) and ctx_diff.uncond.seq_len != ctx_diff.seq_len
        if exists(obs_i):
            h_cond.append(obs_i)
            h_uncond.append(obs_i)
        ref_i = model.sample_one(h_cond, uncond_prompt = h_uncond, force_modality_at_start = ('img', (2,)), init_modality_noise = n_i, modality_steps = 3, cfg_scale = 2.5, cache_kv = False, max_modalities = 1, return_without_prompt = True, show_pbar = False)
        assert torch.allclose(out_i[0].tensor, ref_i[0].tensor, atol = 1e-4)
        h_cond.append(('img', out_i[0].tensor))
        h_uncond.append(('img', out_i[0].tensor))


@param('use_ada_norm', (False, True))
@param('use_attn_res', (False, True))
def test_standalone_mot_transformer(
    use_ada_norm: bool,
    use_attn_res: bool
):
    model = Transformer(
        dim = 32,
        depth = 2,
        heads = 4,
        dim_head = 8,
        ff_dim_inner = 48,
        ff_swiglu = True,
        ff_kwargs = dict(bias = False),
        attn_kwargs = dict(gate_values = False, softcap_value = None),
        unet_skips = False,
        qk_rmsnorm = False,
        use_ada_norm = use_ada_norm,
        use_attn_res = use_attn_res,
        num_experts = 3,
        flash = False
    )

    assert exists(model.to_time_cond) == use_ada_norm
    assert all(exists(attn_res) == use_attn_res for *_, attn_res in model.layers)
    assert all(ff.fn.dim_inner == 48 for _, _, ff, _ in model.layers)

    param_sets = [set(id(p) for p in model.expert_parameters(i)) for i in range(3)]
    assert set().union(*param_sets) == {id(p) for p in model.parameters()}
    assert sum(map(len, param_sets)) == len(list(model.parameters()))

    x = randn(2, 9, 32)
    mask = torch.ones((2, 9, 9), dtype = torch.bool)
    mask[:, :4, 6:] = False

    route = build_expert_route(tensor([0, 0, 0, 0, 1, 1, 2, 2, 2]).expand(2, -1), 3)
    assert isinstance(route, ExpertRoute) and route.is_sorted

    out, hiddens, inter = model(x, attn_mask = mask, expert_ids = route, return_hiddens = True, return_intermediates = True)
    assert out.shape == x.shape and len(hiddens) == 2 and len(inter.hiddens) == 2
    out.sum().backward()

    if not use_ada_norm:
        assert all(exists(p.grad) and p.grad.abs().sum() > 0 for p in model.parameters())

        with pytest.raises(AssertionError):
            model(x, times = tensor([0.5, 0.5]))

    # interleaved routing and inactive expert skipping

    interleaved = tensor([0, 2, 1, 0, 1, 2, 0, 2, 0]).expand(2, -1)
    assert model(x, attn_mask = mask, expert_ids = interleaved).shape == x.shape

    model.zero_grad()
    subset_route = build_expert_route(tensor([0, 0, 2, 2]).expand(2, -1), 3)
    model(randn(2, 4, 32), expert_ids = subset_route).sum().backward()
    assert all(not exists(p.grad) for p in model.expert_parameters(1))

def test_transfusion_without_ada_norm_and_attn_res():
    model = Transfusion(
        num_text_tokens = 12,
        modalities = dict(cls = Modality(num_learned_tokens = 1, head = nn.Linear(16, 4), expert = 'cls')),
        transformer = dict(dim = 16, depth = 2, heads = 2, dim_head = 8, use_ada_norm = False, use_attn_res = False, flash = False)
    )

    model(randint(0, 12, (2, 6))).backward()
    assert len(model.expert_parameters('cls')) > 0
    assert model.forward_learned_tokens([[randint(0, 12, (4,)), 'cls']])['cls'][0].shape == (1, 1, 4)

    flow_model = Transfusion(
        num_text_tokens = 12,
        modalities = dict(img = Modality(dim_latent = 4, default_shape = (2,))),
        transformer = dict(dim = 16, depth = 2, heads = 2, dim_head = 8, use_ada_norm = False, use_attn_res = False, flash = False)
    )

    with pytest.raises(AssertionError):
        flow_model([[randint(0, 12, (4,)), ('img', randn(2, 4))]])

