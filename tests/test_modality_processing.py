import array
import math
import os
from copy import deepcopy
from unittest.mock import patch

import pytest

import torch
from torch import nn, randint, randn, tensor

from transfusion_pytorch import nim as nim_mod
from transfusion_pytorch.transfusion import Transfusion, Modality, WelfordNormalizer, build_expert_route, exists
from transfusion_pytorch.modality_processing import (
    PROCESSING_STRATEGIES,
    DEFAULT_PROCESSING_STRATEGY,
    validate_processing_strategy,
    assert_strategies_equivalent,
    weighted_token_loss,
    _flat_axial_indices_cpu,
    _repeat_index_tensor,
    _build_sequence_masks,
    _DeviceArena,
    run_compiled_forward_prep
)

def build_model(**overrides):
    kwargs = dict(
        num_text_tokens = 8,
        dim_latent = 16,
        modality_default_shape = (4, 4),
        model_output_clean = False,
        transformer = dict(
            dim = 16,
            depth = 1,
            use_flex_attn = False
        )
    )
    kwargs.update(overrides)
    return Transfusion(**kwargs).eval()

def make_batch(batch = 2, text_len = 7, image_shape = (4, 4), num_images = 1, modality_type = 0):
    sample = [randint(0, 8, (text_len,))]

    for _ in range(num_images):
        sample.append((modality_type, randn(*image_shape, 16)))
        sample.append(randint(0, 8, (3,)))

    return [sample for _ in range(batch)]

# registry and defaults

def test_auto_is_default_and_registered():
    assert DEFAULT_PROCESSING_STRATEGY == 'auto'
    assert 'auto' in PROCESSING_STRATEGIES
    assert set(PROCESSING_STRATEGIES) == {'naive', 'grouped', 'flat', 'hybrid', 'auto'}

    model = build_model()
    assert model.modality_processing == 'auto'

def test_explicit_strategy_override():
    for strategy in PROCESSING_STRATEGIES:
        model = build_model(modality_processing = strategy)
        assert model.modality_processing == strategy

def test_unknown_strategy_raises():
    with pytest.raises(AssertionError):
        build_model(modality_processing = 'not-a-strategy')

def test_validate_processing_strategy():
    for name in PROCESSING_STRATEGIES:
        assert validate_processing_strategy(name) == name

    with pytest.raises(AssertionError):
        validate_processing_strategy('not-a-strategy')

# live compiled strategy correctness - equivalent to `naive` on every profile (both standard & block-causal)

def test_auto_equivalence_all_profiles():
    profiles = []

    model = build_model()
    profiles.append((model, make_batch(num_images = 2), torch.ones(2, 2)))

    model = build_model(dim_latent = 16, modality_default_shape = (4, 4), channel_first_latent = True)
    profiles.append((model, [
        [randint(0, 8, (7,)), (0, randn(16, 4, 4)), randint(0, 8, (3,)), (0, randn(16, 5, 6))],
        [randint(0, 8, (2,)), (0, randn(16, 6, 6)), (0, randn(16, 4, 4)), randint(0, 8, (9,))]
    ], torch.ones(2, 2)))

    model = build_model(modality_default_shape = ())
    profiles.append((model, [
        [randint(0, 8, (7,)), (0, randn(16)), randint(0, 8, (3,)), (0, randn(16))],
        [randint(0, 8, (2,)), (0, randn(16)), randint(0, 8, (9,))]
    ], torch.ones(2, 2)))

    model = build_model(add_pos_emb = True, modality_num_dim = 2)
    profiles.append((model, make_batch(num_images = 2), torch.ones(2, 2)))

    model = build_model(dim_latent = (16, 8), modality_default_shape = ((4, 4), (8,)), model_output_clean = True)
    profiles.append((model, [
        [randint(0, 8, (7,)), (0, randn(4, 4, 16)), randint(0, 8, (3,)), (1, randn(8, 8))],
        [randint(0, 8, (2,)), (0, randn(4, 4, 16)), (1, randn(8, 8)), randint(0, 8, (9,))]
    ], torch.ones(2, 2)))

    for model, batch, times in profiles:
        assert_strategies_equivalent(model, batch, times, need_axial_pos_emb = False, return_loss = True, return_embed = False, block_causal = False)
        assert_strategies_equivalent(model, batch, times, need_axial_pos_emb = False, return_loss = True, return_embed = False, block_causal = True)
        assert_strategies_equivalent(model, batch, times, need_axial_pos_emb = False, return_loss = False, return_embed = True)

        if model.modality_default_shape != ((),):
            assert_strategies_equivalent(model, batch, times, need_axial_pos_emb = True, return_loss = True, return_embed = False)

# auto strategy end to end through the model

def test_auto_end_to_end_training():
    model = Transfusion(
        num_text_tokens = 12,
        dim_latent = 384,
        channel_first_latent = True,
        modality_default_shape = (4, 4),
        add_pos_emb = True,
        modality_encoder = nn.Conv2d(3, 384, 3, padding = 1),
        transformer = dict(
            dim = 512,
            depth = 2
        ),
        modality_processing = 'auto'
    )

    optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3)

    for _ in range(3):
        batch = [
            [randint(0, 12, (16,)), randn(3, 8, 8), randint(0, 12, (8,)), randn(3, 7, 7)],
            [randint(0, 12, (16,)), randn(3, 8, 5), randint(0, 12, (5,)), randn(3, 2, 16), randint(0, 12, (9,))]
        ]

        loss = model(batch)

        assert torch.isfinite(loss)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

def test_auto_text_only_training():
    # text only training goes through the `is_text_only` forward path (a single int tensor),
    # which bypasses the modality processing entirely

    model = build_model()

    batch = randint(0, 8, (2, 7))

    loss = model(batch)

    assert torch.isfinite(loss)

def test_auto_text_only_compiled_path():
    # a list batch of text-only samples compiles with zero modality groups and matches naive

    model = build_model()
    batch = [[randint(0, 8, (7,))] for _ in range(2)]

    out = assert_strategies_equivalent(
        model, batch, torch.empty(2, 0),
        need_axial_pos_emb = False, return_loss = True, return_embed = False
    )
    assert out['auto'].plan.groups == []
    assert out['auto'].plan.total_tokens == 14

def test_auto_decoding_path():
    # the return_embed path used when sampling modality tokens

    model = build_model()

    batch = make_batch(num_images = 2)

    embed, get_pred_flows = model(batch, return_embed = True, return_loss = False)

    assert torch.isfinite(embed).all()

    for modality_type, pred_flows in get_pred_flows.items():
        for pred_flow in pred_flows:
            assert torch.isfinite(pred_flow(embed)).all()

def test_auto_across_strategy_explicit_models_train_identically():
    # with the same seed, every strategy (explicit and auto) must produce identical training

    losses = {}

    for strategy in ('naive', 'grouped', 'flat', 'hybrid', 'auto'):
        torch.manual_seed(1)
        model = build_model(modality_processing = strategy)

        batch = make_batch(num_images = 2)
        times = torch.ones(2, 2)

        from unittest import mock

        with mock.patch('torch.randn_like', side_effect = lambda t: torch.zeros_like(t)):
            loss = model(batch)

        losses[strategy] = loss.item()

    assert len(set(losses.values())) == 1, losses

# each modality instance gets its own time (`default_modality_length_to_time_fn`) - loss must be identical across strategies

def test_distinct_times_per_instance():
    from unittest import mock

    batch = make_batch(num_images = 2)
    times = tensor([[0.5, 0.9], [0.3, 0.7]])

    losses = dict()

    for strategy in PROCESSING_STRATEGIES:
        torch.manual_seed(1)
        model = build_model(modality_processing = strategy)

        with mock.patch('torch.randn_like', side_effect = lambda t: torch.zeros_like(t)):
            losses[strategy] = model(batch, times = times).item()

    assert len(set(losses.values())) == 1, losses

# unet style (downsampling) encoders - token lengths must be derived from the *projected*
# tokens, not the raw input shapes, matching the reference `naive` strategy

def build_unet_model(**overrides):
    kwargs = dict(
        num_text_tokens = 10,
        dim_latent = 4,
        modality_default_shape = (14, 14),
        pre_post_transformer_enc_dec = (
            nn.Conv2d(4, 16, 3, 2, 1),
            nn.ConvTranspose2d(16, 4, 3, 2, 1, output_padding = 1),
        ),
        channel_first_latent = True,
        transformer = dict(dim = 16, depth = 1, use_flex_attn = False)
    )
    kwargs.update(overrides)
    return Transfusion(**kwargs).eval()

def make_unet_batch():
    return [
        [randint(0, 10, (8,)), (0, randn(4, 14, 14)), randint(0, 10, (4,)), (0, randn(4, 12, 12)), randint(0, 10, (4,))],
        [randint(0, 10, (6,)), (0, randn(4, 14, 14)), randint(0, 10, (5,)), (0, randn(4, 16, 16))]
    ]

def test_unet_encoder_equivalence_all_strategies():
    # the stride-2 conv encoder downsamples 14x14 -> 7x7 - every strategy must derive the
    # token lengths from the projected tokens, matching `naive`

    model = build_unet_model()
    batch = make_unet_batch()
    times = torch.ones(2, 2)

    assert_strategies_equivalent(model, batch, times, need_axial_pos_emb = False, return_loss = True, return_embed = False)
    assert_strategies_equivalent(model, batch, times, need_axial_pos_emb = False, return_loss = False, return_embed = True)

def test_unet_encoder_equivalence_with_pos_emb():
    model = build_unet_model(add_pos_emb = True, modality_num_dim = 2)
    batch = make_unet_batch()
    times = torch.ones(2, 2)

    assert_strategies_equivalent(model, batch, times, need_axial_pos_emb = True, return_loss = True, return_embed = False)

def test_unet_encoder_positions_use_projected_lengths():
    # 14x14 with stride 2 conv -> 7x7 projected tokens, so the recorded length is 49 not 196

    model = build_unet_model()
    batch = make_unet_batch()
    times = torch.ones(2, 2)

    prep = run_compiled_forward_prep(
        batch, times, None, model, model.device,
        strategy = 'grouped', prepend_sos_eos = False, return_loss = True, return_embed = False,
        need_axial_pos_emb = False, run_encoders = False, prob_uncond = 0.,
        need_velocity_matching = False, velocity_consistency_delta_time = 1e-3, block_causal = False
    )

    assert [list(row) for row in prep.plan.modality_positions] == [[(0, 15, 49), (0, 76, 36)], [(0, 13, 49), (0, 75, 64)]]
    assert prep.plan.total_tokens == 257

def test_unet_encoder_flat_falls_back_for_nonlinear_projection():
    from einops.layers.torch import Rearrange
    from transfusion_pytorch.modality_processing import latent_projection_is_linear

    model = build_unet_model()

    assert not latent_projection_is_linear(model.get_modality_info(0).latent_to_model)
    assert latent_projection_is_linear(nn.Sequential(Rearrange('b d ... -> b ... d'), nn.Linear(8, 16)), expected_rearrange = 'b d ... -> b ... d')
    assert not latent_projection_is_linear(Rearrange('b (h p1) (w p2) c -> b h w (p1 p2 c)', p1 = 2, p2 = 2))

    batch = make_unet_batch()
    times = torch.ones(2, 2)

    assert_strategies_equivalent(
        model, batch, times,
        need_axial_pos_emb = False, return_loss = True, return_embed = False,
        strategy_names = ('naive', 'flat')
    )

    # channel-last patchifying Rearrange falls back cleanly and keeps batch dim in stacked fallback
    _assert_forward_and_grads_match_naive(
        lambda **kw: Transfusion(
            num_text_tokens = 12,
            dim_latent = 4,
            channel_first_latent = False,
            modality_default_shape = (4, 4),
            pre_post_transformer_enc_dec = (
                nn.Sequential(Rearrange('b (h p1) (w p2) c -> b h w (p1 p2 c)', p1 = 2, p2 = 2), nn.Linear(16, 16)),
                nn.Sequential(nn.Linear(16, 16), Rearrange('b h w (p1 p2 c) -> b (h p1) (w p2) c', p1 = 2, p2 = 2)),
            ),
            prob_uncond = 0.0,
            transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2, use_flex_attn = False),
            **kw
        ),
        [[randint(0, 12, (4,)), (0, randn(4, 4, 4))], [randint(0, 12, (3,)), (0, randn(6, 6, 4))]],
        times = tensor([[0.3], [0.7]]),
        train_mode = False
    )

def test_unet_encoder_end_to_end_auto_training():
    torch.manual_seed(0)

    model = build_unet_model(modality_processing = 'auto').train()

    optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3)
    batch = make_unet_batch()

    for _ in range(3):
        loss = model(batch)

        assert torch.isfinite(loss)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

# weighted token loss & reconstruction loss with per-token weights

def test_weighted_token_loss_multidimensional_modalities():
    # all-ones per-token weight must equal scalar 1.0 weight and default None (no channel scaling bug)

    for channel_first in (False, True):
        token_loss = randn(4, 4, 16).abs() if not channel_first else randn(16, 4, 4).abs()

        loss = weighted_token_loss(token_loss, randn(16).abs(), channel_first = channel_first)
        assert torch.isfinite(loss)

        loss_ones = weighted_token_loss(token_loss, torch.ones(16), channel_first = channel_first)
        loss_scalar = weighted_token_loss(token_loss, 1.0, channel_first = channel_first)
        loss_none = weighted_token_loss(token_loss, channel_first = channel_first)

        assert torch.allclose(loss_ones, loss_scalar)
        assert torch.allclose(loss_ones, loss_none)

def test_reconstruction_loss_with_per_token_weights_all_strategies():
    # end-to-end training with reconstruction_loss_weight > 0 and per-token weights on 2D images

    batch = [
        [randint(0, 8, (4,)), (0, randn(16, 4, 4), torch.rand(16)), randint(0, 8, (2,))],
        [randint(0, 8, (3,)), (0, randn(16, 4, 4)), (0, randn(16, 4, 4), torch.rand(16))]
    ]

    for strategy in ('naive', 'grouped', 'flat', 'hybrid', 'auto'):
        model = Transfusion(
            num_text_tokens = 8,
            dim_latent = 16,
            channel_first_latent = True,
            modality_default_shape = (4, 4),
            reconstruction_loss_weight = 0.1,
            modality_processing = strategy,
            transformer = dict(dim = 16, depth = 1, use_flex_attn = False),
        )

        loss = model(batch)
        assert torch.isfinite(loss)
        loss.backward()

def test_reconstruction_loss_strategies_equivalence_with_per_token_weights():
    # every strategy produces equivalent recon loss closures on per-token weighted batches
    for channel_first in (False, True):
        model = build_model(
            dim_latent = 16,
            modality_default_shape = (4, 4),
            channel_first_latent = channel_first,
            reconstruction_loss_weight = 0.1
        )
        shape = (16, 4, 4) if channel_first else (4, 4, 16)
        w = torch.rand(16)
        batch = [
            [randint(0, 8, (4,)), (0, randn(*shape), w), randint(0, 8, (2,))],
            [randint(0, 8, (3,)), (0, randn(*shape)), (0, randn(*shape), w)]
        ]
        times = tensor([[0.3, 0.7], [0.4, 0.8]])

        assert_strategies_equivalent(model, batch, times, need_axial_pos_emb = False, return_loss = True, return_embed = False)

# LRU-cached compiled forward plan equivalence, gradients, and cache mechanics

def _assert_forward_and_grads_match_naive(build_fn, batch, times = None, *, train_mode = True, strategies = ('grouped', 'flat', 'hybrid', 'auto'), atol = 1e-5):
    from unittest import mock

    def run_one(strategy):
        torch.manual_seed(42)
        m = build_fn(modality_processing = strategy)
        m.train(train_mode)
        torch.manual_seed(123)
        with mock.patch('torch.randn_like', side_effect = lambda t: torch.zeros_like(t)):
            loss, breakdown = m(batch, times = times, return_breakdown = True)
        loss.backward()
        grads = {name: p.grad.clone() for name, p in m.named_parameters() if p.grad is not None}
        return loss.detach(), breakdown, grads

    ref_loss, ref_bd, ref_grads = run_one('naive')

    for strat in strategies:
        loss, bd, grads = run_one(strat)
        assert torch.allclose(loss, ref_loss, atol = atol), f'{strat}: loss {loss.item()} != naive {ref_loss.item()}'
        assert torch.allclose(bd.text, ref_bd.text, atol = atol), f'{strat}: text_loss mismatch'
        assert len(bd.flow) == len(ref_bd.flow), f'{strat}: flow count mismatch'
        for f_c, f_r in zip(bd.flow, ref_bd.flow):
            assert torch.allclose(f_c, f_r, atol = atol), f'{strat}: flow_loss mismatch'
        assert set(grads.keys()) == set(ref_grads.keys()), f'{strat}: grad param keys mismatch'
        for name, ref_g in ref_grads.items():
            assert torch.allclose(grads[name], ref_g, atol = atol), f'{strat}: grad mismatch on {name} (max diff {(grads[name] - ref_g).abs().max().item()})'

def test_compiled_plan_forward_and_gradient_equivalence_mnist_and_cfg():
    from einops import rearrange

    class PatchEnc(nn.Module):
        def forward(self, x):
            x = rearrange(x, '... 1 (h p1) (w p2) -> ... h w (p1 p2)', p1 = 2, p2 = 2)
            return rearrange(x, 'b ... d -> b d ...') * 2 - 1

    batch = [[tensor(i % 10), randn(1, 8, 8)] for i in range(4)]
    times = tensor([[0.2], [0.5], [0.8], [0.3]])

    _assert_forward_and_grads_match_naive(
        lambda **kw: Transfusion(
            num_text_tokens = 10,
            dim_latent = 4,
            modality_default_shape = (4, 4),
            modality_encoder = PatchEnc(),
            add_pos_emb = True,
            modality_num_dim = 2,
            prob_uncond = 0.5,
            channel_first_latent = True,
            transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
            **kw
        ),
        batch,
        times = times,
        train_mode = True
    )

def test_compiled_plan_forward_and_gradient_equivalence_unet():
    batch = [
        [tensor(1), randn(4, 8, 8)],
        [tensor(2), randn(4, 8, 8)],
        [tensor(3), randn(4, 8, 8)],
    ]
    times = tensor([[0.3], [0.6], [0.9]])

    _assert_forward_and_grads_match_naive(
        lambda **kw: Transfusion(
            num_text_tokens = 10,
            dim_latent = 4,
            modality_default_shape = (8, 8),
            pre_post_transformer_enc_dec = (
                nn.Conv2d(4, 16, 3, 2, 1),
                nn.ConvTranspose2d(16, 4, 3, 2, 1, output_padding = 1),
            ),
            add_pos_emb = True,
            modality_num_dim = 2,
            channel_first_latent = True,
            prob_uncond = 0.0,
            transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
            **kw
        ),
        batch,
        times = times,
        train_mode = True
    )

def test_compiled_plan_forward_and_gradient_equivalence_varied_multimodal_and_clean():
    batch = [
        [randint(0, 8, (5,)), (0, randn(8, 3, 3)), randint(0, 8, (3,)), (1, randn(4, 6))],
        [randint(0, 8, (2,)), (0, randn(8, 2, 4)), (1, randn(6, 6)), randint(0, 8, (4,))],
    ]
    times = tensor([[0.25, 0.75], [0.4, 0.6]])

    for model_output_clean in (False, True):
        _assert_forward_and_grads_match_naive(
            lambda **kw: Transfusion(
                num_text_tokens = 8,
                dim_latent = (8, 6),
                channel_first_latent = (True, False),
                modality_default_shape = ((3, 3), (4,)),
                add_pos_emb = (True, False),
                modality_num_dim = (2, 1),
                model_output_clean = model_output_clean,
                reconstruction_loss_weight = 0.2,
                prob_uncond = 0.0,
                transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
                **kw
            ),
            batch,
            times = times,
            train_mode = False
        )

def test_compiled_plan_forward_and_gradient_equivalence_custom_weights_and_exclusions():
    from transfusion_pytorch.modality_processing import run_compiled_forward_prep, apply_clean_context_times

    w_mod = torch.rand(9)
    w_txt = torch.tensor([1., 0., 0.5, 1.])
    batch = [
        [(randint(0, 8, (4,)), w_txt), (0, randn(3, 3, 16), 0.5), (0, randn(3, 3, 16), False)],
        [(randint(0, 8, (3,)), False), (0, randn(3, 3, 16), w_mod), (0, randn(3, 3, 16), 0.)],
    ]
    times = tensor([[0.3, 0.7], [0.4, 0.8]])

    for prob_uncond, train_mode in ((0.0, False), (0.5, True)):
        _assert_forward_and_grads_match_naive(
            lambda **kw: Transfusion(
                num_text_tokens = 8,
                dim_latent = 16,
                modality_default_shape = (3, 3),
                reconstruction_loss_weight = 0.15,
                prob_uncond = prob_uncond,
                transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
                **kw
            ),
            batch,
            times = times,
            train_mode = train_mode
        )

    # zero-weight prompt pruning, scalar spec caching, and all-zero text loss

    model = build_model(modality_processing = 'auto', prob_uncond = 0.0)
    prompt_batch = [
        [(randint(0, 8, (10,)), 0.), (0, randn(3, 3, 16), 0.), randint(0, 8, (2,))],
        [(randint(0, 8, (8,)), False), (0, randn(3, 3, 16), 0.), randint(0, 8, (3,))]
    ]
    prep_kwargs = dict(
        strategy = 'auto',
        return_loss = True,
        return_embed = False,
        need_axial_pos_emb = False,
        run_encoders = True,
        prob_uncond = 0.0,
        need_velocity_matching = False,
        velocity_consistency_delta_time = 1e-3,
        block_causal = True
    )

    prep = run_compiled_forward_prep(prompt_batch, tensor([[0.3], [0.7]]), None, model, model.device, prepend_sos_eos = True, **prep_kwargs)
    prep_cached = run_compiled_forward_prep(prompt_batch, tensor([[0.3], [0.7]]), None, model, model.device, prepend_sos_eos = True, **prep_kwargs)

    assert prep.text_weights is None
    assert prep.text_loss_sel.numel() < prep.plan.text_loss_sel.numel()
    assert prep_cached.plan._custom_spec_cache.hits == 1
    assert prep_cached.text_loss_sel is prep.text_loss_sel

    empty_batch = [[(randint(0, 8, (5,)), 0.), (0, randn(3, 3, 16), 0.)]]
    prep_empty = run_compiled_forward_prep(empty_batch, tensor([[0.5]]), None, model, model.device, prepend_sos_eos = False, **prep_kwargs)

    assert prep_empty.text_loss_sel is None
    assert prep_empty.plan.text_loss(torch.randn(1, prep_empty.plan.seq_len, model.dim), prep_empty, model).item() == 0.0

    # withheld coordinate fills: uniform column slice, strided, and ragged

    base = torch.rand(4, 3)
    coord_cases = (
        [(b, 0) for b in range(4)],
        [(b, c) for b in range(4) for c in (0, 1)],
        [(0, 0), (2, 0)],
        [(0, 2), (1, 0), (3, 1)]
    )

    for coords in coord_cases:
        filled = apply_clean_context_times(base, coords)
        expected = base.clone()
        for r, c in coords:
            expected[r, c] = 1.
        assert torch.equal(filled, expected)

def test_compiled_plan_lru_cache_hits_and_eviction():
    from transfusion_pytorch.modality_processing import get_lru_cache, LRUCache, ByteBudgetLRUCache

    # verify LRUCache promotes MRU on get and evicts true LRU (not FIFO)
    lru = LRUCache(max_size = 2)
    lru.put('hot', 1)
    lru.put('cold', 2)
    assert lru.get('hot') == 1 # 'hot' is now MRU
    lru.put('new', 3)          # 'cold' must be evicted, 'hot' must survive
    assert lru.get('hot') == 1
    assert lru.get('cold') is None
    assert lru.get('new') == 3

    # verify ByteBudgetLRUCache enforces byte budget
    bb = ByteBudgetLRUCache(max_size = 10, max_bytes = 256)
    t1 = torch.zeros(64, dtype = torch.uint8) # 64 bytes
    t2 = torch.zeros(64, dtype = torch.uint8)
    t3 = torch.zeros(64, dtype = torch.uint8)
    t4 = torch.zeros(64, dtype = torch.uint8)
    t5 = torch.zeros(64, dtype = torch.uint8)
    for idx, t in enumerate((t1, t2, t3, t4, t5)):
        bb.get_or_build(idx, lambda t = t: t)
    assert bb.total_bytes <= 256
    assert 0 not in bb.store # oldest evicted by byte budget

    # verify end-to-end Transfusion hits `_forward_plan_cache` across different tensor values of same shape
    model = build_model(modality_processing = 'auto')
    b1 = make_batch(batch = 2, text_len = 5, image_shape = (4, 4), num_images = 1)
    b2 = make_batch(batch = 2, text_len = 5, image_shape = (4, 4), num_images = 1)
    model(b1)
    model(b2)
    cache = get_lru_cache(model, '_forward_plan_cache')
    assert cache.misses == 1
    assert cache.hits == 1

def test_compiled_plan_edge_cases():
    from copy import deepcopy
    from unittest import mock

    # 1. times with extra trailing columns + input list non-mutation
    model = build_model(modality_processing = 'auto')
    batch = make_batch(batch = 2, text_len = 4, image_shape = (4, 4), num_images = 1)
    orig_lens = [len(s) for s in batch]
    loss = model(batch, times = torch.ones(2, 3))
    assert torch.isfinite(loss)
    assert [len(s) for s in batch] == orig_lens

    # 2. user-supplied ignore_index (-1, -100, 999) tokens inside text + zero-dim modalities match naive
    for ig in (-1, -100, 999):
        batch_ig = [
            [tensor([1, ig, 3, 4]), (0, randn(16))],
            [tensor([2, 3, ig]), (0, randn(16)), tensor([5, 6])],
        ]
        _assert_forward_and_grads_match_naive(
            lambda **kw: Transfusion(
                num_text_tokens = 8,
                dim_latent = 16,
                modality_default_shape = (),
                ignore_index = ig,
                prob_uncond = 0.0,
                transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
                **kw
            ),
            batch_ig,
            times = tensor([[0.4], [0.7]]),
            train_mode = False
        )

    # 3. dynamic-shape projection triggers shape guard and recompiles cleanly
    class DynamicProj(nn.Module):
        def __init__(self):
            super().__init__()
            self.stride = 1
            self.proj = nn.Linear(16, 16)
        def forward(self, x):
            y = self.proj(x)
            return y[:, ::self.stride, ::self.stride, :]

    dyn = DynamicProj()
    dyn_model = Transfusion(
        num_text_tokens = 8,
        dim_latent = 16,
        modality_default_shape = (4, 4),
        pre_post_transformer_enc_dec = (dyn, nn.Linear(16, 16)),
        modality_processing = 'auto',
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2)
    )
    b_dyn = make_batch(batch = 2, text_len = 4, image_shape = (4, 4), num_images = 1)
    assert torch.isfinite(dyn_model(b_dyn))
    dyn.stride = 2
    # output shape changed from (4, 4) to (2, 2) for same input shape - shape guard must recompile
    dyn_model.model_to_latent_projs[0] = nn.Sequential(
        nn.Linear(16, 16),
    )
    # verify no crash on return_embed path when projected shape changed
    embed, gpf = dyn_model(b_dyn, return_embed = True, return_loss = False)
    assert gpf[0][0](embed).shape == (2, 2, 16)

    # 4. velocity consistency equivalence between naive and auto
    torch.manual_seed(7)
    m_naive = build_model(modality_processing = 'naive')
    ema_naive = deepcopy(m_naive)
    torch.manual_seed(7)
    m_auto = build_model(modality_processing = 'auto')
    ema_auto = deepcopy(m_auto)

    b_vc = make_batch(batch = 2, text_len = 4, image_shape = (4, 4), num_images = 2)
    t_vc = tensor([[0.2, 0.6], [0.3, 0.8]])
    with mock.patch('torch.randn_like', side_effect = lambda t: torch.zeros_like(t)):
        l_n, bd_n = m_naive(b_vc, times = t_vc, velocity_consistency_ema_model = ema_naive, return_breakdown = True)
        l_a, bd_a = m_auto(b_vc, times = t_vc, velocity_consistency_ema_model = ema_auto, return_breakdown = True)
    assert torch.allclose(l_n, l_a, atol = 1e-5)
    assert torch.allclose(bd_n.velocity[0], bd_a.velocity[0], atol = 1e-5)

    # 5. device switch (cpu -> mps -> cpu) & omitted modality_default_shape / modality_num_dim
    no_shape_model = Transfusion(
        num_text_tokens = 8,
        dim_latent = 16,
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2)
    )
    assert torch.isfinite(no_shape_model([[randint(0, 8, (3,)), randn(3, 4, 16)]]))

    if torch.backends.mps.is_available():
        m_dev = build_model(modality_processing = 'auto')
        b_cpu = make_batch(batch = 2, text_len = 4, image_shape = (4, 4), num_images = 1)
        assert torch.isfinite(m_dev(b_cpu))
        m_dev = m_dev.to('mps')
        for _ in range(5):
            assert torch.isfinite(m_dev(b_cpu))
        m_dev = m_dev.to('cpu')
        assert torch.isfinite(m_dev(b_cpu))

    # 6. torch.inference_mode() eval must not poison cached plans or discrete frames for later training
    from transfusion_pytorch.transfusion import Modality

    inf_model = Transfusion(
        num_text_tokens = 8,
        dim_latent = 16,
        modality_default_shape = (4, 4),
        add_pos_emb = True,
        modality_num_dim = 2,
        block_causal = True,
        reconstruction_loss_weight = 0.1,
        modality_processing = 'auto',
        transformer = dict(dim = 16, depth = 1, use_flex_attn = False)
    )
    inf_batch = [[(randint(0, 8, (4,)), 0.), (0, randn(4, 4, 16)), (0, randn(3, 5, 16), False)] for _ in range(2)]

    with torch.inference_mode():
        inf_model.eval()
        inf_model(inf_batch)

    inf_model.train()
    inf_model(inf_batch).backward()

    disc_model = Transfusion(
        num_text_tokens = 8,
        modalities = dict(img = Modality(num_tokens = 16, default_shape = (2, 2))),
        modality_processing = 'auto',
        transformer = dict(dim = 16, depth = 1, use_flex_attn = False)
    )
    disc_batch = [[randint(0, 8, (4,)), ('img', randint(0, 16, (2, 2)))] for _ in range(2)]

    with torch.inference_mode():
        disc_model.eval()
        disc_model(disc_batch)

    disc_model.train()
    disc_model(disc_batch).backward()

def test_device_arena_coalesced_int64_and_bool():
    from types import SimpleNamespace
    from transfusion_pytorch.modality_processing import _DeviceArena

    devices = [torch.device('cpu')]
    if torch.backends.mps.is_available():
        devices.append(torch.device('mps'))

    for dev in devices:
        arena = _DeviceArena()
        t_long_a = torch.arange(15, dtype = torch.long).view(3, 5)
        t_long_empty = torch.empty((0,), dtype = torch.long)
        t_bool_a = torch.tensor([[True, False, True], [False, True, False]], dtype = torch.bool)
        t_bool_b = torch.tensor([True, True, False, True, False], dtype = torch.bool) # odd total byte count (11)

        s_la = arena.stage(t_long_a)
        s_le = arena.stage(t_long_empty)
        s_ba = arena.stage(t_bool_a)
        holder = SimpleNamespace()
        arena.bind(holder, 'bb', t_bool_b)
        arena.bind_tuple(holder, 'pair', (t_long_a, t_bool_a))

        arena.commit(dev)
        assert s_la.tensor.device.type == dev.type and torch.equal(s_la.tensor.cpu(), t_long_a)
        assert s_le.tensor.device.type == dev.type and s_le.tensor.shape == (0,)
        assert s_ba.tensor.device.type == dev.type and s_ba.tensor.dtype == torch.bool and torch.equal(s_ba.tensor.cpu(), t_bool_a)
        assert holder.bb.device.type == dev.type and holder.bb.dtype == torch.bool and torch.equal(holder.bb.cpu(), t_bool_b)
        assert len(holder.pair) == 2 and torch.equal(holder.pair[0].cpu(), t_long_a) and torch.equal(holder.pair[1].cpu(), t_bool_a)

        empty_bool_arena = _DeviceArena()
        empty_bool_slot = empty_bool_arena.stage(torch.empty((2, 0), dtype = torch.bool))
        empty_bool_arena.commit(dev)
        assert empty_bool_slot.tensor.device.type == dev.type
        assert empty_bool_slot.tensor.shape == (2, 0)
        assert empty_bool_slot.tensor.dtype == torch.bool

def test_2d_attn_mask_matches_naive_and_exclusions():
    from transfusion_pytorch.transfusion import naive_attn_mask, transfusion_attn_mask, row_end_attn_mask
    from transfusion_pytorch.modality_processing import run_compiled_forward_prep, excluded_spans_to_mask

    model = build_model(dim_latent = (16, 8), modality_default_shape = ((4, 4), (6,)))
    batch = [
        [randint(0, 8, (5,)), (0, randn(4, 4, 16)), randint(0, 8, (3,)), (1, randn(6, 8)), (randint(0, 8, (4,)), False)],
        [(0, randn(3, 3, 16), False), randint(0, 8, (2,)), (1, randn(4, 8)), randint(0, 8, (7,))]
    ]

    prep = run_compiled_forward_prep(
        batch, None, None, model, model.device,
        strategy = 'auto', prepend_sos_eos = True, return_loss = True, return_embed = False,
        need_axial_pos_emb = False, run_encoders = True, prob_uncond = 0.0,
        need_velocity_matching = False, velocity_consistency_delta_time = 1e-3
    )

    fast_mask = prep.plan.get_attn_mask(model, prep.excluded_spans, prep.excluded_key)
    ref_mask = naive_attn_mask(prep.plan.seq_len, prep.plan.modality_positions_tensor, device = model.device, excluded_spans = prep.excluded_spans)
    assert torch.equal(fast_mask, ref_mask)

    seq = torch.arange(prep.plan.seq_len, device = model.device)
    ref_mod = transfusion_attn_mask(prep.plan.modality_positions_tensor, excluded_spans = prep.excluded_spans)
    fast_mod = row_end_attn_mask(prep.plan.attn_row_end, is_excluded = excluded_spans_to_mask(prep.excluded_spans, prep.plan.seq_len, 0))

    for b in range(prep.plan.batch):
        assert torch.equal(fast_mod(b, 0, seq[:, None], seq[None, :]), ref_mod(b, 0, seq[:, None], seq[None, :]))

def test_uniform_cat_boundaries_and_hooks_and_b1_text():
    # 1. uniform single-modality boundary cases (modality-only return_embed, leading/trailing text) + autograd anomaly check
    model = build_model(modality_processing = 'auto').train()
    with torch.autograd.detect_anomaly():
        # modality-only return_embed (s == 0, right_len == 0)
        b_mod_only = [[(0, randn(4, 4, 16))] for _ in range(3)]
        embed, _ = model(b_mod_only, return_embed = True, return_loss = False)
        embed.sum().backward()
        model.zero_grad()

        # leading modality + trailing text (s == 0, right_len > 0)
        b_lead_mod = [[(0, randn(4, 4, 16)), randint(0, 8, (4,))] for _ in range(3)]
        embed, _ = model(b_lead_mod, return_embed = True, return_loss = False)
        embed.sum().backward()
        model.zero_grad()

        # leading text + trailing modality (s > 0, right_len == 0)
        b_trail_mod = [[randint(0, 8, (4,)), (0, randn(4, 4, 16))] for _ in range(3)]
        embed, _ = model(b_trail_mod, return_embed = True, return_loss = False)
        embed.sum().backward()
        model.zero_grad()

    # 2. forward hook on latent_to_model / model_to_latent is still invoked (fast path respects hooks)
    m_hook = build_model(channel_first_latent = True, modality_processing = 'auto').train()
    fired = []
    h1 = m_hook.latent_to_model_projs[0].register_forward_hook(lambda *_: fired.append('l2m'))
    h2 = m_hook.model_to_latent_projs[0].register_forward_hook(lambda *_: fired.append('m2l'))
    try:
        loss = m_hook([[randint(0, 8, (4,)), (0, randn(16, 4, 4))] for _ in range(2)])
        loss.backward()
    finally:
        h1.remove()
        h2.remove()
    assert 'l2m' in fired and 'm2l' in fired

    # 3. B == 1 dense text with prob_uncond > 0 matches naive
    b1 = [[randint(0, 8, (12,))]]
    _assert_forward_and_grads_match_naive(
        lambda **kw: build_model(prob_uncond = 0.5, **kw),
        b1,
        train_mode = True
    )

def test_fused_axial_pos_emb_grid_and_fallback_grads():
    # varied 2D shapes where bounding grid <= total_tokens (exercises fused grid index path)
    batch_fused = [
        [randint(0, 8, (4,)), (0, randn(16, 4, 5)), (0, randn(16, 5, 4))],
        [randint(0, 8, (3,)), (0, randn(16, 3, 5)), (0, randn(16, 5, 3))]
    ]
    times = tensor([[0.3, 0.7], [0.4, 0.8]])
    _assert_forward_and_grads_match_naive(
        lambda **kw: build_model(channel_first_latent = True, add_pos_emb = True, modality_num_dim = 2, prob_uncond = 0.0, **kw),
        batch_fused,
        times = times,
        train_mode = False
    )

    # extreme aspect ratios where bounding grid (10*10=100) > total_tokens (10+10=20) (exercises per-axis fallback)
    batch_sparse = [
        [randint(0, 8, (3,)), (0, randn(16, 10, 1))],
        [randint(0, 8, (3,)), (0, randn(16, 1, 10))]
    ]
    _assert_forward_and_grads_match_naive(
        lambda **kw: build_model(channel_first_latent = True, add_pos_emb = True, modality_num_dim = 2, prob_uncond = 0.0, **kw),
        batch_sparse,
        times = tensor([[0.3], [0.7]]),
        train_mode = False
    )

def test_static_vs_dynamic_compile_and_mixed_dtype_noise():
    from torch import nn
    from einops.layers.torch import Rearrange
    from transfusion_pytorch.modality_processing import _is_shape_preserving_proj, _noise_flow

    # 1. shape-preserving check distinguishes layout-only Rearrange from patchifying Rearrange
    assert _is_shape_preserving_proj(nn.Identity())
    assert _is_shape_preserving_proj(nn.Linear(8, 16))
    assert _is_shape_preserving_proj(nn.Sequential(Rearrange('b d ... -> b ... d'), nn.Linear(8, 16)))
    assert not _is_shape_preserving_proj(Rearrange('b (h p1) (w p2) d -> b h w (p1 p2 d)', p1 = 2, p2 = 2))
    assert not _is_shape_preserving_proj(nn.Conv2d(8, 16, 3, padding = 1))

    # 2. non-regular time indices + heterogeneous shapes (single-arena static compile matches naive)
    batch = [
        [randint(0, 8, (3,)), (0, randn(3, 4, 16)), (1, randn(5, 8)), (0, randn(4, 3, 16))],
        [(1, randn(7, 8)), randint(0, 8, (2,)), (0, randn(5, 5, 16))]
    ]
    times = tensor([[0.2, 0.5, 0.8], [0.3, 0.6, 0.9]])
    _assert_forward_and_grads_match_naive(
        lambda **kw: build_model(dim_latent = (16, 8), modality_default_shape = ((4, 4), (6,)), prob_uncond = 0.0, **kw),
        batch,
        times = times,
        train_mode = False
    )

    # 3. mixed-dtype _noise_flow and block_causal_context_noise preserve promoted precision
    x = randn(4, 8, dtype = torch.float16)
    t = tensor([[0.2], [0.5], [0.7], [0.9]], dtype = torch.float32)
    noise, flow, noised = _noise_flow(x, t)
    assert torch.allclose(flow, x - noise)
    assert torch.equal(noised, x * t + noise * (1. - t))

    for strategy in ('naive', 'auto'):
        bf16_model = Transfusion(
            num_text_tokens = 12,
            dim_latent = 8,
            modality_default_shape = (4, 4),
            block_causal = True,
            block_causal_context_noise = 0.1,
            modality_processing = strategy,
            transformer = dict(dim = 16, depth = 1, use_flex_attn = False)
        )
        bf16_batch = [[randint(0, 12, (4,)), (0, randn(4, 4, 8, dtype = torch.bfloat16))] for _ in range(2)]

        with torch.autocast('cpu', dtype = torch.bfloat16):
            loss = bf16_model(bf16_batch)

        assert torch.isfinite(loss)
        loss.backward()


def test_recon_loss_zero_at_exact_flow_and_self_flow_flat_parity():
    from copy import deepcopy
    from unittest import mock

    from transfusion_pytorch import Modality, SelfMaskedRepTraining
    from transfusion_pytorch.modality_processing import get_recon_loss

    # 1. one-step clean reconstruction loss must vanish at exact ground-truth velocity (v = x - noise)
    for channel_first in (False, True):
        shape = (8, 3, 4) if channel_first else (3, 4, 8)
        clean = randn(*shape)
        noise = randn(*shape)
        t = tensor(0.25)
        noised = noise * (1. - t) + clean * t
        true_flow = clean - noise

        for w in (None, 0.5, torch.rand(12)):
            loss = get_recon_loss(noised, t, clean, w, channel_first = channel_first)(true_flow)
            assert loss.item() < 1e-6, f'expected 0 recon loss at exact flow, got {loss.item()}'

    # 2. forward_modality recon loss with encoder + normalizer + decoder propagates gradients to transformer
    m_dec = Transfusion(
        num_text_tokens = 8,
        modalities = dict(x = Modality(dim_latent = 8, default_shape = (4,), encoder = nn.Linear(8, 8), decoder = nn.Linear(8, 8), normalize_latent = True)),
        reconstruction_loss_weight = 1.0,
        flow_loss_weight = 0.0,
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    )
    _, (_, _, recon_loss) = m_dec(randn(2, 4, 8), modality_type = 'x', return_breakdown = True)
    assert recon_loss.requires_grad
    recon_loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m_dec.transformer.parameters())

    # 3. Dual-Timestep Self-Flow + flat heterogeneous shapes + reconstruction_loss_weight matches naive exactly
    def const_t2(shape, device):
        return torch.full(shape, 0.85, device = device)

    def det_rand(*args, **kw):
        shape = args[0] if isinstance(args[0], (tuple, list)) else args
        dev = kw.get('device', None)
        return torch.linspace(0., 1., math.prod(shape), device = dev).reshape(shape)

    m_flat = Transfusion(
        num_text_tokens = 12,
        dim_latent = 8,
        modality_default_shape = (2, 2),
        modality_time_dist = const_t2,
        reconstruction_loss_weight = 0.2,
        modality_processing = 'flat',
        block_causal = True,
        prob_uncond = 0.,
        transformer = dict(dim = 16, depth = 2, dim_head = 8, heads = 2),
    ).eval()
    sf_flat = SelfMaskedRepTraining(m_flat)

    m_naive = deepcopy(m_flat)
    m_naive.modality_processing = 'naive'
    sf_naive = SelfMaskedRepTraining(m_naive)
    sf_naive.load_state_dict(sf_flat.state_dict())

    batch = [
        [randint(0, 12, (4,)), (0, randn(2, 2, 8))],
        [randint(0, 12, (3,)), (0, randn(3, 2, 8))],
    ]
    times = tensor([[0.3], [0.7]])

    with mock.patch('torch.randn_like', side_effect = torch.zeros_like), mock.patch('torch.rand', side_effect = det_rand):
        l_flat, _ = sf_flat(batch, times = times)
        l_naive, _ = sf_naive(batch, times = times)

    assert torch.allclose(l_flat, l_naive, atol = 1e-5)

    # 4. all compiled strategies match naive under block_causal = True
    m_bc = build_model()
    out_bc = assert_strategies_equivalent(
        m_bc, make_batch(num_images = 1), tensor([[0.5], [0.5]]),
        need_axial_pos_emb = False, return_loss = True, return_embed = False,
        block_causal = True
    )
    assert out_bc['naive'].noisy_tokens is not None
    assert out_bc['auto'].plan.noisy_len > 0


def test_nim_spans_and_repeat_indices_parity():
    import shutil
    with patch.dict(os.environ, {'TRANSFUSION_USE_NIM': '1'}):
        nim_ops = nim_mod.get_nim_fast_ops()
    if not exists(nim_ops):
        if not exists(shutil.which('nim')):
            pytest.skip('requires nim compiler for nimporter_plus')
        pytest.fail('expected nim fast_ops to compile and load via nimporter_plus')

    starts = array.array('q', [3, 10, 20])
    lengths = array.array('q', [4, 0, 5])
    out_spans = torch.empty((9,), dtype = torch.int64)
    nim_ops.fill_spans_indices(starts, lengths, nim_mod.tensor_buffer(out_spans))
    assert out_spans.tolist() == [3, 4, 5, 6, 20, 21, 22, 23, 24]

    repeat_lengths = (100, 0, 180, 64)
    with patch.dict(os.environ, {'TRANSFUSION_USE_NIM': '1'}):
        nim_indices = _repeat_index_tensor(repeat_lengths)
    with patch.dict(os.environ, {'TRANSFUSION_USE_NIM': '0'}):
        py_indices = _repeat_index_tensor(repeat_lengths)

    assert torch.equal(nim_indices, py_indices)

@pytest.mark.parametrize('shapes', (
    ((4, 5), (3, 6), (4, 4)),
    ((2, 3, 2), (3, 2, 2)),
    ((1, 100), (2, 2)),
))
def test_nim_flat_axial_indices_parity(shapes):
    total = sum(math.prod(shape) for shape in shapes)
    with patch.dict(os.environ, {'TRANSFUSION_USE_NIM': '1'}):
        nim_dims, nim_indices = _flat_axial_indices_cpu(shapes, total)
    with patch.dict(os.environ, {'TRANSFUSION_USE_NIM': '0'}):
        py_dims, py_indices = _flat_axial_indices_cpu(shapes, total)

    assert nim_dims == py_dims
    if isinstance(nim_indices, tuple):
        assert all(torch.equal(a, b) for a, b in zip(nim_indices, py_indices))
    else:
        assert torch.equal(nim_indices, py_indices)

@pytest.mark.parametrize('block_causal', (False, True))
def test_nim_sequence_masks_parity(block_causal):
    modality_positions = [
        ((0, 2, 4), (0, 8, 3)),
        ((0, 1, 5),),
        (),
    ]
    withheld = {(0, 0)} if block_causal else None
    arena_nim, arena_py = _DeviceArena(), _DeviceArena()

    with patch.dict(os.environ, {'TRANSFUSION_USE_NIM': '1'}):
        masks_nim = _build_sequence_masks(
            3, 14, 2, 1, modality_positions, arena_nim,
            block_causal = block_causal, withheld_set = withheld, total_mod_count = 3
        )
    with patch.dict(os.environ, {'TRANSFUSION_USE_NIM': '0'}):
        masks_py = _build_sequence_masks(
            3, 14, 2, 1, modality_positions, arena_py,
            block_causal = block_causal, withheld_set = withheld, total_mod_count = 3
        )

    arena_nim.commit(torch.device('cpu'))
    arena_py.commit(torch.device('cpu'))

    for val_nim, val_py in zip(masks_nim, masks_py):
        if hasattr(val_nim, 'tensor'):
            assert torch.equal(val_nim.tensor, val_py.tensor)
        elif isinstance(val_nim, torch.Tensor):
            assert torch.equal(val_nim, val_py)
        else:
            assert val_nim == val_py

@pytest.mark.parametrize('expert_ids', (
    tensor([[2, 0, 1, 2, 0, 1], [1, 2, 0, 0, 2, 1]]),
    tensor([[0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2]]),
    tensor([[1, 1, 1, 1], [1, 1, 1, 1]]),
))
def test_nim_counting_sort_experts_parity(expert_ids):
    with torch.inference_mode():
        with patch.dict(os.environ, {'TRANSFUSION_USE_NIM': '1'}):
            route_nim = build_expert_route(expert_ids, 3)
        with patch.dict(os.environ, {'TRANSFUSION_USE_NIM': '0'}):
            route_py = build_expert_route(expert_ids, 3)

    assert route_nim.single == route_py.single
    assert route_nim.active == route_py.active
    assert route_nim.sizes == route_py.sizes
    assert route_nim.is_sorted == route_py.is_sorted
    if route_nim.order is not None:
        assert torch.equal(route_nim.order, route_py.order)
        assert torch.equal(route_nim.inv_order, route_py.inv_order)

def test_nim_compiled_forward_prep_parity():
    model_nim = build_model(modality_processing = 'auto', block_causal = True)
    model_py = deepcopy(model_nim)
    batch = make_batch(num_images = 2)
    times = tensor([[0.25, 0.75], [0.4, 0.8]])
    prep_kwargs = dict(
        strategy = 'auto', prepend_sos_eos = True, return_loss = True, return_embed = False,
        need_axial_pos_emb = False, run_encoders = True, prob_uncond = 0.,
        need_velocity_matching = False, velocity_consistency_delta_time = 1e-5, block_causal = True
    )

    with patch('torch.randn_like', side_effect = torch.zeros_like):
        with patch.dict(os.environ, {'TRANSFUSION_USE_NIM': '1'}):
            prep_nim = run_compiled_forward_prep(batch, times, None, model_nim, model_nim.device, **prep_kwargs)
        with patch.dict(os.environ, {'TRANSFUSION_USE_NIM': '0'}):
            prep_py = run_compiled_forward_prep(batch, times, None, model_py, model_py.device, **prep_kwargs)

    assert torch.allclose(prep_nim.tokens, prep_py.tokens)
    assert torch.equal(prep_nim.plan.rotary_positions, prep_py.plan.rotary_positions)

@pytest.mark.parametrize('strategy', ('auto', 'grouped', 'naive'))
def test_per_token_weights_with_downsampling_projection(strategy):
    torch.manual_seed(0)

    model = Transfusion(
        num_text_tokens = 12,
        dim_latent = 4,
        channel_first_latent = True,
        modality_default_shape = (4, 4),
        pre_post_transformer_enc_dec = (
            nn.Conv2d(4, 16, 3, 2, 1),
            nn.ConvTranspose2d(16, 4, 3, 2, 1, output_padding = 1),
        ),
        modality_processing = strategy,
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    )

    per_token_weights = torch.ones(16)
    loss = model([[randint(0, 12, (4,)), (0, randn(4, 4, 4), per_token_weights)]])
    loss.backward()
    assert torch.isfinite(loss)

def test_empty_text_loss_selection_stays_differentiable():
    torch.manual_seed(0)

    model = build_model(modality_processing = 'auto')
    prep = run_compiled_forward_prep(
        [[randint(0, 12, (4,))]], None, None, model, model.device,
        strategy = 'auto', prepend_sos_eos = True, return_loss = True, return_embed = False,
        need_axial_pos_emb = False, run_encoders = True, prob_uncond = 0.,
        need_velocity_matching = False, velocity_consistency_delta_time = 1e-5
    )

    embed = randn(1, prep.plan.seq_len, model.dim, requires_grad = True)
    loss = prep.plan.text_loss(embed, prep._replace(text_loss_sel = None), model)
    assert loss.requires_grad and loss.item() == 0.
    loss.backward()

def test_dynamic_encoder_shape_recompile_does_not_double_update_normalizer():
    torch.manual_seed(0)

    class ToggleShapeEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.step = 0

        def forward(self, x):
            self.step += 1
            return x[:, :, :2] if self.step == 1 else x[:, :, :3]

    normalizer = WelfordNormalizer(dim = -1)
    model = Transfusion(
        num_text_tokens = 12,
        modalities = dict(x = Modality(dim_latent = 4, default_shape = (2, 2), encoder = ToggleShapeEncoder(), normalize_latent = normalizer)),
        modality_processing = 'auto',
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    )

    model([[randint(0, 12, (3,)), ('x', randn(2, 4, 4))]])
    count_after_first = normalizer.count.item()
    model([[randint(0, 12, (3,)), ('x', randn(2, 4, 4))]])

    # step 2 outputs shape (2, 3, 4) -> 6 tokens; must only be counted once despite recompile
    assert normalizer.count.item() == count_after_first + 6.

@pytest.mark.parametrize('strategy', ('auto', 'flat'))
def test_custom_noise_dist_fallback_from_flat(strategy):
    torch.manual_seed(0)

    def custom_noise(shape, device, dtype):
        return torch.zeros(shape, device = device, dtype = dtype)

    model = Transfusion(
        num_text_tokens = 12,
        modalities = dict(img = Modality(dim_latent = 4, default_shape = (2, 2), noise_dist = custom_noise)),
        modality_processing = strategy,
        transformer = dict(dim = 16, depth = 1, dim_head = 8, heads = 2),
    )

    loss = model([
        [randint(0, 12, (3,)), ('img', randn(2, 2, 4))],
        [randint(0, 12, (3,)), ('img', randn(2, 3, 4))],
    ])
    assert torch.isfinite(loss)

def test_excluded_spans_respected_without_loss():
    torch.manual_seed(0)

    model = build_model(modality_processing = 'auto').eval()
    text = randint(0, 8, (4,))
    img_a = randn(2, 2, 16)
    img_b = img_a * 5.0 + 3.0

    out_a = model([[(0, img_a, False), text]], return_loss = False, return_embed = True)[0]
    out_b = model([[(0, img_b, False), text]], return_loss = False, return_embed = True)[0]
    assert torch.allclose(out_a[:, -4:], out_b[:, -4:], atol = 1e-5)

def test_block_causal_multi_modality_uniform_direct_matches_naive():
    torch.manual_seed(0)

    model_compiled = build_model(modality_processing = 'auto', block_causal = True).eval()
    model_naive = deepcopy(model_compiled)
    model_naive.modality_processing = 'naive'

    batch = [[randint(0, 8, (3,)), (0, randn(2, 2, 16)), (0, randn(2, 2, 16))] for _ in range(2)]
    times = tensor([[0.2, 0.7], [0.3, 0.8]])

    with patch('torch.randn_like', side_effect = torch.zeros_like):
        assert torch.allclose(model_compiled(batch, times = times), model_naive(batch, times = times), atol = 1e-5)

def _tiny_mp_model(modalities, depth = 1, dim = 16, heads = 2, dim_head = 8, **kwargs):
    tf_kw = dict(dim = dim, depth = depth, heads = heads, dim_head = dim_head, use_mps_attn = False, use_flex_attn = False)
    return Transfusion(num_text_tokens = 8, modalities = modalities, transformer = tf_kw, **kwargs)

def test_welford_normalizer_precision_shape_ema_and_batch_parity():
    from transfusion_pytorch.welford_normalizer import apply_latent_normalizer
    from transfusion_pytorch.transfusion import SelfMaskedRepTraining

    norm64 = WelfordNormalizer(dim = 1, dtype = torch.float64)
    x_big = torch.full((2, 3, 2, 2), 1e7, dtype = torch.float32) + torch.arange(24, dtype = torch.float32).reshape(2, 3, 2, 2)
    norm64.update(x_big)
    assert norm64.mean.dtype == torch.float64 and norm64.mean.shape == (1, 3, 1, 1)
    apply_latent_normalizer(norm64, x_big, channel_first = True, batched = True, update = True)
    assert norm64.mean.shape == (1, 3, 1, 1)

    m_ema = _tiny_mp_model(dict(x = Modality(dim_latent = 4, default_shape = (2,), normalize_latent = WelfordNormalizer(dim = -1))))
    ema = m_ema.create_ema(beta = 0.9, update_every = 1)
    m_ema([[randint(0, 8, (2,)), ('x', randn(2, 4))]])
    ema.update()

    # heterogeneous shapes: naive == grouped == flat == auto, and loss_weight = False never pollutes stats

    torch.manual_seed(3)
    base = _tiny_mp_model(dict(x = Modality(dim_latent = 4, default_shape = (2,), normalize_latent = True)), prob_uncond = 0.)
    batch = [
        [randint(0, 8, (2,)), ('x', randn(2, 4)), ('x', torch.full((2, 4), 1e4), False)],
        [randint(0, 8, (2,)), ('x', randn(3, 4))]
    ]
    times = tensor([[0.3, 0.5], [0.7, 0.0]])
    losses, means, counts = [], [], []

    for strat in ('naive', 'grouped', 'flat', 'auto'):
        m = deepcopy(base)
        m.modality_processing = strat
        m.train()
        with patch('torch.randn_like', side_effect = torch.zeros_like):
            losses.append(m(batch, times = times).detach())
        nrm = m.modality_normalizers[0]
        means.append(nrm.mean.clone())
        counts.append(nrm.count.item())

    for loss, mn, count in zip(losses[1:], means[1:], counts[1:]):
        assert count == counts[0] == 5.0
        assert torch.allclose(mn, means[0], atol = 1e-6)
        assert torch.allclose(loss, losses[0], atol = 1e-5)

    rep_m = deepcopy(base)
    rep = SelfMaskedRepTraining(rep_m, student_layer = 0, teacher_layer = 0, use_dual_timestep = True).train()
    rep([[randint(0, 8, (2,)), ('x', randn(2, 4))], [randint(0, 8, (2,)), ('x', randn(3, 4))]])
    assert rep_m.modality_normalizers[0].count.item() == 5.0

def test_welford_normalizer_empty_ddp_and_pred_flows():
    from transfusion_pytorch.transfusion import ModalityItem

    wn = WelfordNormalizer(dim = 1)
    wn.update_many([torch.empty((0, 4, 2, 2))], channel_dims = 1)
    assert wn.count.item() == 0.0

    wn_ddp = WelfordNormalizer(dim = 1)
    with (
        patch('transfusion_pytorch.welford_normalizer.is_distributed', return_value = True),
        patch('torch.distributed.get_world_size', return_value = 1),
        patch('torch.distributed.get_backend', return_value = 'gloo'),
        patch('torch.distributed.all_gather', side_effect = lambda out, x: out[0].copy_(x))
    ):
        wn_ddp.update_many([torch.empty((0, 4, 2, 2))], channel_dims = 1)
    assert wn_ddp.mean.numel() == 4 and wn_ddp.count.item() == 0.0

    with pytest.raises(AssertionError):
        wn.update_many([randn(2, 4, 2, 2)], channel_dims = (1, 1))

    m_wn = _tiny_mp_model(dict(img = Modality(dim_latent = 4, default_shape = (2,), normalize_latent = True)), modality_processing = 'naive').train()
    m_wn([[tensor([1, 2]), ModalityItem('img', randn(2, 4))]], return_only_pred_flows = True)
    assert m_wn.modality_normalizers[0].count.item() == 0.0
    m_wn([[tensor([1, 2]), ModalityItem('img', randn(2, 4))]])
    assert m_wn.modality_normalizers[0].count.item() == 2.0

def test_dynamic_encoder_recompile_flat_and_multi_group():
    torch.manual_seed(0)

    class ToggleSliceEnc(nn.Module):
        def __init__(self, axis):
            super().__init__()
            self.axis, self.calls = axis, 0

        def forward(self, x):
            self.calls += 1
            k = 2 if self.calls == 1 else 3
            return x[:, :, :k] if self.axis == 2 else x[:, :k]

    m_flat = _tiny_mp_model(
        dict(x = Modality(dim_latent = 4, default_shape = (2, 2), encoder = ToggleSliceEnc(2), normalize_latent = True)),
        modality_processing = 'flat'
    )
    b_flat = [[randint(0, 8, (2,)), ('x', randn(2, 4, 4))], [randint(0, 8, (2,)), ('x', randn(2, 4, 4))]]
    assert torch.isfinite(m_flat(b_flat)) and torch.isfinite(m_flat(b_flat))
    assert m_flat.modality_normalizers[0].count.item() == 20.0

    m_multi = _tiny_mp_model(
        dict(
            a = Modality(dim_latent = 4, default_shape = (2,), normalize_latent = True),
            b = Modality(dim_latent = 4, default_shape = (2,), encoder = ToggleSliceEnc(1), normalize_latent = True)
        ),
        modality_processing = 'grouped'
    )
    b_multi = [[randint(0, 8, (2,)), ('a', randn(2, 4)), ('b', randn(4, 4))]]
    m_multi(b_multi)
    assert (m_multi.modality_normalizers[0].count.item(), m_multi.modality_normalizers[1].count.item()) == (2.0, 2.0)
    m_multi(b_multi)
    assert (m_multi.modality_normalizers[0].count.item(), m_multi.modality_normalizers[1].count.item()) == (4.0, 5.0)

def test_unet_meta_shape_and_zero_length_modalities():
    from transfusion_pytorch import SelfMaskedRepTraining
    from transfusion_pytorch.modality_processing import model_to_pred_flow

    torch.manual_seed(0)
    m_unet = _tiny_mp_model(dict(img = Modality(
        dim_latent = 4, default_shape = (4, 4), channel_first = True,
        pre_post_enc_dec = (nn.Conv2d(4, 16, kernel_size = 2, stride = 2), nn.ConvTranspose2d(16, 4, kernel_size = 2, stride = 2))
    ))).eval()
    assert m_unet.decode_chars(m_unet.prepare_prompt_parts([('img', randn(4, 4, 4))])[0][1:-1]) == '4,4'
    sampled = m_unet.sample_one(
        [('img', randn(4, 4, 4))], max_length = 0, force_modality_at_start = 'img',
        modality_steps = 2, cfg_scale = 1., return_without_prompt = True
    )
    assert sampled[0].tensor.shape == (4, 4, 4)

    m_zero = build_model(modality_processing = 'auto', block_causal = True)
    assert torch.isfinite(m_zero([[randint(0, 8, (3,)), (0, randn(0, 4, 16))]]))
    assert model_to_pred_flow(0, 2, 0, lambda t: t)(randn(1, 5, 16), need_splice = True).shape == (0, 16)

    for strat in ('auto', 'naive'):
        m_z = _tiny_mp_model(
            dict(img = Modality(dim_latent = 4, default_shape = (2,), encoder = nn.Identity())),
            depth = 2, modality_processing = strat, block_causal = True, reconstruction_loss_weight = 1.0
        )
        b_z = [[tensor([1, 2]), ('img', randn(0, 4))]]
        assert torch.isfinite(m_z(b_z))
        assert torch.isfinite(SelfMaskedRepTraining(m_z, student_layer = 1, teacher_layer = 1, use_dual_timestep = True)(b_z)[0])

    assert torch.isfinite(m_z.forward_modality(randn(2, 0, 4), modality_type = 'img'))

def test_compiled_plan_inference_mode_and_module_mutation():
    from transfusion_pytorch.modality_processing import normalize_item_spec

    torch.manual_seed(0)
    m_rot = build_model(modality_processing = 'auto')
    b_rot = make_batch(batch = 1, text_len = 3, image_shape = (2, 2))
    with torch.inference_mode():
        m_rot(b_rot)
    # subsequent training forward + backward must not fail from inference-mode cached tensors
    m_rot.train()
    loss = m_rot(b_rot)
    loss.backward()
    assert torch.isfinite(loss)

    m_mut = build_model(modality_processing = 'auto')
    m_mut(b_rot)
    old_info = m_mut.get_modality_info(0)
    m_mut.modality_normalizers[0] = WelfordNormalizer(dim = -1)
    assert m_mut.get_modality_info(0) is not old_info and torch.isfinite(m_mut(b_rot))
    assert not m_mut.has_custom_time_dist
    m_mut.modality_time_dists = (torch.distributions.Beta(2., 2.),)
    assert m_mut.has_custom_time_dist

    b_null = [[tensor([1, m_rot.null_text_id, 2]), (0, randn(2, 2, 16))]]
    m_rot_n = deepcopy(m_rot.eval())
    m_rot_n.modality_processing = 'naive'
    with patch('torch.randn_like', side_effect = torch.zeros_like):
        assert torch.allclose(m_rot(b_null, times = tensor([[0.5]])), m_rot_n(b_null, times = tensor([[0.5]])), atol = 1e-5)

    w_2d, not_att = normalize_item_spec([[1, 0], [1, 1]])
    assert not not_att and torch.equal(w_2d, tensor([1., 0., 1., 1.]))

def test_zero_dim_pos_emb_and_custom_channel_first_flat():
    torch.manual_seed(0)
    m_mix = _tiny_mp_model(dict(
        vec = Modality(dim_latent = 4, default_shape = (), num_dim = 0, add_pos_emb = True),
        img = Modality(dim_latent = 4, default_shape = (2, 2), num_dim = 2, add_pos_emb = True)
    ), modality_processing = 'auto')
    assert torch.isfinite(m_mix([[randint(0, 8, (2,)), ('vec', randn(4))]]))
    assert torch.isfinite(m_mix([[tensor([1, 2]), ('vec', randn(4)), ('img', randn(2, 2, 4))]]))

    m_cf = _tiny_mp_model(dict(img = Modality(
        dim_latent = 4, default_shape = (2, 4), channel_first = True, pre_post_enc_dec = (nn.Linear(4, 4), nn.Linear(4, 4))
    )), dim = 4, heads = 1, dim_head = 4, modality_processing = 'flat')
    assert torch.isfinite(m_cf([[randint(0, 8, (2,)), ('img', randn(4, 2, 4))], [randint(0, 8, (2,)), ('img', randn(4, 3, 4))]]))

def test_self_flow_compiled_naive_parity_and_per_token_times():
    from transfusion_pytorch import SelfMaskedRepTraining
    from transfusion_pytorch.self_flow import DualTimestepContext

    torch.manual_seed(0)
    for bc in (False, True):
        m_c = _tiny_mp_model(dict(img = Modality(dim_latent = 4, default_shape = (2, 2))), depth = 2, block_causal = bc, prob_uncond = 0.)
        m_n = deepcopy(m_c)
        m_n.modality_processing = 'naive'
        rep_c = SelfMaskedRepTraining(m_c, student_layer = 1, teacher_layer = 1, use_dual_timestep = False, ema_beta = 0.)
        rep_n = SelfMaskedRepTraining(m_n, student_layer = 1, teacher_layer = 1, use_dual_timestep = False, ema_beta = 0.)
        rep_n.load_state_dict(rep_c.state_dict())
        batch = [[tensor([1, 2]), ('img', randn(2, 2, 4))]]
        with patch('torch.randn_like', side_effect = torch.zeros_like):
            _, (_, rc) = rep_c(batch, return_loss_breakdown = True, times = tensor([[0.5]]))
            _, (_, rn) = rep_n(batch, return_loss_breakdown = True, times = tensor([[0.5]]))
        assert rc.item() > 1e-4 and torch.allclose(rc, rn, atol = 1e-5)

    m_fm = _tiny_mp_model(dict(img = Modality(dim_latent = 4, default_shape = (3,)))).eval()
    ctx_pt = DualTimestepContext(preserve_times = True)
    per_tok_t, x_pt = tensor([[0.1, 0.5, 0.9], [0.2, 0.4, 0.8]]), randn(2, 3, 4)
    l_pt, h_student, t_ret = m_fm.forward_modality(
        x_pt, modality_type = 'img', times = per_tok_t, dual_timestep_ctx = ctx_pt, return_hiddens = True, return_times = True
    )
    _, h_teacher = m_fm.forward_modality(
        x_pt, modality_type = 'img', times = per_tok_t, dual_timestep_ctx = ctx_pt.switch_to_teacher(), return_hiddens = True
    )
    assert torch.allclose(t_ret, per_tok_t) and torch.isfinite(l_pt)
    assert torch.allclose(h_student[-1], h_teacher[-1], atol = 1e-5)

def test_nim_fast_ops_buffer_validation():
    import array, shutil

    ops = nim_mod.get_nim_fast_ops()
    if not exists(ops):
        if not exists(shutil.which('nim')):
            pytest.skip('requires nim compiler for nimporter_plus')
        pytest.fail('expected nim fast_ops to compile and load via nimporter_plus')

    with pytest.raises(Exception, match = 'itemsize'):
        ops.fill_spans_indices(array.array('q', [0]), array.array('q', [1]), nim_mod.tensor_buffer(torch.zeros((2,), dtype = torch.int32)))

    with pytest.raises(Exception, match = 'same length'):
        ops.fill_spans_indices(array.array('q', [0]), array.array('q', [1, 2]), nim_mod.tensor_buffer(torch.zeros((3,), dtype = torch.int64)))

    with pytest.raises(Exception, match = 'overflow'):
        ops.fill_spans_indices(array.array('q', [0]), array.array('q', [5]), nim_mod.tensor_buffer(torch.zeros((2,), dtype = torch.int64)))

    empty_q, empty_u8 = array.array('q'), bytearray()
    with pytest.raises(Exception, match = 'too small'):
        ops.fill_sequence_masks(
            1, 4, 1,
            array.array('q', [0, 1]), array.array('q', [0]), array.array('q', [2]), array.array('q', [0]), bytearray([0]),
            False, -1, -2, 0, 1,
            nim_mod.tensor_buffer(torch.zeros((2,), dtype = torch.uint8)),
            nim_mod.tensor_buffer(torch.zeros((4,), dtype = torch.int64)),
            nim_mod.tensor_buffer(torch.zeros((4,), dtype = torch.int64)),
            empty_q, empty_u8, empty_q, empty_q, empty_q, empty_q
        )

    with pytest.raises(Exception, match = 'row_ptr'):
        ops.fill_sequence_masks(
            1, 4, 1,
            array.array('q', [0, 2]), array.array('q', [0]), array.array('q', [2]), array.array('q', [0]), bytearray([0]),
            False, -1, -2, 0, 1,
            nim_mod.tensor_buffer(torch.zeros((4,), dtype = torch.uint8)),
            nim_mod.tensor_buffer(torch.zeros((4,), dtype = torch.int64)),
            nim_mod.tensor_buffer(torch.zeros((4,), dtype = torch.int64)),
            empty_q, empty_u8, empty_q, empty_q, empty_q, empty_q
        )

def test_compact_slot_time_cond_parity():
    def _compare(model_fn, batch, times = None):
        torch.manual_seed(11)
        m_dense = model_fn()
        m_slot = deepcopy(m_dense)

        with patch('torch.randn_like', side_effect = torch.zeros_like):
            with patch.dict(os.environ, {'TRANSFUSION_USE_COMPACT_TIME_COND': '0'}):
                torch.manual_seed(22)
                l_dense = m_dense(batch, times = times) if times is not None else m_dense(batch)
                l_dense.backward()
            with patch.dict(os.environ, {'TRANSFUSION_USE_COMPACT_TIME_COND': '1'}):
                torch.manual_seed(22)
                l_slot = m_slot(batch, times = times) if times is not None else m_slot(batch)
                l_slot.backward()

        g_dense = {k: p.grad for k, p in m_dense.named_parameters() if p.grad is not None}
        g_slot = {k: p.grad for k, p in m_slot.named_parameters() if p.grad is not None}
        assert set(g_dense) == set(g_slot)
        assert torch.allclose(l_dense, l_slot, atol = 1e-5)
        for k in g_dense:
            assert torch.allclose(g_dense[k], g_slot[k], atol = 2e-5), f'grad mismatch on {k}'

    batch_mixed = [
        [randint(0, 8, (4,)), (0, randn(3, 4, 16)), randint(0, 8, (3,)), (0, randn(4, 3, 16))],
        [(0, randn(4, 4, 16)), randint(0, 8, (5,))],
    ]
    times_mixed = tensor([[0.25, 0.75], [0.5, 0.5]])

    _compare(lambda: build_model(prob_uncond = 0., block_causal = False), batch_mixed, times_mixed)
    _compare(lambda: build_model(prob_uncond = 0., block_causal = True), batch_mixed, times_mixed)
    _compare(lambda: build_model(prob_uncond = 0., block_causal = True, block_causal_context_noise = 0.15), batch_mixed, times_mixed)
    _compare(lambda: build_model(prob_uncond = 0., modality_experts = True), batch_mixed, times_mixed)
    _compare(lambda: build_model(prob_uncond = 0.), [[randint(0, 8, (6,))], [randint(0, 8, (4,))]])

def test_auto_flash_attn_backend_resolution():
    from transfusion_pytorch.transfusion import resolve_attn_backend, Transformer
    from transfusion_pytorch.mps_transfusion_attention import is_mps_transfusion_available

    use_flex, use_triton, use_mps = resolve_attn_backend()
    assert not use_flex
    assert use_mps == is_mps_transfusion_available()

    assert resolve_attn_backend(attn_backend = 'default') == (False, False, False)
    assert resolve_attn_backend(flash = False) == (False, False, False)
    assert resolve_attn_backend(flash = True) == resolve_attn_backend(attn_backend = 'flash')
    assert resolve_attn_backend(use_mps_attn = False, use_triton_attn = False) == (False, False, False)

    m_off = Transfusion(num_text_tokens = 8, dim_latent = 4, modality_default_shape = (2,), flash = False, transformer = dict(dim = 16, depth = 1, heads = 2, dim_head = 8))
    assert m_off.transformer.attn_backend == 'default'

    m_on = Transfusion(num_text_tokens = 8, dim_latent = 4, modality_default_shape = (2,), flash = True, transformer = dict(dim = 16, depth = 1, heads = 2, dim_head = 8))
    if is_mps_transfusion_available():
        assert m_on.transformer.use_mps_attn

@pytest.mark.parametrize('backend', ('mps', 'triton'))
def test_fused_transformer_ops_parity(backend):
    import torch.nn.functional as F
    from transfusion_pytorch.transfusion import AttentionResidual, _precompute_rotary, _apply_rotary_cos_sin, _rms_inv

    ar_cases = [(2, (2, 11), 64, 1), (9, (2, 9), 128, 1), (10, (13,), 96, 1), (4, (2, 11), 64, 4), (9, (2, 9), 96, 3), (3, (0, 5), 32, 4), (3, (2, 7), 16, 16)]
    if backend == 'mps':
        if not (torch.backends.mps.is_available() and hasattr(torch.mps, 'compile_shader')):
            pytest.skip('MPS with torch.mps.compile_shader required')
        from transfusion_pytorch.mps_fused_ops import (
            mps_qk_rmsnorm_rope as qk_rope_fn,
            mps_rope_qk as rope_qk_fn,
            mps_attention_residual as attn_res_fn,
            mps_swiglu as swiglu_fn,
            mps_swiglu_ffn as swiglu_ffn_fn,
        )
        device, amp_dtype, amp_l_tol, amp_g_tol = torch.device('mps'), torch.float16, 5e-3, 5e-2
        dtype_cases = ((torch.float32, 1e-5, 2e-5), (torch.float16, 1.5e-2, 5e-2))
    else:
        from transfusion_pytorch.triton_fused_ops import (
            HAS_TRITON,
            triton_qk_rmsnorm_rope as qk_rope_fn,
            triton_rope_qk as rope_qk_fn,
            triton_attention_residual as attn_res_fn,
            triton_swiglu as swiglu_fn,
            triton_swiglu_ffn as swiglu_ffn_fn,
        )
        if not (HAS_TRITON and torch.cuda.is_available()):
            pytest.skip('CUDA with Triton required')
        device, amp_dtype, amp_l_tol, amp_g_tol = torch.device('cuda'), torch.bfloat16, 5e-2, 2e-1
        dtype_cases = ((torch.float32, 1e-5, 2e-5), (torch.bfloat16, 8e-2, 2.5e-1))
        ar_cases += [(3, (2, 7), 1280, 1), (3, (2, 7), 1280, 4)]

    torch.manual_seed(0)

    # 1. fused QK-RMSNorm + RoPE + standalone RoPE
    for dt, atol_f, atol_g in dtype_cases:
        b, n, h, dh = 2, 15, 3, 64
        for use_norm in (True, False):
            for rot_dim in (0, 32, 64):
                qk_r = torch.randn(b, n, 2 * h * dh, device = device, dtype = dt, requires_grad = True)
                qk_f = qk_r.detach().clone().requires_grad_(True)
                qg_r = torch.randn(dh, device = device, requires_grad = True) if use_norm else None
                kg_r = torch.randn(dh, device = device, requires_grad = True) if use_norm else None
                qg_f = qg_r.detach().clone().requires_grad_(True) if use_norm else None
                kg_f = kg_r.detach().clone().requires_grad_(True) if use_norm else None

                rot = _precompute_rotary(torch.randn(b, 1, n, rot_dim, device = device), n) if rot_dim > 0 else None
                q_r, k_r = qk_r.view(b, n, 2, h, dh).unbind(dim = -3)
                if use_norm:
                    q_r = F.rms_norm(q_r, (dh,), qg_r.to(dt), eps = 1e-6)
                    k_r = F.rms_norm(k_r, (dh,), kg_r.to(dt), eps = 1e-6)
                q_r, k_r = q_r.transpose(1, 2), k_r.transpose(1, 2)
                if rot is not None:
                    q_r, k_r = _apply_rotary_cos_sin(rot, q_r, dt), _apply_rotary_cos_sin(rot, k_r, dt)

                cos_f, sin_f = (rot.cos_flat, rot.sin_flat) if rot is not None else (None, None)
                q_f, k_f = qk_rope_fn(qk_f, qg_f, kg_f, cos_f, sin_f, heads = h, dim_head = dh, eps = 1e-6)
                dq, dk = torch.randn_like(q_r), torch.randn_like(k_r)
                (q_r * dq + k_r * dk).sum().backward()
                (q_f * dq + k_f * dk).sum().backward()

                assert (q_r - q_f).abs().max().item() <= atol_f
                assert (k_r - k_f).abs().max().item() <= atol_f
                assert (qk_r.grad - qk_f.grad).abs().max().item() <= atol_g
                if use_norm:
                    gtol = atol_g * (1.0 if dt == torch.float32 else 10.0)
                    assert (qg_r.grad - qg_f.grad).abs().max().item() <= gtol
                    assert (kg_r.grad - kg_f.grad).abs().max().item() <= gtol

        rot = _precompute_rotary(torch.randn(1, 1, n, 32, device = device), n)
        qr = torch.randn(b, h, n, dh, device = device, dtype = dt, requires_grad = True)
        kr = torch.randn(b, h, n, dh, device = device, dtype = dt, requires_grad = True)
        qf, kf = qr.detach().clone().requires_grad_(True), kr.detach().clone().requires_grad_(True)
        qor, kor = _apply_rotary_cos_sin(rot, qr, dt), _apply_rotary_cos_sin(rot, kr, dt)
        qof, kof = rope_qk_fn(qf, kf, rot.cos_flat, rot.sin_flat)
        dq, dk = torch.randn_like(qor), torch.randn_like(kor)
        (qor * dq + kor * dk).sum().backward()
        (qof * dq + kof * dk).sum().backward()
        assert (qor - qof).abs().max().item() <= atol_f
        assert (qr.grad - qf.grad).abs().max().item() <= atol_f

    # 2. fused AttentionResidual (single- & multi-head, K <= 8 & K > 8, 3D & 2D, empty batch)
    for k_cnt, lead, dim, res_heads in ar_cases:
        ar = AttentionResidual(dim, heads = res_heads).to(device = device)
        hs_r = [torch.randn(*lead, dim, device = device, requires_grad = True) for _ in range(k_cnt)]
        hs_f = [h.detach().clone().requires_grad_(True) for h in hs_r]
        w_r = ar._proj_weight(torch.float32).detach().clone().requires_grad_(True)
        w_f = w_r.detach().clone().requires_grad_(True)
        invs_r, invs_f = [_rms_inv(h) for h in hs_r], [_rms_inv(h) for h in hs_f]
        w_t = w_r.reshape(res_heads, dim).transpose(0, 1)
        sims = [torch.matmul(h, w_t).float() * inv.unsqueeze(-1) for h, inv in zip(hs_r, invs_r)]
        attn = torch.stack(sims, dim = -1).softmax(dim = -1)
        out_r = sum(attn[..., k : k + 1] * hs_r[k].view(*lead, res_heads, dim // res_heads) for k in range(k_cnt)).reshape(*lead, dim)
        out_f = attn_res_fn(hs_f, invs_f, w_f)
        dy = torch.randn_like(out_r)
        (out_r * dy).sum().backward()
        (out_f * dy).sum().backward()
        if out_r.numel() > 0:
            assert (out_r - out_f).abs().max().item() <= 1e-5
            assert max((a.grad - b.grad).abs().max().item() for a, b in zip(hs_r, hs_f)) <= 5e-5
        assert (w_r.grad - w_f.grad).abs().max().item() <= 1e-4

    # 2b. fused SwiGLU + FeedForward(swiglu=True) (fp32/amp, bias/no-bias, 2D/3D/empty, extreme gates, hooks)
    from transfusion_pytorch.transfusion import FeedForward
    for dt, atol_f, atol_g in dtype_cases:
        for lead in ((2, 11), (0, 5), (7,)):
            for d_inner in (10, 85, 341):
                for has_bias in (False, True):
                    x_r = torch.randn(*lead, 2 * d_inner, device = device, dtype = dt, requires_grad = True)
                    x_f = x_r.detach().clone().requires_grad_(True)
                    b_r = torch.randn(2 * d_inner, device = device, requires_grad = True) if has_bias else None
                    b_f = b_r.detach().clone().requires_grad_(True) if has_bias else None
                    if x_r.numel() > 0:
                        with torch.no_grad():
                            x_r.view(-1, 2 * d_inner)[0, d_inner] = -100.0 if dt == torch.float32 else -20.0
                            x_f.copy_(x_r)

                    up_r = x_r.float() + b_r.to(dt).float() if has_bias else x_r.float()
                    v_r, g_r = up_r.chunk(2, dim = -1)
                    y_r = (F.silu(g_r) * v_r).to(dt)
                    y_f = swiglu_fn(x_f, b_f)
                    dy = torch.randn_like(y_r)
                    (y_r.float() * dy.float()).sum().backward()
                    (y_f.float() * dy.float()).sum().backward()

                    if y_r.numel() > 0:
                        assert torch.isfinite(y_f).all() and torch.isfinite(x_f.grad).all()
                        assert (y_r - y_f).abs().max().item() <= atol_f
                        assert (x_r.grad - x_f.grad).abs().max().item() <= atol_g
                    if has_bias:
                        btol = atol_g * (2.0 if dt == torch.float32 else 15.0)
                        assert (b_r.grad - b_f.grad).abs().max().item() <= btol

    for has_bias in (False, True):
        ff_r = FeedForward(32, expansion_factor = 3., swiglu = True, bias = has_bias).to(device)
        ff_f = deepcopy(ff_r)
        xr = torch.randn(2, 9, 32, device = device, requires_grad = True)
        xf = xr.detach().clone().requires_grad_(True)
        with patch.dict(os.environ, {'TRANSFUSION_USE_FUSED_SWIGLU': '0'}):
            yr = ff_r(xr)
        with patch.dict(os.environ, {'TRANSFUSION_USE_FUSED_SWIGLU': '1'}):
            yf = ff_f(xf)
        dy = torch.randn_like(yr)
        (yr * dy).sum().backward()
        (yf * dy).sum().backward()
        assert (yr - yf).abs().max().item() <= 1e-5
        assert (xr.grad - xf.grad).abs().max().item() <= 2e-5
        for p1, p2 in zip(ff_r.parameters(), ff_f.parameters()):
            assert (p1.grad - p2.grad).abs().max().item() <= 5e-5
        y_direct = swiglu_ffn_fn(xf.detach(), ff_f.experts[0][0].weight, ff_f.experts[0][3].weight, ff_f.experts[0][0].bias, ff_f.experts[0][3].bias)
        assert (y_direct - yf.detach()).abs().max().item() <= 1e-5

    # verify forward hooks on inner Linear still fire with swiglu=True
    ff_hook = FeedForward(32, swiglu = True).to(device)
    seen_hook = []
    h_ff = ff_hook.experts[0][0].register_forward_hook(lambda *_: seen_hook.append(1))
    try:
        ff_hook(torch.randn(2, 5, 32, device = device))
    finally:
        h_ff.remove()
    assert seen_hook == [1]

    # 3. End-to-end Transfusion (depth=9 K>8, autocast, MoT, multi-head attn_res, ff_swiglu)
    batch = [
        [torch.randint(0, 16, (5,), device = device), torch.randn(4, 4, 8, device = device)]
        for _ in range(2)
    ]
    env_keys = ('TRANSFUSION_USE_COMPACT_TIME_COND', 'TRANSFUSION_USE_FUSED_ADANORM', 'TRANSFUSION_USE_FUSED_QK_ROPE', 'TRANSFUSION_USE_FUSED_ATTN_RES', 'TRANSFUSION_USE_FUSED_SWIGLU')
    for cfg, use_amp in (
        (dict(num_text_tokens = 16, dim_latent = 8, channel_first_latent = False, modality_default_shape = (4, 4),
              transformer = dict(dim = 32, depth = 9, heads = 2, dim_head = 16, attn_backend = 'default')), False),
        (dict(num_text_tokens = 16, dim_latent = 8, channel_first_latent = False, modality_default_shape = (4, 4),
              transformer = dict(dim = 32, depth = 9, heads = 2, dim_head = 16, attn_res_heads = 4, attn_backend = 'default')), False),
        (dict(num_text_tokens = 16, dim_latent = 8, channel_first_latent = False, modality_default_shape = (4, 4),
              transformer = dict(dim = 32, depth = 3, heads = 2, dim_head = 16, attn_res_heads = 4, ff_swiglu = True, attn_backend = 'default')), True),
        (dict(num_text_tokens = 16, dim_latent = 8, channel_first_latent = False, modality_default_shape = (4, 4),
              modality_experts = True,
              transformer = dict(dim = 32, depth = 3, heads = 2, dim_head = 16, attn_res_heads = 4, ff_swiglu = True, attn_backend = 'default')), False),
    ):
        torch.manual_seed(7)
        m_ref = Transfusion(**cfg).to(device)
        m_opt = deepcopy(m_ref)
        ctx = (lambda: torch.amp.autocast(device.type, dtype = amp_dtype)) if use_amp else torch.enable_grad
        with patch.dict(os.environ, {k: '0' for k in env_keys}):
            torch.manual_seed(99)
            with ctx():
                l_ref = m_ref(batch)
            l_ref.backward()
        with patch.dict(os.environ, {k: '1' for k in env_keys}):
            torch.manual_seed(99)
            with ctx():
                l_opt = m_opt(batch)
            l_opt.backward()
        g_ref = {k: p.grad for k, p in m_ref.named_parameters() if p.grad is not None}
        g_opt = {k: p.grad for k, p in m_opt.named_parameters() if p.grad is not None}
        assert set(g_ref) == set(g_opt)
        assert (l_ref - l_opt).abs().item() <= (amp_l_tol if use_amp else 1e-5)
        assert max((g_ref[k] - g_opt[k]).abs().max().item() for k in g_ref) <= (amp_g_tol if use_amp else 5e-5)


def test_interleaved_state_action_mot_efficiency_and_parity():
    from collections import Counter
    from transfusion_pytorch import ModalityBatch, slot_adanorm, transfusion as tf_mod

    torch.manual_seed(17)
    B, T, D, depth = 4, 16, 32, 3

    def make_sa_model(*, block_causal = True, context_noise = 0., use_val_res = False, gate_values = True, with_critics = False):
        mods = dict(
            state = Modality(dim_latent = 6, default_shape = (1,), expert = True),
            action = Modality(dim_latent = 4, default_shape = (1,), expert = True),
        )
        if with_critics:
            mods['v'] = Modality(num_learned_tokens = 1, attend_to = ('state', 'action'), expert = True)
        return Transfusion(
            num_text_tokens = 12,
            block_causal = block_causal,
            block_causal_context_noise = context_noise,
            prob_uncond = 0.,
            modalities = mods,
            transformer = dict(
                dim = D, depth = depth, heads = 2, dim_head = D // 2,
                use_value_residual = use_val_res,
                attn_kwargs = dict(gate_values = gate_values),
                attn_backend = 'default',
            ),
        )

    sa_items_both = [
        (k, randn(B, 1, d))
        for _ in range(T)
        for k, d in (('state', 6), ('action', 4))
    ]
    sa_items_rl = [
        (('state', randn(B, 1, 6), 0.) if i % 2 == 0 else ('action', randn(B, 1, 4)))
        for i in range(2 * T)
    ]
    batch_both = ModalityBatch(sa_items_both)
    batch_rl = ModalityBatch(sa_items_rl)

    # variable-length interleaved trajectories (non-uniform ExpertRoute)
    batch_var = [
        [('state', randn(1, 6), 0.), ('action', randn(1, 4))] * 4,
        [('state', randn(1, 6), 0.), ('action', randn(1, 4))] * 2,
    ]

    # 1. exact forward & backward parity vs dense non-slot reference across all regimes
    def check_parity(model_fn, batch, *, times = None, return_loss = True):
        torch.manual_seed(31)
        m_ref = model_fn()
        m_opt = deepcopy(m_ref)
        with patch('torch.randn_like', side_effect = torch.zeros_like):
            with patch.dict(os.environ, {'TRANSFUSION_USE_COMPACT_TIME_COND': '0'}):
                torch.manual_seed(44)
                out_ref = m_ref(batch, times = times, return_loss = return_loss)
                (out_ref if return_loss else out_ref.sum()).backward()
            with patch.dict(os.environ, {'TRANSFUSION_USE_COMPACT_TIME_COND': '1'}):
                torch.manual_seed(44)
                out_opt = m_opt(batch, times = times, return_loss = return_loss)
                (out_opt if return_loss else out_opt.sum()).backward()

        assert torch.allclose(out_ref, out_opt, atol = 1e-5)
        g_ref = {k: p.grad for k, p in m_ref.named_parameters() if p.grad is not None}
        g_opt = {k: p.grad for k, p in m_opt.named_parameters() if p.grad is not None}
        assert set(g_ref) == set(g_opt)
        for k in g_ref:
            assert torch.allclose(g_ref[k], g_opt[k], atol = 2e-5), f'grad mismatch on {k}'

    check_parity(lambda: make_sa_model(block_causal = True), batch_both)
    check_parity(lambda: make_sa_model(block_causal = True), batch_rl)
    check_parity(lambda: make_sa_model(block_causal = True, context_noise = 0.2), batch_rl)
    check_parity(lambda: make_sa_model(block_causal = False), batch_rl)
    check_parity(lambda: make_sa_model(block_causal = True, use_val_res = True, gate_values = True), batch_rl)
    check_parity(lambda: make_sa_model(block_causal = True, gate_values = False), batch_var)
    check_parity(lambda: make_sa_model(block_causal = True), batch_rl, times = torch.rand(B))
    check_parity(lambda: make_sa_model(block_causal = False), batch_both, times = tensor(1.0), return_loss = False)
    check_parity(lambda: make_sa_model(block_causal = True), batch_both, times = tensor(0.5))

    # 2. projection counts, per-expert slot compaction, cached routing & batched prefill assertions
    model = make_sa_model(block_causal = True)
    # warmup compiled plan + expert route + per-expert slot plans
    loss = model(batch_rl)
    loss.backward()
    model.zero_grad()

    counts = Counter()
    shapes = {}
    handles = []

    def rec(name):
        def _h(mod, inp, out):
            counts[name] += 1
            shapes.setdefault(name, []).append(tuple(inp[0].shape))
        return _h

    handles.append(model.transformer.to_time_cond.register_forward_hook(rec('to_time_cond')))
    handles.append(model.text_embed.register_forward_hook(rec('text_embed')))
    for e_i, k in enumerate(model.expert_keys):
        l0 = model.transformer.layers[0]
        handles.append(l0[1].ada_norms[e_i].to_film.register_forward_hook(rec(f'ada[{k}].to_film')))
        handles.append(l0[1].ada_norms[e_i].to_ada_ln_zero.register_forward_hook(rec(f'ada[{k}].to_gate')))
        handles.append(l0[1].fn.experts[e_i].to_qk.register_forward_hook(rec(f'attn[{k}].to_qk')))
        handles.append(l0[1].fn.experts[e_i].to_out.register_forward_hook(rec(f'attn[{k}].to_out')))
        handles.append(l0[2].fn.experts[e_i][0].register_forward_hook(rec(f'ff[{k}].w1')))
    for s_i, k in enumerate(model.continuous_id_to_key):
        handles.append(model.latent_to_model_projs[s_i].register_forward_hook(rec(f'l2m[{k}]')))
        handles.append(model.model_to_latent_projs[s_i].register_forward_hook(rec(f'm2l[{k}]')))

    orig_split, orig_merge = tf_mod.ExpertRoute.split, tf_mod.ExpertRoute.merge
    orig_route, orig_chunk, orig_csr = tf_mod.build_expert_route, tf_mod.prepare_chunk_batch, slot_adanorm._build_csr_plan

    def spy_split(self, t):
        if t is not None:
            counts['split'] += 1
        return orig_split(self, t)

    def spy_merge(self, outs):
        counts['merge'] += 1
        return orig_merge(self, outs)

    def spy_route(*a, **kw):
        if not isinstance(a[0], tf_mod.ExpertRoute):
            counts['build_expert_route'] += 1
        return orig_route(*a, **kw)

    def spy_chunk(*a, **kw):
        counts['prepare_chunk_batch'] += 1
        return orig_chunk(*a, **kw)

    def spy_csr(*a, **kw):
        counts['_build_csr_plan'] += 1
        return orig_csr(*a, **kw)

    try:
        with patch.object(tf_mod.ExpertRoute, 'split', spy_split), \
             patch.object(tf_mod.ExpertRoute, 'merge', spy_merge), \
             patch.object(tf_mod, 'build_expert_route', spy_route), \
             patch.object(tf_mod, 'prepare_chunk_batch', spy_chunk), \
             patch.object(slot_adanorm, '_build_csr_plan', spy_csr):

            # A. steady-state training (state withheld w=0, action diffused)
            loss = model(batch_rl)
            loss.backward()
            model.zero_grad()
            assert counts['prepare_chunk_batch'] == 0
            assert counts['build_expert_route'] == 0
            assert counts['_build_csr_plan'] == 0
            assert counts['split'] == depth + 1
            assert counts['merge'] == depth + 1
            for k in model.expert_keys:
                assert counts[f'attn[{k}].to_qk'] == 1
                assert counts[f'attn[{k}].to_out'] == 1
                assert counts[f'ff[{k}].w1'] == 1
            # per-expert slot compaction: default -> 0 slots, state -> 1 slot (t=1.0), action -> 1 + B*T slots
            assert shapes['ada[default].to_film'] == [(0, 4 * D)]
            assert shapes['ada[default].to_gate'] == [(0, 4 * D)]
            assert shapes['ada[state].to_film'] == [(1, 4 * D)]
            assert shapes['ada[state].to_gate'] == [(1, 4 * D)]
            assert shapes['ada[action].to_film'] == [(1 + B * T, 4 * D)]

            # B. shared per-trajectory times=(B,) collapses to 1 + B slots instead of 1 + B*T
            _ = model(batch_rl, times = torch.rand(B))
            counts.clear()
            shapes.clear()
            _ = model(batch_rl, times = torch.rand(B))
            assert shapes['to_time_cond'] == [(1, 1 + B)]
            assert shapes['ada[state].to_film'] == [(1, 4 * D)]
            assert shapes['ada[action].to_film'] == [(1 + B, 4 * D)]

            # C. clean scalar return_loss=False collapses to 1 slot total
            _ = model(batch_both, times = tensor(1.0), return_loss = False)
            counts.clear()
            shapes.clear()
            _ = model(batch_both, times = tensor(1.0), return_loss = False)
            assert shapes['to_time_cond'] == [(1, 1)]
            assert shapes['ada[state].to_film'] == [(1, 4 * D)]
            assert shapes['ada[action].to_film'] == [(1, 4 * D)]

            # D. prefill_many batches all B*T slices into 1 l2m call/modality, 1 text_embed, 1 time slot
            counts.clear()
            shapes.clear()
            ctxs = model.prefill_many(batch_both.unbind())
            assert counts['l2m[state]'] == 1 and shapes['l2m[state]'] == [(B * T, 1, 6)]
            assert counts['l2m[action]'] == 1 and shapes['l2m[action]'] == [(B * T, 1, 4)]
            assert counts['text_embed'] == 1
            assert shapes['to_time_cond'] == [(1, 1)]
            assert counts['ada[default].to_film'] == 0
            assert shapes['ada[state].to_film'] == [(1, 4 * D)]
            assert shapes['ada[action].to_film'] == [(1, 4 * D)]
            assert counts['split'] == depth + 1 and counts['merge'] == depth + 1

            # E. extend_prefill_many matches fresh prefill_many and batches projections
            half_items = sa_items_both[:T]
            tail_items = sa_items_both[T:]
            ctxs_half = model.prefill_many(ModalityBatch(half_items).unbind())
            counts.clear()
            shapes.clear()
            ctxs_ext = model.extend_prefill_many(ctxs_half, ModalityBatch(tail_items).unbind())
            assert counts['l2m[state]'] == 1 and counts['l2m[action]'] == 1
            assert shapes['to_time_cond'] == [(1, 1)]
            for c_full, c_ext in zip(ctxs, ctxs_ext):
                assert torch.allclose(c_full.cache, c_ext.cache, atol = 1e-4)
                assert torch.allclose(c_full.last_logits, c_ext.last_logits, atol = 1e-4)
    finally:
        for h in handles:
            h.remove()

    # 3. forward_learned_tokens on clean SASASASASASA uses 1 time slot and matches cached prefill with autograd
    m_crit = make_sa_model(with_critics = True)
    seen_tc = []
    h_tc = m_crit.transformer.to_time_cond.register_forward_hook(lambda m, inp, out: seen_tc.append(tuple(inp[0].shape)))
    try:
        full_v = m_crit.forward_learned_tokens(ModalityBatch([*sa_items_both, 'v']))['v']
        assert seen_tc == [(1, 1)]
    finally:
        h_tc.remove()

    ctxs_c = m_crit.prefill_many(ModalityBatch(sa_items_both[:-1]).unbind())
    last_a = sa_items_both[-1][1].clone().requires_grad_(True)
    cached_v = m_crit.forward_learned_tokens(ModalityBatch([('action', last_a), 'v']), prefilled = ctxs_c)['v']
    for vf, vc in zip(full_v, cached_v):
        assert torch.allclose(vf, vc, atol = 1e-4)
    sum(v.sum() for v in cached_v).backward()
    assert last_a.grad is not None and last_a.grad.abs().sum() > 0.

    # 4. multi-step cached SASASASA rollout via sample_many(..., return_prefilled=True) preserves exact KV parity
    m_roll = make_sa_model(block_causal = True).eval()
    with torch.no_grad():
        s0 = randn(2, 1, 6)
        a0, a1 = randn(2, 1, 4), randn(2, 1, 4)
        base_ctxs = m_roll.prefill_many(ModalityBatch([('state', s0)]).unbind())
        assert all(c.last_token_id == m_roll.get_modality_info('state').eom_id for c in base_ctxs)
        torch.manual_seed(77)
        s1_list, ctxs1 = m_roll.sample_many(
            ModalityBatch([('action', a0)]).unbind(),
            prefilled = base_ctxs, output_modality = ('state', (1,)),
            modality_steps = 3, cfg_scale = 1.0,
            return_unprocessed_modalities = True, return_prefilled = True, show_pbar = False,
        )
        s1 = torch.stack(s1_list)
        # verify incremental KV cache matches fresh prefill on [s0, a0, s1]
        fresh_ctxs1 = m_roll.prefill_many(ModalityBatch([('state', s0), ('action', a0), ('state', s1)]).unbind())
        for c_inc, c_fr in zip(ctxs1, fresh_ctxs1):
            assert c_inc.seq_len == c_fr.seq_len
            assert torch.allclose(c_inc.cache, c_fr.cache, atol = 1e-4)
        s2_list, ctxs2 = m_roll.sample_many(
            ModalityBatch([('action', a1)]).unbind(),
            prefilled = ctxs1, output_modality = ('state', (1,)),
            modality_steps = 3, cfg_scale = 1.0,
            return_unprocessed_modalities = True, return_prefilled = True, show_pbar = False,
        )
        assert len(s2_list) == 2 and all(t.shape == (1, 6) for t in s2_list)
        assert all(c.last_token_id == m_roll.get_modality_info('state').eom_id for c in ctxs2)

        # verify `sample_many` inline Generate fast KV-workspace path matches general `_ProgramRunner` path
        from transfusion_pytorch import Generate
        from transfusion_pytorch import sampling as sampling_mod

        m_euler = make_sa_model(block_causal = True).eval()
        m_euler._odeint_kwargs = dict(method = 'euler')
        e_ctxs = m_euler.prefill_many(ModalityBatch([('state', s0)]))
        a_roll = torch.stack((a0, a1), dim = 1)  # (2, 2, 1, 4)
        gen_s = Generate('state', shape = (1,), steps = 3)
        zero_z = torch.zeros((1, 6))

        mb_prompt = ModalityBatch([item for h in range(2) for item in (('action', a_roll[:, h]), gen_s)])
        fast_samples = m_euler.sample_many(
            mb_prompt, prefilled = e_ctxs, cfg_scale = 1.0,
            init_modality_noise = zero_z, return_only_generated = True,
            return_unprocessed_modalities = True, show_pbar = False,
        )
        fast_roll = torch.stack([s.stack('state') for s in fast_samples])

        # compare against general `_ProgramRunner` path (fast path disabled)
        with patch.object(sampling_mod, '_try_fast_continuous_rollout', return_value = None):
            ref_samples = m_euler.sample_many(
                mb_prompt, prefilled = e_ctxs, cfg_scale = 1.0,
                init_modality_noise = zero_z, return_only_generated = True,
                return_unprocessed_modalities = True, show_pbar = False,
            )
        ref_roll = torch.stack([s.stack('state') for s in ref_samples])
        assert torch.allclose(fast_roll, ref_roll, atol = 1e-5)

        # verify repeated prefilled contexts (E=2 -> B=6 candidates) + regular list prompts hit the fast path
        ctxs_rep = [c for c in e_ctxs for _ in range(3)]
        a_bcast = a_roll.repeat_interleave(3, dim = 0)
        list_prompts = [[item for h in range(2) for item in (('action', a_bcast[b, h]), gen_s)] for b in range(6)]
        bcast_samples = m_euler.sample_many(
            list_prompts, prefilled = ctxs_rep, cfg_scale = 1.0,
            init_modality_noise = zero_z, return_only_generated = True,
            return_unprocessed_modalities = True, show_pbar = False,
        )
        bcast_roll = torch.stack([s.stack('state') for s in bcast_samples])
        assert bcast_roll.shape == (6, 2, 1, 6)
        assert torch.allclose(bcast_roll[::3], fast_roll, atol = 1e-5)

        # multi-token shaped modality rollout parity (2x2 obs, 2-token act) via `sample_many`
        m_grid = Transfusion(
            num_text_tokens = 8, block_causal = True, prob_uncond = 0.,
            odeint_kwargs = dict(method = 'euler'),
            modalities = dict(
                obs = Modality(dim_latent = 4, default_shape = (2, 2), expert = True),
                act = Modality(dim_latent = 2, default_shape = (2,), expert = True),
            ),
            transformer = dict(dim = 32, depth = 2, heads = 2, dim_head = 16, ff_swiglu = True, attn_backend = 'default'),
        ).eval()
        g_ctxs = m_grid.prefill_many(ModalityBatch([('obs', randn(2, 2, 2, 4))]))
        g_acts = randn(2, 2, 2, 2)
        gen_o = Generate('obs', shape = (2, 2), steps = 3)
        g_mb = ModalityBatch([item for h in range(2) for item in (('act', g_acts[:, h]), gen_o)])
        g_fast = torch.stack([s.stack('obs') for s in m_grid.sample_many(
            g_mb, prefilled = g_ctxs, cfg_scale = 1.0,
            init_modality_noise = torch.zeros((4, 4)),
            return_only_generated = True, return_unprocessed_modalities = True, show_pbar = False,
        )])
        with patch.object(sampling_mod, '_try_fast_continuous_rollout', return_value = None):
            g_ref = torch.stack([s.stack('obs') for s in m_grid.sample_many(
                g_mb, prefilled = g_ctxs, cfg_scale = 1.0,
                init_modality_noise = torch.zeros((4, 4)),
                return_only_generated = True, return_unprocessed_modalities = True, show_pbar = False,
            )])
        assert torch.allclose(g_fast, g_ref, atol = 1e-5)
