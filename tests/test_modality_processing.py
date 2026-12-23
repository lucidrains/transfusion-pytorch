import array
import math
import os
import time
from copy import deepcopy
from unittest.mock import patch

import pytest

import torch
from torch import nn, randint, randn, tensor

from transfusion_pytorch import nim as nim_mod
from transfusion_pytorch.transfusion import Transfusion, Modality, WelfordNormalizer, build_expert_route
from transfusion_pytorch.modality_processing import (
    PROCESSING_STRATEGIES,
    ROUTING_CANDIDATES,
    DEFAULT_PROCESSING_STRATEGY,
    get_processing_strategy,
    assert_strategies_equivalent,
    structure_signature,
    StrategyRouter,
    ROUTER,
    process_modality_batch_auto,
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
    assert callable(PROCESSING_STRATEGIES['auto'])

    model = build_model()
    assert model.modality_processing == 'auto'

def test_routing_candidates_exclude_naive():
    assert 'naive' not in ROUTING_CANDIDATES
    assert all(candidate in PROCESSING_STRATEGIES for candidate in ROUTING_CANDIDATES)

def test_explicit_strategy_override():
    for strategy in ('naive', 'grouped', 'flat', 'hybrid', 'auto'):
        model = build_model(modality_processing = strategy)
        assert model.modality_processing == strategy

def test_unknown_strategy_raises():
    with pytest.raises(AssertionError):
        build_model(modality_processing = 'not-a-strategy')

def test_get_processing_strategy():
    assert callable(get_processing_strategy('auto'))
    assert get_processing_strategy('auto') is process_modality_batch_auto

    with pytest.raises(AssertionError):
        get_processing_strategy('not-a-strategy')

# structure signature

def test_structure_signature_deterministic_and_content_agnostic():
    model = build_model()

    batch_a = make_batch(text_len = 7, image_shape = (4, 4), num_images = 2)
    batch_b = make_batch(text_len = 7, image_shape = (4, 4), num_images = 2) # same structure, different token values

    times = tensor([[0.5, 0.9], [0.5, 0.9]])

    key_a = structure_signature(batch_a, model, need_axial_pos_emb = False, return_loss = True, return_embed = False)
    key_b = structure_signature(batch_b, model, need_axial_pos_emb = False, return_loss = True, return_embed = False)

    assert key_a == key_b
    assert key_a == structure_signature(batch_a, model, need_axial_pos_emb = False, return_loss = True, return_embed = False) # repeated calls stable

def test_structure_signature_distinguishes_batch_structure():
    model = build_model()

    base = structure_signature(make_batch(num_images = 1), model, need_axial_pos_emb = False, return_loss = True, return_embed = False)

    different = {
        'different shape': structure_signature(make_batch(image_shape = (5, 5)), model, need_axial_pos_emb = False, return_loss = True, return_embed = False),
        'different count': structure_signature(make_batch(num_images = 2), model, need_axial_pos_emb = False, return_loss = True, return_embed = False),
        'different batch size': structure_signature(make_batch(batch = 3), model, need_axial_pos_emb = False, return_loss = True, return_embed = False),
        'different modality type': structure_signature(make_batch(modality_type = 1), build_model(dim_latent = (16, 16), modality_default_shape = ((4, 4), (4, 4))), need_axial_pos_emb = False, return_loss = True, return_embed = False),
    }

    for label, key in different.items():
        assert key != base, f'signature failed to distinguish: {label}'

def test_structure_signature_distinguishes_flags():
    model = build_model()
    batch = make_batch()

    base = structure_signature(batch, model, need_axial_pos_emb = False, return_loss = True, return_embed = False)

    assert structure_signature(batch, model, need_axial_pos_emb = True, return_loss = True, return_embed = False) != base
    assert structure_signature(batch, model, need_axial_pos_emb = False, return_loss = False, return_embed = True) != base
    assert structure_signature(batch, model, need_axial_pos_emb = False, return_loss = True, return_embed = True) != base

def test_structure_signature_text_only():
    model = build_model()
    batch = [[randint(0, 8, (7,))] for _ in range(2)]

    key = structure_signature(batch, model, need_axial_pos_emb = False, return_loss = True, return_embed = False)

    assert key[-1] == () # no modalities in the structure
    assert key[3] > 0    # but text tokens are counted

def test_structure_signature_bare_modality_and_scalar_tokens():
    # bare float tensors are treated as type 0 modalities, scalar ints as text (matching the scan)

    model = build_model()

    bare = [[randint(0, 8, (7,)), randn(4, 4, 16), randint(0, 8, (3,))] for _ in range(2)]
    explicit = [[randint(0, 8, (7,)), (0, randn(4, 4, 16)), randint(0, 8, (3,))] for _ in range(2)]

    key_bare = structure_signature(bare, model, need_axial_pos_emb = False, return_loss = True, return_embed = False)
    key_explicit = structure_signature(explicit, model, need_axial_pos_emb = False, return_loss = True, return_embed = False)

    assert key_bare == key_explicit

    scalar = [[randint(0, 8, (7,)), randint(0, 8, ()), (0, randn(4, 4, 16)), randint(0, 8, (3,))] for _ in range(2)]
    key_scalar = structure_signature(scalar, model, need_axial_pos_emb = False, return_loss = True, return_embed = False)

    assert key_scalar[3] == key_explicit[3] + 2 # the two scalar tokens count as one text token each

# router mechanics

def test_router_picks_fastest(monkeypatch):
    # replace every candidate with a function that sleeps a controlled duration -
    # the router must return the fastest one

    sleeps = {'grouped': 0.05, 'flat': 0.01, 'hybrid': 0.1}

    def make_slow(sleep):
        def slow_strategy(*args, **kwargs):
            time.sleep(sleep)
        return slow_strategy

    monkeypatch.setitem(PROCESSING_STRATEGIES, 'grouped', make_slow(sleeps['grouped']))
    monkeypatch.setitem(PROCESSING_STRATEGIES, 'flat', make_slow(sleeps['flat']))
    monkeypatch.setitem(PROCESSING_STRATEGIES, 'hybrid', make_slow(sleeps['hybrid']))

    router = StrategyRouter(warmup = 0, iters = 1)

    model = build_model()
    batch = make_batch(num_images = 2)

    chosen = router.route(batch, tensor([[0.5, 0.5], [0.5, 0.5]]), model, need_axial_pos_emb = False, return_loss = True, return_embed = False)

    assert chosen == 'flat'

def test_router_measure_called_once_per_structure(monkeypatch):
    router = StrategyRouter(warmup = 0, iters = 1)

    calls = []
    original_measure = router.measure

    def counting_measure(*args, **kwargs):
        calls.append(kwargs)
        return original_measure(*args, **kwargs)

    monkeypatch.setattr(router, 'measure', counting_measure)

    model = build_model()
    batch = make_batch(num_images = 2)
    times = tensor([[0.5, 0.5], [0.5, 0.5]])

    kwargs = dict(need_axial_pos_emb = False, return_loss = True, return_embed = False)

    first = router.route(batch, times, model, **kwargs)
    second = router.route(batch, times, model, **kwargs)
    third = router.route(make_batch(num_images = 3), tensor([[0.5] * 3, [0.5] * 3]), model, **kwargs)

    assert len(calls) == 2 # measured for the first structure, reused for the second call, measured again for the new structure
    assert first == second

def test_router_skips_measurement_for_text_only(monkeypatch):
    # text only batches are routed without timing anything

    router = StrategyRouter()

    for name in ROUTING_CANDIDATES:
        monkeypatch.setitem(PROCESSING_STRATEGIES, name, lambda *args, **kwargs: pytest.fail(f'{name} should not be measured for a text-only batch'))

    model = build_model()
    batch = [[randint(0, 8, (7,))] for _ in range(2)]

    chosen = router.route(batch, torch.ones(2, 1), model, need_axial_pos_emb = False, return_loss = True, return_embed = False)

    assert chosen == 'hybrid'
    assert router.cache  # but the decision is still cached

def test_router_cache_eviction():
    router = StrategyRouter(warmup = 0, iters = 1, max_cache = 2)

    model = build_model()
    times = tensor([[0.5], [0.5]])

    kwargs = dict(need_axial_pos_emb = False, return_loss = True, return_embed = False)

    shapes = [(4, 4), (5, 5), (6, 6)]

    for shape in shapes:
        router.route(make_batch(image_shape = shape), times, model, **kwargs)

    assert len(router.cache) <= 2

    oldest_shape = shapes[0]
    assert router.route(make_batch(image_shape = oldest_shape), times, model, **kwargs) is not None # re-routing an evicted structure just re-measures

def test_router_clear():
    router = StrategyRouter(warmup = 0, iters = 1)

    model = build_model()
    batch = make_batch(num_images = 2)
    kwargs = dict(need_axial_pos_emb = False, return_loss = True, return_embed = False)

    router.route(batch, tensor([[0.5, 0.5], [0.5, 0.5]]), model, **kwargs)
    assert router.cache

    router.clear()
    assert not router.cache

def test_router_restricted_candidates(monkeypatch):
    # only the given candidates are timed

    calls = []

    def tracked(name):
        def fn(*args, **kwargs):
            calls.append(name)
        return fn

    for name in ROUTING_CANDIDATES:
        monkeypatch.setitem(PROCESSING_STRATEGIES, name, tracked(name))

    router = StrategyRouter(candidates = ('grouped',), warmup = 0, iters = 1)

    model = build_model()
    batch = make_batch(num_images = 2)

    chosen = router.route(batch, tensor([[0.5, 0.5], [0.5, 0.5]]), model, need_axial_pos_emb = False, return_loss = True, return_embed = False)

    assert chosen == 'grouped'
    assert set(calls) == {'grouped'}

def test_global_router_and_auto_strategy_are_wired():
    assert isinstance(ROUTER, StrategyRouter)
    assert PROCESSING_STRATEGIES['auto'] is process_modality_batch_auto

# auto strategy correctness - equivalent to every explicit strategy on every profile

def test_auto_equivalence_all_profiles():
    # the auto strategy must produce outputs identical to every explicit strategy,
    # regardless of which one the router happens to pick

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
        assert_strategies_equivalent(model, batch, times, need_axial_pos_emb = False, return_loss = True, return_embed = False)
        assert_strategies_equivalent(model, batch, times, need_axial_pos_emb = False, return_loss = False, return_embed = True)

        if model.modality_default_shape != ():
            assert_strategies_equivalent(model, batch, times, need_axial_pos_emb = True, return_loss = True, return_embed = False)

def test_auto_direct_equivalence(monkeypatch):
    # direct comparison of the auto strategy against the router's chosen strategy

    router = StrategyRouter(warmup = 0, iters = 1)

    monkeypatch.setattr('transfusion_pytorch.modality_processing.ROUTER', router)

    model = build_model()
    batch = make_batch(num_images = 2)
    times = tensor([[0.5, 0.5], [0.5, 0.5]])

    kwargs = dict(need_axial_pos_emb = False, return_loss = True, return_embed = False)

    out_auto = process_modality_batch_auto(batch, times, model, **kwargs)

    chosen = router.route(batch, times, model, **kwargs)
    out_chosen = get_processing_strategy(chosen)(batch, times, model, **kwargs)

    # same outputs (equivalence is verified with deterministic noise)

    from unittest import mock

    with mock.patch('torch.randn_like', side_effect = lambda t: torch.zeros_like(t)):
        out_auto = process_modality_batch_auto(batch, times, model, **kwargs)
        out_chosen = get_processing_strategy(chosen)(batch, times, model, **kwargs)

    assert torch.equal(out_auto.text, out_chosen.text)
    assert torch.equal(out_auto.modality_tokens, out_chosen.modality_tokens)
    assert out_auto.modality_positions == out_chosen.modality_positions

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

def test_auto_text_only_router_shortcut(monkeypatch):
    # a batch of text only samples routed directly through the auto strategy - the router
    # must pick a strategy without measuring anything

    router = StrategyRouter()

    def fail_measure(*args, **kwargs):
        pytest.fail('should not measure strategies for a text-only batch')

    monkeypatch.setattr(router, 'measure', fail_measure)
    monkeypatch.setattr('transfusion_pytorch.modality_processing.ROUTER', router)

    model = build_model()
    batch = [[randint(0, 8, (7,))] for _ in range(2)]

    out = process_modality_batch_auto(batch, torch.ones(2, 1), model, need_axial_pos_emb = False, return_loss = True, return_embed = False)

    assert torch.equal(out.text, torch.stack([sample[0] for sample in batch])) # the text is assembled as-is
    assert torch.equal(out.modality_tokens, torch.zeros(2, 7, 16)) # no modality tokens
    assert out.modality_positions == [[], []]
    assert out.total_tokens == 14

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

    from transfusion_pytorch.modality_processing import scan_batch_for_structure

    batch = make_batch(num_images = 2)
    times = tensor([[0.5, 0.9], [0.3, 0.7]])

    # the k-th modality of a sample must read `times[b, k]`, in order - not `times[b, 0]` for all

    records, _ = scan_batch_for_structure(batch, times, build_model())

    assert torch.allclose(torch.stack([record.time for record in records]), times.flatten())

    losses = dict()

    for strategy in ('naive', 'grouped', 'flat', 'hybrid', 'auto'):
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

    out = get_processing_strategy('grouped')(batch, times, model, need_axial_pos_emb = False, return_loss = True, return_embed = False)

    assert out.modality_positions[0] == [(0, 13, 49), (0, 72, 36)]
    assert out.modality_positions[1] == [(0, 11, 49), (0, 71, 64)]
    assert out.total_tokens == 249

def test_unet_encoder_flat_falls_back_for_nonlinear_projection():
    from einops.layers.torch import Rearrange
    from transfusion_pytorch.modality_processing import latent_projection_is_linear

    model = build_unet_model()

    assert not latent_projection_is_linear(model.get_modality_info(0).latent_to_model)
    assert latent_projection_is_linear(nn.Sequential(Rearrange('b d ... -> b ... d'), nn.Linear(8, 16)), expected_rearrange = 'b d ... -> b ... d')
    assert not latent_projection_is_linear(Rearrange('b (h p1) (w p2) c -> b h w (p1 p2 c)', p1 = 2, p2 = 2))

    batch = make_unet_batch()
    times = torch.ones(2, 2)

    from unittest import mock

    with mock.patch('torch.randn_like', side_effect = lambda t: torch.zeros_like(t)):
        out_flat = get_processing_strategy('flat')(batch, times, model, need_axial_pos_emb = False, return_loss = True, return_embed = False)
        out_naive = get_processing_strategy('naive')(batch, times, model, need_axial_pos_emb = False, return_loss = True, return_embed = False)

    assert torch.equal(out_flat.modality_tokens, out_naive.modality_tokens)
    assert out_flat.modality_positions == out_naive.modality_positions

    # channel-last patchifying Rearrange falls back cleanly and keeps temp batch dim in process_instance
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
        filled, _ = apply_clean_context_times(base, None, coords)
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

    # 4. all registered strategies accept uniform block_causal / context_times / dual_ctx kwargs
    m_bc = build_model()
    for name in PROCESSING_STRATEGIES:
        out = get_processing_strategy(name)(
            make_batch(num_images = 1),
            tensor([[0.5], [0.5]]),
            m_bc,
            need_axial_pos_emb = False,
            return_loss = True,
            return_embed = False,
            block_causal = True
        )
        assert out.noisy_tokens is not None


def test_nim_spans_and_repeat_indices_parity():
    with patch.dict(os.environ, {'TRANSFUSION_USE_NIM': '1'}):
        nim_ops = nim_mod.get_nim_fast_ops()
    assert nim_ops is not None, 'expected nim fast_ops to compile and load via nimporter_plus'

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

