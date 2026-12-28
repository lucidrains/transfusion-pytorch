# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "einops",
#   "ema-pytorch",
#   "fire",
#   "gymnasium[box2d]",
#   "hl-gauss-pytorch",
#   "memmap-replay-buffer>=0.3.1",
#   "moviepy>=1.0.3",
#   "numpy",
#   "torch",
#   "torch-einops-utils>=0.2.10",
#   "tqdm",
#   "transfusion-pytorch",
# ]
# ///
"""
Unified Mixture-of-Transformers (MoT) Transfusion RL agent on LunarLander-v3:
  - shared 'default' trunk for state observations
  - dedicated 'action' flow expert with advantage-quantile conditioning (pi*0.6 + CFG)
  - dedicated 'v' and 'q' learned-token critic experts with HL-Gauss distributional RL
  - cached-prefix Q-gradient flow guidance (QGF) via `prefill_many` + `velocity_guide_fn`
"""

from __future__ import annotations

import copy
import math
import random
from contextlib import nullcontext
from functools import partial
from shutil import rmtree

import fire
import gymnasium as gym
import numpy as np
from loguru import logger
from tqdm import tqdm

import torch
from torch import Tensor, cat, nn, stack
from torch.autograd import grad as torch_grad
from torch.nn import Module
from torch.optim import AdamW

from einops import rearrange, reduce
from ema_pytorch import EMA
from hl_gauss_pytorch import HLGaussLoss
from memmap_replay_buffer import StreamReplayBuffer
from torch_einops_utils import (
    cast_tensor,
    clamp,
    format_table,
    frozen,
    pack_with_inverse,
    pad_right_ndim,
    temp_eval,
)
from torch_einops_utils.device import module_device
from torch_einops_utils.shape import divisible_by, exists

from transfusion_pytorch import Modality, ModalityBatch, Transfusion

# helpers

def mlp(dim_in: int, dim_out: int, dim_hidden: int) -> Module:
    return nn.Sequential(
        nn.Linear(dim_in, dim_hidden),
        nn.SiLU(),
        nn.Linear(dim_hidden, dim_out),
    )

class QuantileEmbed(Module):
    def __init__(self, dim: int):
        super().__init__()
        assert divisible_by(dim, 2)
        self.register_buffer('freqs', torch.randn(dim // 2) * (2. * math.pi))
        self.proj = nn.Sequential(nn.Linear(dim + 1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.null_emb = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        freqs = x * self.freqs
        emb = self.proj(cat((x, freqs.sin(), freqs.cos()), dim = -1))
        return torch.where(x < 0., self.null_emb, emb)

# unified MoT Transfusion agent

class TransfusionAdvAgent(Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        *,
        chunk_size: int = 2,
        n_step: int = 6,
        gamma: float = 0.99,
        dim: int = 128,
        depth: int = 3,
        heads: int = 4,
        ff_expansion_factor: int = 3,
        critic_lr: float = 5e-4,
        actor_lr: float = 3e-4,
        ema_beta: float = 0.99,
        expectile_v: float = 0.75,
        cond_drop_prob: float = 0.15,
        flow_steps: int = 6,
        attn_backend: str = 'default',
        device: torch.device = torch.device('cpu'),
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.chunk_dim = chunk_size * action_dim
        self.horizon = max(n_step, chunk_size)
        self.gamma = gamma
        self.expectile_v = expectile_v
        self.cond_drop_prob = cond_drop_prob
        self.flow_steps = flow_steps

        self.register_buffer('gammas', gamma ** torch.arange(self.horizon, dtype = torch.float32))

        num_bins = 151
        self.hl_gauss = HLGaussLoss(
            min_value = -250.,
            max_value = 300.,
            num_bins = num_bins,
            sigma_to_bin_ratio = 0.75,
            clamp_to_range = True,
            warn_out_of_range = False,
        )

        self.model = Transfusion(
            num_text_tokens = 2,
            text_loss_weight = 0.,
            flow_loss_weight = 3.0, # 1.0x MSE across 3 modalities (state w=0, adv w=0, action w=1)
            block_causal = True,
            prob_uncond = 0.,
            odeint_kwargs = dict(method = 'euler'),
            modalities = dict(
                state    = Modality(dim_latent = state_dim, default_shape = (1,), pre_post_enc_dec = (mlp(state_dim, dim, dim), nn.Linear(dim, state_dim, bias = False))),
                adv      = Modality(dim_latent = 1, default_shape = (1,), pre_post_enc_dec = (QuantileEmbed(dim), nn.Linear(dim, 1, bias = False)), expert = 'action'),
                action   = Modality(dim_latent = self.chunk_dim, default_shape = (1,), pre_post_enc_dec = (mlp(self.chunk_dim, dim, dim), mlp(dim, self.chunk_dim, dim)), expert = 'action'),
                q_action = Modality(dim_latent = self.chunk_dim, default_shape = (1,), pre_post_enc_dec = (mlp(self.chunk_dim, dim, dim), nn.Linear(dim, self.chunk_dim, bias = False)), expert = 'q'),
                v        = Modality(num_learned_tokens = 1, attend_to = ('state',), head = mlp(dim, num_bins, dim * 2), expert = 'v'),
                q        = Modality(num_learned_tokens = 1, attend_to = ('state', 'q_action'), head = mlp(dim, num_bins, dim * 2), expert = 'q'),
            ),
            transformer = dict(
                dim = dim,
                depth = depth,
                heads = heads,
                dim_head = dim // heads,
                ff_expansion_factor = ff_expansion_factor,
                attn_kwargs = dict(gate_values = False),
                attn_backend = attn_backend,
            ),
        )

        self.ema = EMA(self.model, beta = ema_beta, include_online_model = False, update_every = 1, update_after_step = 0)
        self.to(device)

        self.trunk_params = self.model.expert_parameters('default')
        self.actor_params = self.model.expert_parameters('action')
        self.critic_params = self.model.expert_parameters('v', 'q')

        self.opt = AdamW([
            dict(params = self.critic_params, lr = critic_lr),
            dict(params = self.actor_params,  lr = actor_lr),
            dict(params = self.trunk_params,  lr = actor_lr),
        ], weight_decay = 1e-4)
        self.ema.add_to_optimizer_post_step_hook(self.opt)

    @property
    def device(self) -> torch.device:
        return module_device(self)

    def learn(self, batch) -> tuple[float, float, float]:
        states = batch.first_state
        actions = rearrange(batch.action[:, :self.chunk_size], 'b c a -> b (c a)')
        n_returns = reduce(batch.reward * self.gammas, 'b h -> b', 'sum')
        discounts = self.gamma ** batch.lens.float()

        # 1. n-step distributional Q(s, a) + upper-expectile V(s)

        with torch.no_grad(), temp_eval(self.ema):
            next_s = rearrange(batch.last_next_state, 'b d -> b 1 d')
            next_v_logits = rearrange(stack(self.ema.ema_model.forward_learned_tokens(ModalityBatch([('state', next_s), 'v']))['v']), 'b 1 1 k -> b k')
            target_q = n_returns + (1. - batch.last_done) * discounts * self.hl_gauss(next_v_logits)

        s_in, a_in = rearrange(states, 'b d -> b 1 d'), rearrange(actions, 'b d -> b 1 d')
        toks = self.model.forward_learned_tokens(ModalityBatch([('state', s_in), 'v', ('q_action', a_in), 'q']))
        v_logits = rearrange(stack(toks['v']), 'b 1 1 k -> b k')
        q_logits = rearrange(stack(toks['q']), 'b 1 1 k -> b k')

        q_loss = self.hl_gauss(q_logits, target_q)

        q_mean = self.hl_gauss(q_logits).detach()
        v_mean = self.hl_gauss(v_logits).detach()
        v_weight = torch.where(q_mean >= v_mean, self.expectile_v, 1. - self.expectile_v) * 2.
        v_loss = (self.hl_gauss(v_logits, q_mean, reduction = 'none') * v_weight).mean()

        # 2. uncertainty-normalized rank advantage quantiles + CFG flow matching

        with torch.no_grad():
            v_var = reduce(v_logits.softmax(dim = -1) * (self.hl_gauss.centers - pad_right_ndim(v_mean, 1)).square(), 'b k -> b', 'sum')
            advantage = (q_mean - v_mean) / v_var.clamp(min = 1e-6).sqrt()
            quantiles = (advantage.argsort().argsort().float() + 0.5) / advantage.shape[0]

        q_in = rearrange(torch.where(torch.rand_like(quantiles) < self.cond_drop_prob, -1., quantiles), 'b -> b 1 1')

        self.opt.zero_grad()
        (q_loss + v_loss).backward()
        nn.utils.clip_grad_norm_(self.critic_params, 1.0)
        nn.utils.clip_grad_norm_(self.trunk_params, 1.0)

        flow_loss = self.model(ModalityBatch([('state', s_in, 0.), ('adv', q_in, 0.), ('action', a_in)]))
        flow_loss.backward()
        nn.utils.clip_grad_norm_(self.actor_params, 1.0)
        nn.utils.clip_grad_norm_(self.trunk_params, 1.0)
        self.opt.step()

        return float(flow_loss.detach()), float(q_loss.detach()), float(v_loss.detach())

    def sample(
        self,
        state: Tensor | np.ndarray,
        quantile: float | None = 0.95,
        cfg_scale: float = 2.5,
        qgf_scale: float = 0.0,
    ) -> Tensor:
        state = cast_tensor(state, dtype = torch.float32, device = self.device)
        states_flat, unpack = pack_with_inverse(state, '* d')
        states = rearrange(states_flat, 'b d -> b 1 d')
        batch = states.shape[0]

        use_cfg = exists(quantile) and cfg_scale != 1.0
        q_cond = torch.full((batch, 1, 1), -1.0 if not exists(quantile) else float(quantile), device = self.device)
        q_null = torch.full_like(q_cond, -1.0)

        net = self.ema.ema_model
        state_ctx = net.prefill_many(ModalityBatch([('state', states)]).unbind())

        def qgf_guide(x: Tensor, v: Tensor, t: Tensor, *, batch_indices: tuple[int, ...]) -> Tensor:
            clean_a = (x + (1. - t) * v).detach().requires_grad_(True)
            ctx_sub = [state_ctx[i] for i in batch_indices] if len(batch_indices) != batch else state_ctx
            q_logits = rearrange(stack(net.forward_learned_tokens(ModalityBatch([('q_action', clean_a), 'q']), prefilled = ctx_sub)['q']), 'b 1 1 k -> b k')
            return v + qgf_scale * torch_grad(self.hl_gauss(q_logits).sum(), clean_a)[0]

        with frozen(self.ema, eval = True) if qgf_scale > 0. else nullcontext():
            sampled = net.sample_many(
                ModalityBatch([('adv', q_cond)]).unbind(),
                prefilled = state_ctx,
                max_length = 0,
                force_modality_at_start = ('action', (1,)),
                modality_steps = self.flow_steps + 1,
                cfg_scale = cfg_scale if use_cfg else 1.0,
                uncond_prompts = ModalityBatch([('adv', q_null)]).unbind() if use_cfg else None,
                velocity_guide_fn = qgf_guide if qgf_scale > 0. else None,
                return_without_prompt = True,
                return_unprocessed_modalities = True,
                show_pbar = False,
            )

        chunks = rearrange(clamp(stack([out.only('action') for out in sampled]), -1., 1.), 'b 1 (c a) -> b c a', c = self.chunk_size)
        return unpack(chunks, '* c a')

# evaluation & video recording

def evaluate(agent: TransfusionAdvAgent, env_name: str, num_episodes: int = 20, eval_seed: int = 1_000, **sample_kwargs) -> tuple[float, float, float, int]:
    envs = gym.vector.SyncVectorEnv([partial(gym.make, env_name, continuous = True, max_episode_steps = 1_000) for _ in range(num_episodes)])
    states, _ = envs.reset(seed = [eval_seed + i for i in range(num_episodes)])
    returns, active = np.zeros(num_episodes), np.ones(num_episodes, bool)

    for step in range(1_000):
        if not active.any():
            break
        if divisible_by(step, agent.chunk_size):
            chunks = agent.sample(states, **sample_kwargs).cpu().numpy()
        states, rewards, term, trunc, _ = envs.step(chunks[:, step % agent.chunk_size])
        returns += rewards * active
        active &= ~(term | trunc)

    envs.close()
    return float(returns.mean()), float(returns.std()), float(returns.max()), eval_seed + int(np.argmax(returns))

def record_episode(agent: TransfusionAdvAgent, env_name: str, video_folder: str, eval_seed: int, **sample_kwargs) -> tuple[float, int]:
    env = gym.wrappers.RecordVideo(
        gym.make(env_name, continuous = True, render_mode = 'rgb_array', max_episode_steps = 1_000),
        video_folder = video_folder,
        name_prefix = 'best',
        episode_trigger = lambda _: True,
        disable_logger = True,
    )
    state, _ = env.reset(seed = eval_seed)
    total_reward, steps = 0.0, 0

    for step in range(1_000):
        if divisible_by(step, agent.chunk_size):
            chunk = agent.sample(state, **sample_kwargs).cpu().numpy()
        state, reward, term, trunc, _ = env.step(chunk[step % agent.chunk_size])
        total_reward += float(reward)
        steps += 1
        if term or trunc:
            break

    env.close()
    return total_reward, steps

# main

def main(
    env_name: str = 'LunarLander-v3',
    total_steps: int = 80_000,
    warmup_steps: int = 5_000,
    num_envs: int = 8,
    buffer_size: int = 35_000,
    chunk_size: int = 2,
    n_step: int = 6,
    batch_size: int = 192,
    update_every: int = 1_000,
    updates_per_train: int = 150,
    dim: int = 128,
    depth: int = 3,
    heads: int = 4,
    quantile: float = 0.95,
    cfg_scale: float = 2.5,
    qgf_scale: float = 0.03,
    eval_every: int = 10_000,
    eval_episodes: int = 20,
    render: bool = True,
    video_folder: str = './lunar-transfusion-recording',
    attn_backend: str = 'default',
    seed: int = 42,
):
    logger.disable('transfusion_pytorch')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    if render:
        rmtree(video_folder, ignore_errors = True)

    envs = gym.vector.SyncVectorEnv([partial(gym.make, env_name, continuous = True, max_episode_steps = 500) for _ in range(num_envs)])
    state_dim, action_dim = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]

    agent = TransfusionAdvAgent(
        state_dim, action_dim,
        chunk_size = chunk_size, n_step = n_step,
        dim = dim, depth = depth, heads = heads,
        attn_backend = attn_backend, device = dev,
    )
    print(f'[agent] device={dev} experts={agent.model.expert_keys} params={sum(p.numel() for p in agent.parameters()) / 1e6:.2f}M', flush = True)

    buffer = StreamReplayBuffer(
        num_streams = num_envs,
        capacity = max(buffer_size // num_envs, 1),
        fields = dict(state = ('float', state_dim), action = ('float', action_dim), reward = 'float', next_state = ('float', state_dim), done = 'float'),
    )

    states, _ = envs.reset(seed = [seed + i for i in range(num_envs)])
    needs_reset = np.zeros(num_envs, bool)
    chunk_buf = np.zeros((num_envs, chunk_size, action_dim), np.float32)
    chunk_idx = np.full(num_envs, chunk_size, int)

    noise_scales = np.full((num_envs, 1), 0.08, np.float32)
    for off, mult in ((1, 2.0), (2, 2.5)):
        if off <= num_envs:
            noise_scales[-off] = 0.08 * mult

    explore_quantile = random.uniform(0.1, 1.0)
    steps, next_train, next_eval = 0, warmup_steps, eval_every
    best, best_seed, best_state, best_kw = -float('inf'), 1_000, None, {}
    last_losses = (0., 0., 0.)

    pbar = tqdm(total = total_steps, desc = 'steps')

    while steps < total_steps:
        if steps < warmup_steps:
            actions = envs.action_space.sample()
        else:
            replan = np.where((chunk_idx >= chunk_size) & ~needs_reset)[0]
            if len(replan) > 0:
                chunks = agent.sample(states[replan], quantile = quantile, cfg_scale = cfg_scale)
                if num_envs >= 2 and replan[-1] == num_envs - 1:
                    chunks[-1] = agent.sample(states[-1], quantile = explore_quantile, cfg_scale = 1.0)
                chunk_buf[replan] = chunks.cpu().numpy()
                chunk_idx[replan] = 0

            actions = clamp(chunk_buf[np.arange(num_envs), np.minimum(chunk_idx, chunk_size - 1)] + np.random.randn(num_envs, action_dim).astype(np.float32) * noise_scales, -1., 1.)
            rand_mask = np.random.rand(num_envs) < 0.02
            if rand_mask.any():
                actions[rand_mask] = np.random.uniform(-1., 1., size = (rand_mask.sum(), action_dim))
            chunk_idx += 1

        next_states, rewards, term, trunc, _ = envs.step(actions)
        done, active = term | trunc, ~needs_reset

        if active.any():
            buffer.store_steps(
                active, end_episodes = done[active],
                state = states[active], action = actions[active],
                reward = rewards[active].astype(np.float32),
                next_state = next_states[active], done = term[active].astype(np.float32),
            )
            n_added = int(active.sum())
            steps += n_added
            pbar.update(n_added)

        ended = active & done
        needs_reset = ended
        chunk_idx[ended | ~active] = chunk_size
        if num_envs >= 2 and ended[-1]:
            explore_quantile = random.uniform(0.1, 1.0)
        states = next_states

        if steps >= next_train and len(buffer) >= batch_size:
            next_train += update_every
            for _ in range(updates_per_train):
                batch = buffer.sample(
                    batch_size, horizon = agent.horizon, strict_horizon = False,
                    first_fields = ('state',), fields = ('action', 'reward'), last_fields = ('next_state', 'done'),
                    to_named_tuple = True, device = dev,
                )
                last_losses = agent.learn(batch)

        if steps >= next_eval:
            eval_step = next_eval
            next_eval += eval_every

            cfg_mean, cfg_std, cfg_max, cfg_top = evaluate(agent, env_name, eval_episodes, quantile = quantile, cfg_scale = cfg_scale)
            qgf_mean, qgf_std, qgf_max, qgf_top = evaluate(agent, env_name, eval_episodes, quantile = quantile, cfg_scale = 2.0, qgf_scale = qgf_scale)

            score, top_seed, best_sample_kw = (qgf_mean, qgf_top, dict(quantile = quantile, cfg_scale = 2.0, qgf_scale = qgf_scale)) if qgf_mean >= cfg_mean else (cfg_mean, cfg_top, dict(quantile = quantile, cfg_scale = cfg_scale))
            if score >= best:
                best, best_seed, best_state, best_kw = score, top_seed, copy.deepcopy(agent.ema.state_dict()), best_sample_kw

            print(format_table(
                step = eval_step, flow = last_losses[0], q = last_losses[1], v = last_losses[2],
                cfg = f'{cfg_mean:6.1f} ± {cfg_std:5.1f}',
                qgf = f'{qgf_mean:6.1f} ± {qgf_std:5.1f}',
                max = max(cfg_max, qgf_max), best = best,
                formatters = dict(flow = '.3f', q = '.2f', v = '.2f', max = '5.1f', best = '6.1f'),
            ), flush = True)

    pbar.close()
    envs.close()

    if render and exists(best_state):
        agent.ema.load_state_dict(best_state)
        torch.manual_seed(best_seed)
        ret, ep_len = record_episode(agent, env_name, video_folder, best_seed, **best_kw)
        print(f'recorded best trajectory ({video_folder}/best-episode-0.mp4): seed={best_seed}, return={ret:.1f}, length={ep_len}', flush = True)

if __name__ == '__main__':
    fire.Fire(main)
