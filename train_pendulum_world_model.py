# interleaved SASASASA Mixture-of-Transformers world model on Pendulum-v1
#
#   [state_0] [action_0] [state_1] [action_1] ... [state_H]
#
# trained purely on exploratory rollouts with dedicated `state` and `action` MoT experts.
# closed-loop control rolls out candidate action plans via `sample_many` + `Generate`
# and filters for the lowest-cost trajectory.

import math
from functools import partial

import fire
import gymnasium as gym
import numpy as np
import torch
from torch import Tensor, cat, nn, stack
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import rearrange, repeat
from ema_pytorch import EMA
from loguru import logger
from tqdm import tqdm
from torch_einops_utils import clamp, temp_eval
from torch_einops_utils.shape import divisible_by, exists

from transfusion_pytorch import Generate, Modality, ModalityBatch, Transfusion

logger.disable('transfusion_pytorch')

MAX_SPEED = 8.0
MAX_TORQUE = 2.0
EPISODE_LEN = 200

# helpers

def mlp(dim_in: int, dim_out: int, dim_hidden: int) -> nn.Module:
    return nn.Sequential(nn.Linear(dim_in, dim_hidden), nn.SiLU(), nn.Linear(dim_hidden, dim_out))

def normalize_state(obs: np.ndarray) -> np.ndarray:
    state = np.asarray(obs, dtype = np.float32).copy()
    state[..., 2] /= MAX_SPEED
    return state

def score_rollouts(cur_state: Tensor, actions: Tensor, pred_states: Tensor) -> Tensor:
    states = cat((rearrange(cur_state, 'b d -> b 1 d'), pred_states), dim = 1)
    cos, sin, vel = states.unbind(dim = -1)
    state_cost = torch.atan2(sin, cos).square() + 0.1 * (vel * MAX_SPEED).square()
    act_cost = 0.001 * (actions[..., 0] * MAX_TORQUE).square()
    return -(state_cost[:, :-1].sum(dim = 1) + act_cost.sum(dim = 1) + 2. * state_cost[:, -1])

# exploratory data & SASASASA batching

def collect_episodes(num_episodes: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    env = gym.make('Pendulum-v1')
    rng = np.random.default_rng(seed)
    states, actions, returns = [], [], []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed = seed + ep)

        if ep % 2 == 0:
            theta = float(rng.uniform(-math.pi, math.pi))
            vel = float(rng.uniform(-MAX_SPEED, MAX_SPEED))
            env.unwrapped.state = np.array([theta, vel], dtype = np.float32)
            obs = np.array([math.cos(theta), math.sin(theta), vel], dtype = np.float32)
            us = rng.uniform(-1., 1., size = EPISODE_LEN)
        else:
            seg = int(rng.integers(2, 12))
            held = np.repeat(rng.uniform(-1., 1., size = math.ceil(EPISODE_LEN / seg)), seg)
            us = np.clip(held[:EPISODE_LEN] + rng.normal(0., 0.12, size = EPISODE_LEN), -1., 1.)

        ep_states, ep_ret = [normalize_state(obs)], 0.0
        for u in us:
            obs, reward, *_ = env.step(np.array([u * MAX_TORQUE], dtype = np.float32))
            ep_states.append(normalize_state(obs))
            ep_ret += float(reward)

        states.append(np.stack(ep_states))
        actions.append(us.astype(np.float32)[:, None])
        returns.append(ep_ret)

    env.close()
    return np.stack(states), np.stack(actions), float(np.mean(returns))

def sample_sasasasa_batch(states: Tensor, actions: Tensor, batch_size: int, window: int) -> ModalityBatch:
    device = states.device
    ep = torch.randint(0, actions.shape[0], (batch_size,), device = device)
    t0 = torch.randint(0, actions.shape[1] - window + 1, (batch_size,), device = device)
    offs = torch.arange(window + 1, device = device)
    s = states[ep[:, None], t0[:, None] + offs[None, :]]
    a = actions[ep[:, None], t0[:, None] + offs[None, :-1]]

    # supervise next states only (initial state and actions have loss_weight = 0.)
    items: list[tuple] = [('state', s[:, 0:1], 0.)]
    for h in range(window):
        items += [('action', a[:, h : h + 1], 0.), ('state', s[:, h + 1 : h + 2])]
    return ModalityBatch(items)

# rollout & candidate action filtering

@torch.no_grad()
def imagine(model: Transfusion, ctxs: list, actions: Tensor, flow_steps: int = 1) -> Tensor:
    gen = Generate('state', shape = (1,), steps = flow_steps + 1)
    prompt = [x for h in range(actions.shape[1]) for x in (('action', actions[:, h : h + 1]), gen)]

    samples = model.sample_many(
        ModalityBatch(prompt), prefilled = ctxs, cfg_scale = 1.,
        init_modality_noise = torch.zeros((1, 3), device = actions.device),
        return_only_generated = True, return_unprocessed_modalities = True, show_pbar = False,
    )
    return rearrange(stack([s.stack('state') for s in samples]), 'b h 1 d -> b h d')

def propose_candidates(
    num_envs: int, num_cands: int, horizon: int,
    prev_plan: Tensor | None, shift: int, device: torch.device,
) -> Tensor:
    parts = []
    n_warm = (num_cands // 3) if (exists(prev_plan) and horizon > shift) else 0
    n_chunk = num_cands - n_warm

    if n_warm > 0:
        tail = repeat(prev_plan[:, -1:], 'e 1 a -> e s a', s = shift)
        base = rearrange(cat((prev_plan[:, shift:], tail), dim = 1), 'e h a -> e 1 h a')
        parts.append(base)
        if n_warm > 1:
            scales = torch.linspace(0.08, 0.45, n_warm - 1, device = device)
            noise = torch.randn((num_envs, n_warm - 1, horizon, 1), device = device)
            parts.append(clamp(base + noise * rearrange(scales, 'k -> 1 k 1 1'), -1., 1.))

    seg = max(1, min(4, math.ceil(horizon / 3)))
    vals = torch.rand((num_envs, n_chunk, math.ceil(horizon / seg), 1), device = device) * 2. - 1.
    vals[:, : n_chunk // 3].sign_()
    chunks = repeat(vals, 'e k m a -> e k (m s) a', s = seg)[:, :, :horizon]
    parts.append(clamp(chunks + torch.randn_like(chunks) * 0.12, -1., 1.))
    return cat(parts, dim = 1)

@torch.no_grad()
def plan_actions(
    model: Transfusion, cur_state: Tensor, horizon: int = 15,
    num_cands: int = 64, prev_plan: Tensor | None = None, shift: int = 2,
) -> Tensor:
    device, num_envs = cur_state.device, cur_state.shape[0]
    state_in = ModalityBatch([('state', rearrange(cur_state, 'e d -> e 1 d'))])
    ctxs = [c for c in model.prefill_many(state_in) for _ in range(num_cands)]

    cands = propose_candidates(num_envs, num_cands, horizon, prev_plan, shift, device)
    flat_a = rearrange(cands, 'e k h a -> (e k) h a')
    pred_s = imagine(model, ctxs, flat_a)

    cur_rep = repeat(cur_state, 'e d -> (e k) d', k = num_cands)
    scores = rearrange(score_rollouts(cur_rep, flat_a, pred_s), '(e k) -> e k', e = num_envs)
    return cands[torch.arange(num_envs, device = device), scores.argmax(dim = 1)]

# evaluation

@torch.no_grad()
def evaluate(
    model: Transfusion | None, device: torch.device, num_episodes: int = 12,
    horizon: int = 15, num_cands: int = 64, replan_every: int = 2, seed: int = 1_000,
) -> tuple[float, float, float]:
    envs = gym.vector.SyncVectorEnv([partial(gym.make, 'Pendulum-v1') for _ in range(num_episodes)])
    obs, _ = envs.reset(seed = [seed + i for i in range(num_episodes)])
    rng = np.random.default_rng(seed)
    returns, upright, plan = np.zeros(num_episodes), np.zeros(num_episodes), None

    with temp_eval(model) if exists(model) else torch.no_grad():
        for step in range(EPISODE_LEN):
            if not exists(model):
                act = rng.uniform(-MAX_TORQUE, MAX_TORQUE, (num_episodes, 1)).astype(np.float32)
            else:
                if divisible_by(step, replan_every):
                    cur_s = torch.from_numpy(normalize_state(obs)).to(device)
                    plan = plan_actions(model, cur_s, horizon, num_cands, plan, replan_every)
                act = plan[:, step % replan_every].cpu().numpy() * MAX_TORQUE

            obs, reward, *_ = envs.step(act)
            returns += reward
            upright += np.abs(np.arctan2(obs[:, 1], obs[:, 0])) < 0.3

    envs.close()
    return float(returns.mean()), float(returns.std()), float(upright.mean())

# training

def train(
    train_episodes: int = 400, train_steps: int = 600, batch_size: int = 64,
    window: int = 16, dim: int = 96, depth: int = 3, heads: int = 4,
    lr: float = 2e-3, eval_episodes: int = 12, horizon: int = 15,
    num_candidates: int = 64, seed: int = 42,
):
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    )

    train_s, train_a, data_ret = collect_episodes(train_episodes, seed = seed)
    train_s, train_a = torch.from_numpy(train_s).to(device), torch.from_numpy(train_a).to(device)

    model = Transfusion(
        num_text_tokens = 2, text_loss_weight = 0., block_causal = True, prob_uncond = 0.,
        odeint_kwargs = dict(method = 'euler'),
        modalities = dict(
            state = Modality(
                dim_latent = 3, default_shape = (1,), expert = 'state',
                pre_post_enc_dec = (mlp(3, dim, dim), mlp(dim, 3, dim)),
            ),
            action = Modality(
                dim_latent = 1, default_shape = (1,), expert = 'action',
                pre_post_enc_dec = (mlp(1, dim, dim), nn.Linear(dim, 1, bias = False)),
            ),
        ),
        transformer = dict(
            dim = dim, depth = depth, heads = heads, dim_head = dim // heads,
            ff_expansion_factor = 3, ff_swiglu = True, attn_kwargs = dict(gate_values = False),
        ),
    ).to(device)

    ema = EMA(model, beta = 0.985, include_online_model = False, update_every = 4, update_after_step = 40)
    opt = AdamW(model.parameters(), lr = lr, weight_decay = 1e-4)
    sched = CosineAnnealingLR(opt, T_max = train_steps, eta_min = 1e-4)
    ema.add_to_optimizer_post_step_hook(opt)

    eval_fn = partial(evaluate, device = device, num_episodes = eval_episodes, num_cands = num_candidates)
    rand, untrained = eval_fn(None), eval_fn(model, horizon = horizon)

    for _ in tqdm(range(train_steps), desc = 'train SASASASA'):
        model.train()
        opt.zero_grad()
        loss = model(sample_sasasasa_batch(train_s, train_a, batch_size, window))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        sched.step()

    rows = [
        ('random policy',               rand),
        (f'untrained WM (H={horizon})', untrained),
        ('trained WM greedy (H=1)',     eval_fn(ema.ema_model, horizon = 1, replan_every = 1)),
        (f'trained WM (H={horizon})',   eval_fn(ema.ema_model, horizon = horizon)),
    ]
    print(f'\nPendulum-v1 ({eval_episodes} held-out seeds | data return {data_ret:.1f}):')
    for label, (mean, std, upright) in rows:
        print(f'  {label:24s} {mean:7.1f} ± {std:5.1f} | upright {upright:5.1f}/{EPISODE_LEN}')

if __name__ == '__main__':
    fire.Fire(train)
