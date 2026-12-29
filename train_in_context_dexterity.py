# in-context dexterity on a 5-DOF MuJoCo tabletop arm
#
#   [optional text] [video: demo clip(s)] [obs: live frame]  ->  [actions: (32, 5)]
#
# trains end-to-end from raw RGB pixels, evaluates held-out successes and failures
# in MuJoCo, and opens the studio UI automatically.
#
# usage:
#   uv run --extra studio train_in_context_dexterity.py

from __future__ import annotations

import random
import time
from pathlib import Path

import fire
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from transfusion_pytorch import ModalitySample

from examples.dexterity_studio.studio import (
    ACTION_DIM,
    DEFAULT_CHUNK_LEN,
    DEFAULT_NUM_FRAMES,
    DEFAULT_VIDEO_SIZE,
    TASK_NAMES,
    DexterityTransfusionAdapter,
    TabletopArmEnv,
    build_dexterity_transfusion,
    encode_ascii_prompt,
    jpeg_data_uri,
    launch_studio,
    save_frames_as_mp4,
    select_best_device,
)

# constants

TASK_TEXT_HINTS = {
    'pick_red_to_tray':  ('pick red block to tray', 'move red cube into tray', 'red to tray'),
    'pick_blue_to_tray': ('pick blue block to tray', 'move blue cube into tray', 'blue to tray'),
    'stack_red_on_blue': ('stack red on blue', 'place red cube on blue cube', 'stack blocks'),
    'push_green_to_pad': ('push green puck to pad', 'sweep green disk to target', 'push green'),
}

COMPOSITIONAL_PAIRS = (
    ('pick_red_to_tray', 'pick_blue_to_tray'),
    ('pick_blue_to_tray', 'pick_red_to_tray'),
)

DEMO_SPECS = (
    ('01_pick_red_to_tray_robot.mp4',      'pick_red_to_tray',  False, 101, 0,  0),
    ('02_pick_red_to_tray_human_hand.mp4', 'pick_red_to_tray',  True,  102, 0,  0),
    ('03_pick_blue_to_tray_robot.mp4',     'pick_blue_to_tray', False, 103, 0,  0),
    ('04_pick_blue_to_tray_human_hand.mp4','pick_blue_to_tray', True,  104, 0,  0),
    ('05_stack_red_on_blue_robot.mp4',     'stack_red_on_blue', False, 105, 0,  0),
    ('06_stack_red_on_blue_human_hand.mp4','stack_red_on_blue', True,  106, 0,  0),
    ('07_push_green_to_pad_robot.mp4',     'push_green_to_pad', False, 107, 0,  0),
    ('08_push_green_to_pad_human_hand.mp4','push_green_to_pad', True,  108, 0,  0),
    ('09_pick_red_untrimmed_demo.mp4',     'pick_red_to_tray',  False, 109, 14, 10),
)

# helpers

def divisible_by(num, den):
    return (num % den) == 0

def generate_demo_library(demo_dir: Path, seed: int = 100):
    demo_dir.mkdir(parents = True, exist_ok = True)
    env = TabletopArmEnv()

    try:
        for fname, task, human, ep_seed, pad_head, pad_tail in DEMO_SPECS:
            env.set_human_proxy_mode(human)
            env.reset(seed = seed + ep_seed)
            traj = env.build_expert_trajectory(task, num_steps = 36)
            frames = [env.render('overview', 480, 360)] * pad_head
            for act in traj:
                env.step(act)
                frames.append(env.render('overview', 480, 360))
            for _ in range(4 + pad_tail):
                env.step(traj[-1])
                frames.append(env.render('overview', 480, 360))
            save_frames_as_mp4(frames, demo_dir / fname, fps = 16)
            print(f'[demo] {fname} ({len(frames)} frames, human={human})', flush = True)
    finally:
        env.set_human_proxy_mode(False)
        env.close()

def collect_corpus(*, demos_per_task: int, num_scenes: int, seed: int):
    tw, th = DEFAULT_VIDEO_SIZE
    env = TabletopArmEnv()
    demos_by_task = {t: [] for t in TASK_NAMES}
    scenes = []
    t0 = time.perf_counter()

    try:
        for t_idx, task in enumerate(TASK_NAMES):
            for i in range(demos_per_task):
                human = (i % 2 == 1)
                env.set_human_proxy_mode(human)
                env.reset(seed = seed * 100 + t_idx * 1000 + i)
                traj = env.build_expert_trajectory(task, num_steps = 32)
                capture = set(np.linspace(0, len(traj) - 1, 16).round().astype(int).tolist())
                frames = []
                for step_i, act in enumerate(traj):
                    env.step(act)
                    if step_i in capture:
                        frames.append(env.render('overview', tw, th))
                demos_by_task[task].append((np.stack(frames, axis = 0), human))

        env.set_human_proxy_mode(False)
        for s_idx in range(num_scenes):
            preset = 'canonical' if s_idx == 0 else ('swapped' if s_idx == 1 else None)
            env.reset(seed = seed * 500 + s_idx, preset = preset)
            obs = env.render('overview', tw, th)
            trajs = {t: env.build_expert_trajectory(t, num_steps = DEFAULT_CHUNK_LEN) for t in TASK_NAMES}

            comp_trajs = {}
            if s_idx < min(8, num_scenes // 3):
                qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
                for task_a, task_b in COMPOSITIONAL_PAIRS:
                    env.data.qpos[:], env.data.qvel[:] = qpos, qvel
                    env._mujoco.mj_forward(env.model, env.data)
                    traj_a = env.build_expert_trajectory(task_a, num_steps = 16)
                    for act in traj_a:
                        env.step(act)
                    traj_b = env.build_expert_trajectory(task_b, num_steps = 16)
                    comp_trajs[(task_a, task_b)] = np.concatenate([traj_a, traj_b], axis = 0)

            scenes.append(dict(obs = obs, trajs = trajs, comp_trajs = comp_trajs, seed = seed * 500 + s_idx))
    finally:
        env.set_human_proxy_mode(False)
        env.close()

    print(f'[data] {sum(len(v) for v in demos_by_task.values())} demos + {len(scenes)} scenes in {time.perf_counter() - t0:.1f}s', flush = True)
    return demos_by_task, scenes

def augment_video(raw: np.ndarray, rng: random.Random) -> torch.Tensor:
    n = len(raw)
    start = rng.randint(0, max(0, n // 6))
    end = rng.randint(max(start + 4, n - n // 6), n)
    sub = raw[start:end]
    idx = np.linspace(0, len(sub) - 1, DEFAULT_NUM_FRAMES).round().astype(int)
    clip = sub[idx].astype(np.float32) / 127.5 - 1.
    if rng.random() < 0.4:
        clip = np.clip(clip * rng.uniform(0.94, 1.06) + rng.uniform(-0.04, 0.04), -1., 1.)
    vid = rearrange(torch.from_numpy(clip), 't h w c -> t c h w')
    if rng.random() < 0.25:
        _, _, h, w = vid.shape
        ch, cw = int(h * rng.uniform(0.92, 0.99)), int(w * rng.uniform(0.92, 0.99))
        y0, x0 = rng.randint(0, h - ch), rng.randint(0, w - cw)
        vid = F.interpolate(vid[:, :, y0:y0 + ch, x0:x0 + cw], size = (h, w), mode = 'bilinear', align_corners = False)
    return rearrange(vid, 't c h w -> c t h w').contiguous()

def augment_obs(obs: np.ndarray, rng: random.Random) -> torch.Tensor:
    arr = obs.astype(np.float32) / 127.5 - 1.
    if rng.random() < 0.4:
        arr = np.clip(arr * rng.uniform(0.94, 1.06) + rng.uniform(-0.04, 0.04), -1., 1.)
    return rearrange(torch.from_numpy(arr), 'h w c -> c h w').contiguous()

def sample_batch(demos_by_task, scenes, batch_size: int, rng: random.Random) -> list[ModalitySample]:
    comp_scenes = [s for s in scenes if s['comp_trajs']]
    batch = []
    for _ in range(batch_size):
        if comp_scenes and rng.random() < 0.12:
            scene = rng.choice(comp_scenes)
            task_a, task_b = rng.choice(list(scene['comp_trajs']))
            batch.append(
                ModalitySample()
                .add('video', augment_video(rng.choice(demos_by_task[task_a])[0], rng))
                .add('video', augment_video(rng.choice(demos_by_task[task_b])[0], rng))
                .add('obs', augment_obs(scene['obs'], rng))
                .as_context()
                .add('actions', torch.from_numpy(scene['comp_trajs'][(task_a, task_b)]))
            )
            continue

        scene, task = rng.choice(scenes), rng.choice(TASK_NAMES)
        ctx = ModalitySample()
        if rng.random() < 0.2:
            ctx = ctx.add('text', encode_ascii_prompt(rng.choice(TASK_TEXT_HINTS[task])))
        batch.append(
            ctx
            .add('video', augment_video(rng.choice(demos_by_task[task])[0], rng))
            .add('obs', augment_obs(scene['obs'], rng))
            .as_context()
            .add('actions', torch.from_numpy(scene['trajs'][task]))
        )
    return batch

# held-out evaluation

@torch.no_grad()
def evaluate_heldout(adapter: DexterityTransfusionAdapter, eval_demos, eval_scene_seeds: list[int], trials_per_task: int = 4):
    env = TabletopArmEnv()
    tw, th = adapter.video_size
    scores, rollouts = {}, []

    try:
        for task in TASK_NAMES:
            wins, demos = 0, eval_demos[task]
            trials = min(trials_per_task, len(eval_scene_seeds))
            for trial in range(trials):
                raw_demo, human = demos[trial % len(demos)]
                idx = np.linspace(0, len(raw_demo) - 1, DEFAULT_NUM_FRAMES).round().astype(int)
                adapter.prefill([raw_demo[idx]], text_prompt = '', cache_uncond = True)

                env.reset(seed = eval_scene_seeds[trial])
                obs = env.render('overview', tw, th)
                gt = env.build_expert_trajectory(task, num_steps = DEFAULT_CHUNK_LEN)
                res = adapter.sample_actions(obs, chunk_len = DEFAULT_CHUNK_LEN, cfg_scale = 1., modality_steps = 12, seed = trial)

                for act in res['actions']:
                    info = env.step(act)
                for _ in range(4):
                    info = env.step(res['actions'][-1])

                ok = bool(info['task_status'][task])
                wins += int(ok)
                rollouts.append(dict(
                    task = task,
                    human = human,
                    ok = ok,
                    mae_cm = round(float(np.abs(res['actions'][:, :3] - gt[:, :3]).mean() * 100.), 2),
                    task_status = info['task_status'],
                    actions = np.round(res['actions'], 4).astype(float).tolist(),
                    frame = jpeg_data_uri(env.render('overview', 400, 300), quality = 74),
                ))
            scores[task] = wins / max(1, trials)
    finally:
        env.close()

    scores['overall'] = sum(scores[t] for t in TASK_NAMES) / len(TASK_NAMES)
    return scores, rollouts

# train & launch

def train(
    steps: int = 3000,
    batch_size: int = 64,
    lr: float = 3e-3,
    dim: int = 96,
    depth: int = 4,
    heads: int = 4,
    modality_experts = False,
    attn_backend: str = 'default',
    demos_per_task: int = 20,
    num_scenes: int = 500,
    device: str | None = None,
    seed: int = 42,
    checkpoint: str = 'studio_assets/dexterity_transfusion.pt',
    demo_dir: str = 'studio_assets/demos',
    regenerate_demos: bool = False,
    skip_train: bool = False,
    no_ui: bool = False,
    no_browser: bool = False,
    host: str = '127.0.0.1',
    port: int = 8765,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    ckpt_path = Path(checkpoint).expanduser().resolve()
    demo_path = Path(demo_dir).expanduser().resolve()

    if not skip_train:
        dev = select_best_device(device)
        print(f'[train] device={dev} steps={steps} batch_size={batch_size} dim={dim} depth={depth}', flush = True)

        if regenerate_demos or len(list(demo_path.glob('*.mp4'))) < 4:
            generate_demo_library(demo_path, seed = seed)

        demos_by_task, scenes = collect_corpus(demos_per_task = demos_per_task, num_scenes = num_scenes, seed = seed)
        n_eval_demos, n_eval_scenes = max(2, demos_per_task // 5), max(4, num_scenes // 10)
        train_demos = {t: v[:-n_eval_demos] for t, v in demos_by_task.items()}
        eval_demos = {t: v[-n_eval_demos:] for t, v in demos_by_task.items()}
        train_scenes = scenes[:-n_eval_scenes]
        eval_scene_seeds = [s['seed'] for s in scenes[-n_eval_scenes:]]

        model = build_dexterity_transfusion(
            dim = dim, depth = depth, heads = heads, dim_head = dim // heads,
            modality_experts = modality_experts, attn_backend = attn_backend,
        ).to(dev)
        ema = model.create_ema(beta = 0.97, update_after_step = max(1, steps // 3), update_every = 1)
        print(f'[train] experts={model.expert_keys} attn_backend={attn_backend} params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M', flush = True)

        opt = AdamW(model.parameters(), lr = lr, weight_decay = 1e-4)
        sched = CosineAnnealingLR(opt, T_max = steps, eta_min = 1e-4)
        t0, running = time.perf_counter(), 0.

        for step in range(1, steps + 1):
            model.train()
            opt.zero_grad()
            loss = model(sample_batch(train_demos, train_scenes, batch_size, rng))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            sched.step()
            ema.update()
            running += float(loss.item())

            if step == 1 or divisible_by(step, 200):
                avg = running / (1 if step == 1 else 200)
                running = 0.
                print(f'[train] step {step:4d}/{steps} | loss={avg:.4f} | lr={sched.get_last_lr()[0]:.2e} | {time.perf_counter() - t0:.1f}s', flush = True)

        adapter = DexterityTransfusionAdapter(ema.ema_model, device = dev, trained = True)
        scores, rollouts = evaluate_heldout(adapter, eval_demos, eval_scene_seeds, trials_per_task = 4)
        print('[eval] held-out MuJoCo success:', {k: f'{v * 100:.0f}%' for k, v in scores.items()}, flush = True)

        ckpt_path.parent.mkdir(parents = True, exist_ok = True)
        torch.save(dict(
            config = dict(
                dim = dim, depth = depth, heads = heads, dim_head = dim // heads,
                action_dim = ACTION_DIM, default_chunk_len = DEFAULT_CHUNK_LEN,
                default_num_frames = DEFAULT_NUM_FRAMES, video_size = list(DEFAULT_VIDEO_SIZE), action_norm_scale = 2.,
                modality_experts = modality_experts, attn_backend = attn_backend,
            ),
            model_state_dict = model.state_dict(),
            ema_state_dict = ema.ema_model.state_dict(),
            metadata = dict(
                name = 'Transfusion-ICL Tabletop Dexterity',
                tasks = list(TASK_NAMES),
                train_steps = steps,
                eval_success = scores,
                eval_rollouts = rollouts,
            ),
        ), ckpt_path)
        print(f'[train] saved -> {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.2f} MB)', flush = True)

    if not no_ui:
        launch_studio(
            video_dir = demo_path,
            checkpoint_path = ckpt_path,
            device = device,
            host = host,
            port = port,
            open_browser = not no_browser,
        )

if __name__ == '__main__':
    fire.Fire(train)
