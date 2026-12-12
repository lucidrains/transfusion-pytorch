# multi-discrete toy task on a 4x4 RGB reach-and-grasp workspace
#
# trains a single Transfusion model combining language with two named causal discrete modalities,
# each with its own custom continuous <-> discrete encoder / decoder:
#
#   - language (`text`, default):  2-token command ("goto red" | "goto blue")
#   - `vision`  (shaped 2d):       4x4 patch grid <-> noisy (3, 8, 8) RGB image
#   - `actions` (variable-length): 1d action tokens <-> noisy (t, 2) continuous velocities
#
# sequence layout (prompt items weighted 0. so loss is only on predicted actions + next frame):
#
#   [cmd] [vision: obs_rgb]  ->  [actions: (dr, dc) trajectory] [vision: next_rgb] [eos]
#
# split across all 6,720 distinct (agent, red, blue, command) scenes into 6,520 train and
# 200 completely unseen held-out test scenes. evaluated closed-loop by executing the decoded
# continuous velocities in the 2d simulator and comparing the predicted next RGB frame to ground truth.

import argparse
import random

import torch
from torch import tensor
from torch.nn import Module
from torch.utils.data import Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import rearrange, repeat
from loguru import logger

from transfusion_pytorch import Transfusion, Modality

logger.disable('transfusion_pytorch')

# constants

GRID_SIZE = 4
PATCH_SIZE = 2

GOTO_ID, RED_ID, BLUE_ID = 0, 1, 2
NUM_TEXT_TOKENS = 3

# 6 RGB patch prototypes: empty, agent, red object, blue object, agent-on-red, agent-on-blue

PALETTE = tensor([
    [0.05, 0.05, 0.05],
    [0.10, 0.90, 0.10],
    [0.95, 0.15, 0.15],
    [0.15, 0.25, 0.95],
    [0.95, 0.95, 0.15],
    [0.15, 0.95, 0.95],
])

# 5 continuous 2d velocity primitives: UP, DOWN, LEFT, RIGHT, GRASP

ACTION_VECS = tensor([
    [-1.0,  0.0],
    [ 1.0,  0.0],
    [ 0.0, -1.0],
    [ 0.0,  1.0],
    [ 0.0,  0.0],
])
ACTION_NAMES = ('UP', 'DOWN', 'LEFT', 'RIGHT', 'GRASP')
CELL_SYMS = ('.', 'A', 'R', 'B', '*', '#')

# helpers

def exists(v):
    return v is not None

def divisible_by(num, den):
    return (num % den) == 0

def cycle(dl):
    while True:
        yield from dl

def fmt_grid(grid):
    return [' '.join(CELL_SYMS[v] for v in row) for row in grid.tolist()]

# custom discrete encoders and decoders

class RGBPatchEncoder(Module):
    def __init__(self, palette):
        super().__init__()
        self.register_buffer('palette', palette)

    def forward(self, img):
        patches = rearrange(img, 'b c (h p1) (w p2) -> b h w (p1 p2) c', p1 = PATCH_SIZE, p2 = PATCH_SIZE).mean(dim = -2)
        dists = torch.cdist(rearrange(patches, 'b h w c -> (b h w) c'), self.palette)
        return rearrange(dists.argmin(dim = -1), '(b h w) -> b h w', b = img.shape[0], h = GRID_SIZE, w = GRID_SIZE)

class RGBPatchDecoder(Module):
    def __init__(self, palette):
        super().__init__()
        self.register_buffer('palette', palette)

    def forward(self, ids):
        return repeat(self.palette[ids], 'b h w c -> b c (h p1) (w p2)', p1 = PATCH_SIZE, p2 = PATCH_SIZE)

class VelocityActionEncoder(Module):
    def __init__(self, action_vecs):
        super().__init__()
        self.register_buffer('action_vecs', action_vecs)

    def forward(self, vels):
        dists = torch.cdist(rearrange(vels, 'b t d -> (b t) d'), self.action_vecs)
        return rearrange(dists.argmin(dim = -1), '(b t) -> b t', b = vels.shape[0])

class VelocityActionDecoder(Module):
    def __init__(self, action_vecs):
        super().__init__()
        self.register_buffer('action_vecs', action_vecs)

    def forward(self, ids):
        return self.action_vecs[ids]

# environment & dataset

cpu_vis_enc = RGBPatchEncoder(PALETTE)
cpu_vis_dec = RGBPatchDecoder(PALETTE)
cpu_act_enc = VelocityActionEncoder(ACTION_VECS)

def render_scene(agent, red_obj, blue_obj, noise_std = 0.05):
    grid = torch.zeros((GRID_SIZE, GRID_SIZE), dtype = torch.long)
    grid[red_obj] = 2
    grid[blue_obj] = 3
    grid[agent] = 4 if agent == red_obj else (5 if agent == blue_obj else 1)

    img = cpu_vis_dec(grid.unsqueeze(0))[0]
    if noise_std > 0.:
        img = (img + torch.randn_like(img) * noise_std).clamp(0., 1.)

    return img, grid

def build_episode(scene, noisy = True):
    agent, red_obj, blue_obj, goal_color = scene
    target = red_obj if goal_color == 0 else blue_obj

    acts = []
    r, c = agent
    tr, tc = target

    while r != tr:
        acts.append(1 if tr > r else 0)
        r += 1 if tr > r else -1
    while c != tc:
        acts.append(3 if tc > c else 2)
        c += 1 if tc > c else -1
    acts.append(4)

    act_ids = tensor(acts, dtype = torch.long)
    vel_seq = ACTION_VECS[act_ids]
    if noisy:
        vel_seq = vel_seq + torch.randn_like(vel_seq) * 0.08

    obs_img, obs_grid = render_scene(agent, red_obj, blue_obj, noise_std = 0.05 if noisy else 0.)
    next_img, next_grid = render_scene(target, red_obj, blue_obj, noise_std = 0.)

    cmd = tensor([GOTO_ID, RED_ID if goal_color == 0 else BLUE_ID], dtype = torch.long)
    return cmd, obs_img, vel_seq, next_img, obs_grid, act_ids, next_grid

def build_train_test_splits(num_eval, seed = 42):
    cells = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)]
    scenes = [
        (a, r_obj, b_obj, goal_color)
        for a in cells
        for r_obj in cells if r_obj != a
        for b_obj in cells if b_obj != a and b_obj != r_obj
        for goal_color in (0, 1)
    ]

    random.Random(seed).shuffle(scenes)
    return scenes[num_eval:], scenes[:num_eval]

class ReachAndGraspDataset(Dataset):
    def __init__(self, scenes, num_items = 200_000):
        self.scenes = scenes
        self.num_items = num_items

    def __len__(self):
        return self.num_items

    def __getitem__(self, idx):
        scene = self.scenes[random.randrange(len(self.scenes))]
        cmd, obs_img, vel_seq, next_img, *_ = build_episode(scene, noisy = True)

        return [
            (cmd, 0.),
            ('vision', obs_img, 0.),
            ('actions', vel_seq),
            ('vision', next_img)
        ]

# main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type = int, default = 1_200)
    parser.add_argument('--eval-every', type = int, default = 300)
    parser.add_argument('--batch-size', type = int, default = 64)
    parser.add_argument('--lr', type = float, default = 2e-3)
    parser.add_argument('--num-eval', type = int, default = 200)
    parser.add_argument('--seed', type = int, default = 42)
    parser.add_argument('--device', type = str, default = None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    device = torch.device(
        args.device or (
            'cuda' if torch.cuda.is_available() else
            'mps'  if torch.backends.mps.is_available() else
            'cpu'
        )
    )

    model = Transfusion(
        num_text_tokens = NUM_TEXT_TOKENS,
        modalities = dict(
            vision = Modality(
                num_tokens = len(PALETTE),
                encoder = RGBPatchEncoder(PALETTE),
                decoder = RGBPatchDecoder(PALETTE),
                default_shape = (GRID_SIZE, GRID_SIZE),
                num_dim = 2
            ),
            actions = Modality(
                num_tokens = len(ACTION_VECS),
                encoder = VelocityActionEncoder(ACTION_VECS),
                decoder = VelocityActionDecoder(ACTION_VECS)
            )
        ),
        prob_uncond = 0.,
        transformer = dict(
            dim = 128,
            depth = 4,
            dim_head = 32,
            heads = 4
        )
    ).to(device)

    ema_model = model.create_ema(update_every = 1)

    train_scenes, test_scenes = build_train_test_splits(args.num_eval, seed = args.seed)
    dataloader = model.create_dataloader(ReachAndGraspDataset(train_scenes), batch_size = args.batch_size, shuffle = True)
    iter_dl = cycle(dataloader)

    trainable_params = list(model.parameters_without_encoder_decoder())
    optimizer = AdamW(trainable_params, lr = args.lr, weight_decay = 1e-2)
    scheduler = CosineAnnealingLR(optimizer, args.steps, eta_min = 1e-4)

    eval_episodes = [(sc, build_episode(sc, noisy = True)) for sc in test_scenes]

    @torch.no_grad()
    def evaluate(step, show_examples = False):
        prompts = [[ep[0], ('vision', ep[1])] for _, ep in eval_episodes]

        rollouts = ema_model.sample_many(
            prompts,
            max_length = 40,
            text_temperature = 0.,
            return_without_prompt = True
        )

        reached = optimal = exact_next = 0
        patch_accs, pixel_mses = [], []

        for (sc, ep), items in zip(eval_episodes, rollouts):
            agent, red_obj, blue_obj, goal_color = sc
            target = red_obj if goal_color == 0 else blue_obj
            _, _, _, gt_next_img, _, gt_act_ids, gt_next_grid = ep

            pred_vels = items[0].tensor.cpu() if (len(items) >= 1 and items[0].modality_type == 'actions') else None
            pred_next_img = items[1].tensor.cpu() if (len(items) >= 2 and items[1].modality_type == 'vision') else None

            if exists(pred_vels):
                r, c = float(agent[0]), float(agent[1])
                for dr, dc in pred_vels.tolist():
                    r = max(0., min(GRID_SIZE - 1., r + dr))
                    c = max(0., min(GRID_SIZE - 1., c + dc))
                ok = (round(r), round(c)) == target
                reached += int(ok)
                optimal += int(ok and len(pred_vels) == len(gt_act_ids))

            if exists(pred_next_img):
                pixel_mses.append(((pred_next_img - gt_next_img) ** 2).mean().item())
                pred_grid = cpu_vis_enc(pred_next_img.unsqueeze(0))[0]
                patch_accs.append((pred_grid == gt_next_grid).float().mean().item())
                exact_next += int(torch.equal(pred_grid, gt_next_grid))

        n = len(eval_episodes)
        mean_patch = 100. * sum(patch_accs) / max(1, len(patch_accs))
        mean_mse = sum(pixel_mses) / len(pixel_mses) if pixel_mses else float('nan')

        print(
            f'\n=== step {step} | held-out ({n} unseen scenes) ===\n'
            f'  closed-loop action reach:   {reached}/{n} ({100. * reached / n:.1f}%) '
            f'| shortest-path optimal: {optimal}/{n} ({100. * optimal / n:.1f}%)\n'
            f'  world-model next RGB exact: {exact_next}/{n} ({100. * exact_next / n:.1f}%) '
            f'| patch acc: {mean_patch:.2f}% | pixel MSE: {mean_mse:.6f}',
            flush = True
        )

        if not show_examples:
            print(flush = True)
            return

        print('\n  unseen test rollouts (A=agent, R=red, B=blue, *=A on R, #=A on B):')
        for idx in range(min(4, n)):
            sc, ep = eval_episodes[idx]
            items = rollouts[idx]
            _, _, _, _, obs_grid, gt_act_ids, gt_next_grid = ep
            goal_str = 'goto red' if sc[3] == 0 else 'goto blue'

            if len(items) < 2 or items[0].modality_type != 'actions' or items[1].modality_type != 'vision':
                continue

            pred_act_ids = cpu_act_enc(items[0].tensor.cpu().unsqueeze(0))[0].tolist()
            pred_grid = cpu_vis_enc(items[1].tensor.cpu().unsqueeze(0))[0]

            print(f'\n  unseen #{idx + 1} | cmd: "{goal_str}"')
            print(f'    pred actions ({len(pred_act_ids)}): {[ACTION_NAMES[i] for i in pred_act_ids]}')
            print(f'    gt   actions ({len(gt_act_ids)}): {[ACTION_NAMES[i] for i in gt_act_ids.tolist()]}')
            print('    obs (4x4)     pred next     gt next')
            for r1, r2, r3 in zip(fmt_grid(obs_grid), fmt_grid(pred_grid), fmt_grid(gt_next_grid)):
                print(f'    {r1}       {r2}       {r3}')

        print(flush = True)

    print(f'training multi-discrete toy task ({len(train_scenes)} train / {len(test_scenes)} unseen test) on {device}...', flush = True)

    for step in range(1, args.steps + 1):
        loss = model(next(iter_dl))
        loss.backward()

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        ema_model.update()

        if divisible_by(step, 100):
            print(f'step {step:4d} | loss {loss.item():.4f}', flush = True)

        if divisible_by(step, args.eval_every):
            evaluate(step, show_examples = (step == args.steps))

if __name__ == '__main__':
    main()
