from __future__ import annotations

import math
from functools import reduce as functools_reduce

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import Module

from torch_einops_utils.shape import exists, default

# helpers

def welford_combine(count, mean, m2, other_count, other_mean, other_m2):
    new_count = count + other_count
    safe_count = new_count.clamp_min(1.)
    delta = other_mean - mean
    frac = other_count / safe_count

    new_mean = mean + delta * frac
    new_m2 = m2 + other_m2 + delta.square() * (count * frac)

    return new_count, new_mean, new_m2

def is_distributed():
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

# running standardization with welford
#
# stats shape follows `dim`
#   images  (b c ...) -> per-channel stats, dim = 1
#   vectors (b d)     -> per-feature stats, dim = 1
#   dim = None        -> a single global mean / variance

class WelfordNormalizer(Module):
    def __init__(
        self,
        data_shape: tuple[int, ...] | None = None,
        dim: int | None = 1,
        eps: float = 1e-5,
        scale: float = 1.,
        min_std: float = 0.,
        dtype: torch.dtype = torch.float32
    ):
        super().__init__()
        assert scale > 0., '`scale` must be positive'
        assert min_std >= 0., '`min_std` must be non-negative'
        self.dim = dim
        self.eps = eps
        self.scale = scale
        self.min_std = min_std
        self.stats_dtype = dtype
        self.frozen = False
        self._frozen_stats_cache = None

        # identity until the first update

        self.register_buffer('mean', torch.zeros(1, dtype = dtype))
        self.register_buffer('m2', torch.zeros(1, dtype = dtype))
        self.register_buffer('count', torch.zeros((), dtype = dtype))

        if exists(data_shape):
            self._init_stats((1, *tuple(data_shape)))

    # stats shape

    def _resolve_dim(self, ndim):
        if not exists(self.dim):
            return None

        dim = self.dim + ndim if self.dim < 0 else self.dim
        assert 0 <= dim < ndim, f'dim {self.dim} is out of range for {ndim} dims'
        return dim

    def _stats_shape(self, shape):
        dim = self._resolve_dim(len(shape))

        if not exists(dim):
            return (1,) * len(shape)

        return tuple(size if i == dim else 1 for i, size in enumerate(shape))

    @torch.no_grad()
    def _zero_stats(self, target_shape: tuple[int, ...]):
        self.mean = self.mean.new_zeros(target_shape)
        self.m2 = torch.zeros_like(self.mean)
        self.count = self.mean.new_zeros(())
        self._frozen_stats_cache = None
        return self

    @torch.no_grad()
    def _init_stats(self, shape):
        return self._zero_stats(self._stats_shape(shape))

    @torch.no_grad()
    def ensure_channel_stats(self, num_channels: int):
        if self.count.item() == 0. and self.mean.shape == (1,):
            self._zero_stats((1, num_channels) if exists(self.dim) else (1, 1))
        return self

    @torch.no_grad()
    def copy_stats_from(self, other: WelfordNormalizer):
        for name, s_buf in other.named_buffers():
            t_buf = getattr(self, name)
            if t_buf.shape != s_buf.shape:
                setattr(self, name, s_buf.detach().clone().to(device = t_buf.device, dtype = t_buf.dtype))
            else:
                t_buf.copy_(s_buf)
        self._frozen_stats_cache = None
        return self

    @torch.no_grad()
    def reset(self):
        self.mean.zero_()
        self.m2.zero_()
        self.count.zero_()
        self._frozen_stats_cache = None
        return self

    # freeze helpers

    def freeze(self):
        self.frozen = True
        self._frozen_stats_cache = None
        return self

    def unfreeze(self):
        self.frozen = False
        self._frozen_stats_cache = None
        return self

    def _apply(self, fn, recurse = True):
        # keep running moments in `stats_dtype` (prevent .half() / .bfloat16() from overflowing count/m2 to inf/nan)
        low_prec = (torch.float16, torch.bfloat16)
        orig = {name: self._buffers.get(name) for name in ('mean', 'm2', 'count')} if self.stats_dtype not in low_prec else {}
        super()._apply(fn, recurse = recurse)
        for name, prev in orig.items():
            buf = self._buffers.get(name)
            if exists(prev) and exists(buf) and buf.dtype in low_prec:
                self._buffers[name] = prev.to(device = buf.device, dtype = self.stats_dtype)
        self._frozen_stats_cache = None
        return self

    # welford update

    def _work_dtype(self, data_dtype: torch.dtype) -> torch.dtype:
        dt = torch.float32 if data_dtype in (torch.float16, torch.bfloat16) else data_dtype
        return torch.promote_types(dt, self.stats_dtype)

    def _resolve_target(
        self,
        shape: tuple[int, ...],
        channel_dim: int | None,
        stats_shape: tuple[int, ...] | None
    ) -> tuple[int | None, tuple[int, ...]]:
        if not exists(channel_dim):
            return self._resolve_dim(len(shape)), default(stats_shape, self._stats_shape(shape))

        r_dim = channel_dim % len(shape) if exists(self.dim) else None
        if exists(stats_shape):
            return r_dim, stats_shape

        num_stats = shape[r_dim] if exists(r_dim) else 1
        if self.mean.numel() == num_stats and (self.mean.ndim > 1 or not exists(r_dim) or num_stats == 1):
            return r_dim, tuple(self.mean.shape)

        return r_dim, (1, num_stats)

    @staticmethod
    def _batch_moments(data: Tensor, resolved_dim: int | None, target_shape: tuple[int, ...], work_dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor]:
        if data.dtype != work_dtype:
            data = data.to(work_dtype)

        reduce_dims = tuple(i for i in range(data.ndim) if i != resolved_dim)
        if reduce_dims:
            batch_var, batch_mean = torch.var_mean(data, dim = reduce_dims, correction = 0, keepdim = True)
            n_per_stat = data.numel() // batch_mean.numel()
            batch_m2 = batch_var * n_per_stat
        else:
            batch_mean, batch_m2, n_per_stat = data, torch.zeros_like(data), 1

        batch_count = torch.full((), float(n_per_stat), device = data.device, dtype = work_dtype)
        return batch_count, batch_mean.reshape(target_shape), batch_m2.reshape(target_shape)

    @torch.no_grad()
    def _merge_batch_moments(self, batch_count: Tensor, batch_mean: Tensor, batch_m2: Tensor, target_shape: tuple[int, ...], device):
        work_dtype = batch_count.dtype

        if self.mean.shape != target_shape:
            if self.mean.numel() == math.prod(target_shape):
                self.mean = self.mean.reshape(target_shape)
                self.m2 = self.m2.reshape(target_shape)
            else:
                self._zero_stats(target_shape)

        # combine local batch moments across ranks in a rank-invariant dtype

        if is_distributed():
            num_stats = batch_mean.numel()
            gather_dtype = self._work_dtype(self.stats_dtype)
            local_stats = torch.cat((batch_count.reshape(1), batch_mean.reshape(-1), batch_m2.reshape(-1))).to(gather_dtype)

            if dist.get_backend() == 'nccl' and not local_stats.is_cuda:
                local_stats = local_stats.cuda()

            gathered = [torch.empty_like(local_stats) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, local_stats)

            total_count = batch_count.new_zeros(())
            total_mean = torch.zeros_like(batch_mean)
            total_m2 = torch.zeros_like(batch_m2)

            for stats in gathered:
                other_count = stats[0].to(device = device, dtype = work_dtype)
                other_mean = stats[1:1 + num_stats].reshape_as(batch_mean).to(device = device, dtype = work_dtype)
                other_m2 = stats[1 + num_stats:].reshape_as(batch_m2).to(device = device, dtype = work_dtype)

                total_count, total_mean, total_m2 = welford_combine(
                    total_count, total_mean, total_m2,
                    other_count, other_mean, other_m2
                )

            batch_count, batch_mean, batch_m2 = total_count, total_mean, total_m2

        # merge into running stats

        count = self.count.to(device = device, dtype = work_dtype)
        mean = self.mean.to(device = device, dtype = work_dtype)
        m2 = self.m2.to(device = device, dtype = work_dtype)

        count, mean, m2 = welford_combine(count, mean, m2, batch_count, batch_mean, batch_m2)

        self.count = count.to(self.stats_dtype)
        self.mean = mean.to(self.stats_dtype)
        self.m2 = m2.to(self.stats_dtype)
        self._frozen_stats_cache = None
        return self

    @torch.no_grad()
    def update(self, data: Tensor, *, channel_dim: int | None = None, stats_shape: tuple[int, ...] | None = None):
        return self.update_many((data,), channel_dim, stats_shape = stats_shape)

    @torch.no_grad()
    def update_many(
        self,
        tensors: list[Tensor] | tuple[Tensor, ...],
        channel_dims: int | list[int] | tuple[int, ...] | None = None,
        *,
        stats_shape: tuple[int, ...] | None = None,
        device = None
    ):
        if self.frozen:
            return self

        c_dims = (channel_dims,) * len(tensors) if (not exists(channel_dims) or isinstance(channel_dims, int)) else channel_dims
        assert len(c_dims) == len(tensors), f'expected {len(tensors)} channel_dims, got {len(c_dims)}'
        non_empty = [(t, cd) for t, cd in zip(tensors, c_dims) if t.numel() > 0]

        if not non_empty:
            if not is_distributed():
                return self
            dev = default(device, tensors[0].device if tensors else self.mean.device)
            work_dtype = self._work_dtype(tensors[0].dtype if tensors else self.stats_dtype)
            target_shape = (
                self._resolve_target(tuple(tensors[0].shape), c_dims[0], stats_shape)[1]
                if tensors else tuple(self.mean.shape)
            )
            zeros = torch.zeros(target_shape, device = dev, dtype = work_dtype)
            return self._merge_batch_moments(torch.zeros((), device = dev, dtype = work_dtype), zeros, zeros, target_shape, dev)

        first, first_cd = non_empty[0]
        dev = default(device, first.device)
        work_dtype = functools_reduce(torch.promote_types, (self._work_dtype(t.dtype) for t, _ in non_empty))
        _, target_shape = self._resolve_target(tuple(first.shape), first_cd, stats_shape)

        total_count = total_mean = total_m2 = None
        for t, cd in non_empty:
            r_dim, _ = self._resolve_target(tuple(t.shape), cd, target_shape)
            c, m, m2 = self._batch_moments(t.to(device = dev, dtype = work_dtype), r_dim, target_shape, work_dtype)
            total_count, total_mean, total_m2 = (
                (c, m, m2) if not exists(total_count) else
                welford_combine(total_count, total_mean, total_m2, c, m, m2)
            )

        return self._merge_batch_moments(total_count, total_mean, total_m2, target_shape, dev)

    # normalization

    @property
    def var(self) -> Tensor:
        return self.m2 / self.count.clamp_min(1.)

    @property
    def std(self) -> Tensor:
        return (self.var + self.eps).sqrt().clamp_min(self.min_std)

    def _stats(self, device, dtype):
        if self.frozen:
            cache_key = (device, dtype, id(self.mean), self.mean._version, id(self.m2), self.m2._version, id(self.count), self.count._version)
            cached = self._frozen_stats_cache
            if exists(cached) and cached[0] == cache_key:
                return cached[1], cached[2]

        # compute variance/std in stats precision before casting to target dtype (prevents fp16 overflow when count > 65504)

        std = self.std
        std = torch.where(self.count > 0, std / self.scale, torch.ones_like(std))

        mean = self.mean.to(device = device, dtype = dtype)
        std = std.to(device = device, dtype = dtype)

        if self.frozen:
            self._frozen_stats_cache = (cache_key, mean, std)

        return mean, std

    def normalize(self, data: Tensor):
        mean, std = self._stats(data.device, data.dtype)
        return (data - mean) / std

    def denormalize(self, data: Tensor):
        mean, std = self._stats(data.device, data.dtype)
        return data * std + mean

    def forward(self, data: Tensor, update: bool | None = None):
        if default(update, self.training):
            self.update(data)

        return self.normalize(data)

# rank-agnostic channel standardization helper for variable-rank modality tensors

def apply_latent_normalizer(
    normalizer: WelfordNormalizer | None,
    x: Tensor,
    channel_first: bool,
    *,
    batched: bool = True,
    update: bool = False,
    denormalize: bool = False
) -> Tensor:
    if not exists(normalizer):
        return x

    c_dim = (1 if (batched and channel_first) else (0 if channel_first else -1)) % x.ndim

    if update and not normalizer.frozen:
        normalizer.update(x, channel_dim = c_dim)

    mean, std = normalizer._stats(x.device, x.dtype)
    assert mean.numel() in (1, x.shape[c_dim]), \
        f'normalizer stat size {mean.numel()} does not match latent channel dim {x.shape[c_dim]}'
    view_shape = tuple(mean.numel() if i == c_dim else 1 for i in range(x.ndim))
    mean, std = mean.reshape(view_shape), std.reshape(view_shape)

    return (x * std + mean) if denormalize else ((x - mean) / std)
