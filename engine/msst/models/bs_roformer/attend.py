from functools import wraps
from packaging import version
from collections import namedtuple

import os
import torch
from torch import nn, einsum
import torch.nn.functional as F

from einops import rearrange, reduce

# constants

FlashAttentionConfig = namedtuple('FlashAttentionConfig', ['enable_flash', 'enable_math', 'enable_mem_efficient'])

# helpers

def exists(val):
    return val is not None

def default(v, d):
    return v if exists(v) else d

# Cap single MPS SDPA attention-score buffer to avoid Metal maxBufferLength
# errors (e.g. 5.49 GiB on 8 GB Apple Silicon) and swap thrashing.
_MPS_SDPA_MAX_BYTES = 256 * 1024 * 1024


def mps_safe_sdpa(q, k, v, *, dropout_p = 0., scale = None):
    """Exact SDPA with symmetric head-dim padding & adaptive chunking on MPS.

    PyTorch's MPS SDPA has two pitfalls on Apple Silicon:
    1. When q/k head_dim != v head_dim (e.g. PoPE doubles q/k from 64 to 128
       while v stays 64), MPS SDPA silently corrupts values (max diff > 1.8 vs CPU).
       Zero-padding v to match q/k head_dim and slicing back restores exactness (~5e-7).
    2. Materializing the full [B, H, Q, K] score tensor exceeds Metal's
       maxBufferLength on 8 GB Macs (e.g. 5.49 GiB for PolarFormer).
    """
    if q.device.type != 'mps':
        kwargs = {'dropout_p': dropout_p}
        if scale is not None:
            kwargs['scale'] = scale
        return F.scaled_dot_product_attention(q, k, v, **kwargs)

    b, h, q_len, q_dim = q.shape
    k_len = k.shape[-2]
    v_dim = v.shape[-1]
    pad_v = q_dim - v_dim
    if pad_v > 0:
        v = F.pad(v, (0, pad_v))
    elif pad_v < 0:
        q = F.pad(q, (0, -pad_v))
        k = F.pad(k, (0, -pad_v))

    elem = max(q.element_size(), 2)
    per_batch = h * q_len * k_len * elem
    kwargs = {'dropout_p': dropout_p}
    if scale is not None:
        kwargs['scale'] = scale

    if b * per_batch <= _MPS_SDPA_MAX_BYTES:
        out = F.scaled_dot_product_attention(q, k, v, **kwargs)
        return out[..., :v_dim] if out.shape[-1] != v_dim else out

    out = torch.empty((b, h, q_len, v_dim), device = q.device, dtype = v.dtype)
    b_step = max(1, _MPS_SDPA_MAX_BYTES // max(1, per_batch))
    q_step = q_len if per_batch <= _MPS_SDPA_MAX_BYTES else max(1, _MPS_SDPA_MAX_BYTES // max(1, h * k_len * elem))

    for bi in range(0, b, b_step):
        bj = min(b, bi + b_step)
        kb, vb = k[bi:bj], v[bi:bj]
        if q_step >= q_len:
            res = F.scaled_dot_product_attention(q[bi:bj], kb, vb, **kwargs)
            out[bi:bj] = res[..., :v_dim] if res.shape[-1] != v_dim else res
        else:
            for qi in range(0, q_len, q_step):
                qj = min(q_len, qi + q_step)
                res = F.scaled_dot_product_attention(q[bi:bj, :, qi:qj].contiguous(), kb, vb, **kwargs)
                out[bi:bj, :, qi:qj] = res[..., :v_dim] if res.shape[-1] != v_dim else res
    return out


def mps_safe_pope_attn(q, k, v, *, pos_emb, softmax_scale, flash_attn_fn):
    """Run PoPE attention accurately and within Metal buffer limits on MPS."""
    if q.device.type != 'mps':
        return flash_attn_fn(q, k, v, pos_emb = pos_emb, softmax_scale = softmax_scale)

    from PoPE_pytorch.pope import apply_pope_to_qk

    v_dtype = v.dtype
    q_pope, k_pope = apply_pope_to_qk(pos_emb, q, k, to_magnitude = F.softplus)
    if q_pope.dtype != v.dtype:
        v = v.to(q_pope.dtype)
    out = mps_safe_sdpa(q_pope, k_pope, v, scale = softmax_scale)
    return out.to(v_dtype)

def once(fn):
    called = False
    @wraps(fn)
    def inner(x):
        nonlocal called
        if called:
            return
        called = True
        return fn(x)
    return inner

print_once = once(print)

# main class

class Attend(nn.Module):
    def __init__(
        self,
        dropout = 0.,
        flash = False,
        scale = None
    ):
        super().__init__()
        self.scale = scale
        self.dropout = dropout
        self.attn_dropout = nn.Dropout(dropout)

        self.flash = flash
        assert not (flash and version.parse(torch.__version__) < version.parse('2.0.0')), 'in order to use flash attention, you must be using pytorch 2.0 or above'

        # determine efficient attention configs for cuda and cpu

        self.cpu_config = FlashAttentionConfig(True, True, True)
        self.cuda_config = None

        if not torch.cuda.is_available() or not flash:
            return

        device_properties = torch.cuda.get_device_properties(torch.device('cuda'))
        device_version = version.parse(f'{device_properties.major}.{device_properties.minor}')

        if device_version >= version.parse('8.0'):
            if os.name == 'nt':
                print_once('Windows OS detected, using math or mem efficient attention if input tensor is on cuda')
                self.cuda_config = FlashAttentionConfig(False, True, True)
            else:
                print_once('GPU Compute Capability equal or above 8.0, using flash attention if input tensor is on cuda')
                self.cuda_config = FlashAttentionConfig(True, False, False)
        else:
            print_once('GPU Compute Capability below 8.0, using math or mem efficient attention if input tensor is on cuda')
            self.cuda_config = FlashAttentionConfig(False, True, True)

    def flash_attn(self, q, k, v):
        _, heads, q_len, _, k_len, is_cuda, device = *q.shape, k.shape[-2], q.is_cuda, q.device

        if exists(self.scale):
            default_scale = q.shape[-1] ** -0.5
            q = q * (self.scale / default_scale)

        # Non-CUDA devices (Apple Silicon MPS / CPU) use native SDPA directly
        # without deprecated torch.backends.cuda.sdp_kernel; MPS chunks large
        # batches to stay within Metal buffer limits.
        if not is_cuda:
            return mps_safe_sdpa(
                q, k, v,
                dropout_p = self.dropout if self.training else 0.
            )

        config = self.cuda_config if self.cuda_config is not None else self.cpu_config

        with torch.backends.cuda.sdp_kernel(**config._asdict()):
            out = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p = self.dropout if self.training else 0.
            )

        return out

    def forward(self, q, k, v):
        """
        einstein notation
        b - batch
        h - heads
        n, i, j - sequence length (base sequence length, source, target)
        d - feature dimension
        """

        q_len, k_len, device = q.shape[-2], k.shape[-2], q.device

        scale = default(self.scale, q.shape[-1] ** -0.5)

        if self.flash:
            return self.flash_attn(q, k, v)

        # similarity

        sim = einsum(f"b h i d, b h j d -> b h i j", q, k) * scale

        # attention

        attn = sim.softmax(dim=-1)
        attn = self.attn_dropout(attn)

        # aggregate values

        out = einsum(f"b h i j, b h j d -> b h i d", attn, v)

        return out
