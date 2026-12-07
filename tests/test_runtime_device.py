"""macOS Apple Silicon (MPS) 计算后端与引擎兼容测试。

用法（使用 dsh-singinglab-macos/local-dsh 里的独立 Python 运行）：
    python tests/test_runtime_device.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assets" / "sing"))
sys.path.insert(0, str(ROOT / "engine" / "applio"))
sys.path.insert(0, str(ROOT / "engine" / "msst"))

import runtime_device as RD  # noqa: E402

RD.enable_mps_fallback()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


def test_runtime_device_contract() -> None:
    info = RD.accelerator_info()
    print("[check] accelerator_info:", info)
    assert info["torch"].startswith("2.11.0"), f"unexpected torch: {info['torch']}"
    assert info["backend"] == "mps" and info["mps"] is True, f"expected mps on Apple Silicon, got {info}"

    old = os.environ.get("SINGINGLAB_DEVICE")
    try:
        os.environ["SINGINGLAB_DEVICE"] = "cpu"
        assert RD.torch_device() == "cpu"
        os.environ["SINGINGLAB_DEVICE"] = "mps"
        assert RD.torch_device() == "mps"
    finally:
        if old is None:
            os.environ.pop("SINGINGLAB_DEVICE", None)
        else:
            os.environ["SINGINGLAB_DEVICE"] = old

    w = RD.whisper_options()
    print("[check] whisper_options:", w)
    assert w["device"] == "cpu"
    assert w["compute_type"] == "int8"
    assert w["cpu_threads"] >= 2
    RD.empty_cache()


def test_cpu_spectral_transform_on_mps() -> None:
    from rvc.lib.predictors.RMVPE import MelSpectrogram
    from rvc.lib.tools.device import CPUSpectralTransform

    mel = MelSpectrogram(128, 16000, 1024, 160, None, 30, 8000)
    wrapped = CPUSpectralTransform(mel).to("mps")
    # 即使对 wrapper 调 .to("mps")，内部 mel_basis 仍留在 CPU 上
    assert next(wrapped.transform.buffers()).device.type == "cpu"

    audio = torch.randn(1, 16000, device="mps", dtype=torch.float32)
    out = wrapped(audio, center=True)
    assert out.device.type == "mps"
    assert out.shape[0] == 1 and out.shape[1] == 128
    assert torch.isfinite(out).all(), "MelSpectrogram produced non-finite values"
    print("[check] CPUSpectralTransform on MPS: OK", tuple(out.shape))


def test_bs_roformer_with_pope_on_mps() -> None:
    from models.bs_roformer.bs_roformer import BSRoformer

    # 测试带 PoPE (PolarFormer) 和带 RoPE 两种路径在 MPS 上的前向推理
    for use_pope in (False, True):
        model = BSRoformer(
            dim=32,
            depth=1,
            stereo=True,
            num_stems=1,
            time_transformer_depth=1,
            freq_transformer_depth=1,
            dim_head=16,
            heads=2,
            flash_attn=True,
            use_pope=use_pope,
        ).to("mps").eval()
        x = torch.randn(1, 2, 8192, device="mps", dtype=torch.float32)
        with torch.inference_mode():
            y = model(x)
        assert y.device.type == "mps"
        assert y.shape == (1, 1, 2, 8192), f"unexpected shape {y.shape}"
        assert torch.isfinite(y).all(), f"BSRoformer(use_pope={use_pope}) produced NaN/Inf"
        print(f"[check] BSRoformer(use_pope={use_pope}) on MPS: OK", tuple(y.shape))
        del model, x, y
        RD.empty_cache()


def test_mps_safe_sdpa_chunking_exactness() -> None:
    import models.bs_roformer.attend as attend_mod
    from PoPE_pytorch import PoPE, flash_attn_with_pope

    torch.manual_seed(0)
    q_cpu = torch.randn(6, 4, 64, 32, dtype=torch.float32)
    k_cpu = torch.randn(6, 4, 64, 32, dtype=torch.float32)
    v_cpu = torch.randn(6, 4, 64, 16, dtype=torch.float32)
    scale = 16 ** -0.5

    # 以 CPU 精确结果作为真值，同时校验不对称 head_dim 零填充 + batch/query 分块
    ref_cpu = torch.nn.functional.scaled_dot_product_attention(q_cpu, k_cpu, v_cpu, scale=scale)
    q, k, v = q_cpu.to("mps"), k_cpu.to("mps"), v_cpu.to("mps")

    orig = attend_mod._MPS_SDPA_MAX_BYTES
    try:
        attend_mod._MPS_SDPA_MAX_BYTES = 32 * 1024
        chunked = attend_mod.mps_safe_sdpa(q, k, v, scale=scale).cpu()
    finally:
        attend_mod._MPS_SDPA_MAX_BYTES = orig
    assert chunked.shape == (6, 4, 64, 16)
    max_diff = (ref_cpu - chunked).abs().max().item()
    assert max_diff < 1e-5, f"chunked SDPA diverged from CPU truth: {max_diff}"

    # 校验 PoPE 注意力在 MPS 上与 CPU 真值完全一致（规避上游 MPS 非对称 SDPA 静默错误）
    pope = PoPE(dim=16, heads=4)
    q2_cpu = torch.randn(4, 4, 48, 16, dtype=torch.float32)
    k2_cpu = torch.randn(4, 4, 48, 16, dtype=torch.float32)
    v2_cpu = torch.randn(4, 4, 48, 16, dtype=torch.float32)
    pos_cpu = pope(48)
    ref_pope = flash_attn_with_pope(q2_cpu, k2_cpu, v2_cpu, pos_emb=pos_cpu, softmax_scale=scale)
    pos_mps = tuple(t.to("mps") for t in pos_cpu)
    out_pope = attend_mod.mps_safe_pope_attn(
        q2_cpu.to("mps"), k2_cpu.to("mps"), v2_cpu.to("mps"),
        pos_emb=pos_mps, softmax_scale=scale, flash_attn_fn=flash_attn_with_pope,
    ).cpu()
    pope_diff = (ref_pope - out_pope).abs().max().item()
    assert pope_diff < 1e-5, f"PoPE MPS diverged from CPU truth: {pope_diff}"
    print(f"[check] mps_safe_sdpa + PoPE vs CPU truth: OK (sdpa_diff={max_diff:.2e}, pope_diff={pope_diff:.2e})")
    del q, k, v, chunked, out_pope
    RD.empty_cache()


def test_mel_band_roformer_on_mps() -> None:
    from models.bs_roformer.mel_band_roformer import MelBandRoformer

    model = MelBandRoformer(
        dim=32,
        depth=1,
        stereo=True,
        num_stems=2,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        num_bands=16,
        dim_head=16,
        heads=2,
        flash_attn=True,
    ).to("mps").eval()
    x = torch.randn(1, 2, 8192, device="mps", dtype=torch.float32)
    with torch.inference_mode():
        y = model(x)
    assert y.device.type == "mps"
    assert y.shape == (1, 2, 2, 8192), f"unexpected shape {y.shape}"
    assert torch.isfinite(y).all(), "MelBandRoformer produced NaN/Inf"
    print("[check] MelBandRoformer (complex scatter_add + istft) on MPS: OK", tuple(y.shape))
    del model, x, y
    RD.empty_cache()


def test_msst_demix_wrapper_on_mps() -> None:
    from ml_collections import ConfigDict
    from models.bs_roformer.mel_band_roformer import MelBandRoformer
    from utils.model_utils import demix

    model = MelBandRoformer(
        dim=16,
        depth=1,
        stereo=True,
        num_stems=2,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        num_bands=12,
        dim_head=8,
        heads=2,
        flash_attn=True,
    ).to("mps").eval()
    cfg = ConfigDict(
        {
            "training": {"instruments": ["vocals", "instrumental"], "use_amp": True},
            "audio": {"chunk_size": 8192},
            "inference": {"num_overlap": 2, "batch_size": 4},
        }
    )
    mix = np.random.randn(2, 12000).astype(np.float32) * 0.1
    t0 = time.perf_counter()
    out = demix(cfg, model, mix, "mps", model_type="mel_band_roformer", pbar=False)
    assert isinstance(out, dict) and set(out.keys()) == {"vocals", "instrumental"}
    for k, arr in out.items():
        assert arr.shape == (2, 12000), f"{k} shape mismatch: {arr.shape}"
        assert np.isfinite(arr).all(), f"{k} has NaN/Inf"
    print(f"[check] MSST demix() on MPS (with use_amp=True & batch_size cap): OK in {time.perf_counter() - t0:.2f}s")
    del model
    RD.empty_cache()


def test_applio_config_and_hifigan_nsf_on_mps() -> None:
    from rvc.configs.config import inference_config, mps_window_config
    from rvc.lib.algorithm.synthesizers import Synthesizer

    cfg = inference_config()
    assert cfg.device == "mps", f"expected mps, got {cfg.device}"
    assert (cfg.x_pad, cfg.x_query, cfg.x_center, cfg.x_max) == mps_window_config()

    # 验证 Applio Synthesizer (HiFi-GAN NSF) 在 MPS 上正常推理
    net = Synthesizer(
        spec_channels=1025,
        segment_size=32,
        inter_channels=192,
        hidden_channels=192,
        filter_channels=768,
        n_heads=2,
        n_layers=2,
        kernel_size=3,
        p_dropout=0.0,
        resblock="1",
        resblock_kernel_sizes=[3, 7],
        resblock_dilation_sizes=[[1, 3], [1, 3]],
        upsample_rates=[10, 8, 2, 2],
        upsample_initial_channel=128,
        upsample_kernel_sizes=[16, 16, 4, 4],
        spk_embed_dim=1,
        gin_channels=256,
        sr=32000,
        use_f0=True,
        text_enc_hidden_dim=768,
    ).to("mps").eval()
    del net.enc_q

    phone = torch.randn(1, 20, 768, device="mps")
    lengths = torch.tensor([20], device="mps", dtype=torch.long)
    pitch = torch.full((1, 20), 100, device="mps", dtype=torch.long)
    pitchf = torch.full((1, 20), 220.0, device="mps", dtype=torch.float32)
    sid = torch.tensor([0], device="mps", dtype=torch.long)

    with torch.inference_mode():
        audio, _, _ = net.infer(phone, lengths, pitch, pitchf, sid)
    assert audio.device.type == "mps"
    assert torch.isfinite(audio).all(), "Synthesizer.infer produced NaN/Inf"
    print("[check] Applio Synthesizer (HiFi-GAN NSF) on MPS: OK", tuple(audio.shape))
    del net, phone, audio
    RD.empty_cache()


def test_pedalboard_and_ffmpeg() -> None:
    import shutil
    import subprocess
    from pedalboard import Pedalboard, PitchShift

    sr = 44100
    t = np.linspace(0, 0.5, sr // 2, dtype=np.float32)
    wave = np.stack([0.2 * np.sin(2 * np.pi * 440 * t)] * 2, axis=0)
    shifted = Pedalboard([PitchShift(semitones=2)])(wave, sr)
    assert shifted.shape == wave.shape and np.isfinite(shifted).all()

    ff = shutil.which("ffmpeg")
    assert ff is not None, "ffmpeg not found in PATH"
    ver = subprocess.check_output([ff, "-version"], text=True).splitlines()[0]
    print(f"[check] Pedalboard + ffmpeg: OK ({ver})")


def test_mps_inference_limits() -> None:
    from utils.model_utils import _mps_inference_limits
    from rvc.configs.config import mps_window_config

    assert _mps_inference_limits(8.0) == (352800, 2)
    assert _mps_inference_limits(12.0) == (352800, 2)
    assert _mps_inference_limits(16.0) == (588800, None)
    assert _mps_inference_limits(24.0) == (588800, None)
    assert _mps_inference_limits(32.0) == (None, None)
    assert _mps_inference_limits(128.0) == (None, None)
    assert _mps_inference_limits(0.0) == (588800, None)

    assert mps_window_config(8.0) == (1, 2, 10, 12)
    assert mps_window_config(12.0) == (1, 2, 10, 12)
    assert mps_window_config(16.0) == (1, 5, 30, 32)
    assert mps_window_config(24.0) == (1, 5, 30, 32)
    assert mps_window_config(32.0) == (1, 6, 38, 41)
    assert mps_window_config(128.0) == (1, 6, 38, 41)
    assert mps_window_config(0.0) == (1, 5, 30, 32)
    print("[check] _mps_inference_limits & mps_window_config tiers: OK")


def main() -> None:
    test_runtime_device_contract()
    test_mps_inference_limits()
    test_cpu_spectral_transform_on_mps()
    test_bs_roformer_with_pope_on_mps()
    test_mps_safe_sdpa_chunking_exactness()
    test_mel_band_roformer_on_mps()
    test_msst_demix_wrapper_on_mps()
    test_applio_config_and_hifigan_nsf_on_mps()
    test_pedalboard_and_ffmpeg()
    print("\nALL MACOS ARM64 MPS SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
