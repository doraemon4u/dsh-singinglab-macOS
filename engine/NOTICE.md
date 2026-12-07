# 第三方代码

`engine/` 里是学歌要用的两个开源项目的**推理部分**，只保留推理用到的文件，并附带了针对 macOS Apple Silicon（MPS）的最小兼容修复：

| 目录 | 来源 | 许可证 |
|---|---|---|
| `applio/` | [Applio](https://github.com/IAHispano/Applio)（RVC 推理、RMVPE 音高） | MIT，见 `applio/LICENSE` |
| `msst/` | [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)（BS/Mel-Band RoFormer 分离） | MIT，见 `msst/LICENSE` |

## macOS（Apple Silicon / MPS）最小兼容改动

- `applio/rvc/lib/tools/device.py`：补齐上游 `RMVPE` / `FCPE` 在 MPS 路径引用的 `CPUSpectralTransform`，使频谱前端在 CPU 执行、神经网络在 MPS 执行。
- `applio/rvc/infer/{infer,pipeline}.py`：补充 `torch.mps.empty_cache()` 显存释放。
- `msst/inference.py` & `msst/utils/model_utils.py`：仅在 CUDA 设备启用 `autocast` / `cudnn.benchmark`；在 MPS 上固定 `batch_size=1`、按统一内存上限收敛 `chunk_size`（≤ 12 GB 限制为 8 秒窗 `352800` 避开 Swap 悬崖）、逐批释放缓存，并输出 `MSST_PROGRESS` 供宿主实时刷新进度。
- `msst/models/bs_roformer/{bs_roformer,mel_band_roformer,mel_band_roformer_experimental,mel_band_conformer}.py`：在 MPS 上将首尾 STFT、复数掩码 `scatter_add_` 与 iSTFT 固定在 CPU 执行，主体 Transformer 保留在 MPS GPU。
- `msst/models/bs_roformer/attend.py`：非 CUDA 设备绕过已废弃的 `torch.backends.cuda.sdp_kernel`；在 MPS 上修正 `q/k` 与 `v` 维度不等（PoPE 注意力）时 PyTorch MPS SDPA 静默数值错误的缺陷（对 `v` 零填充至等宽后再截断），并按 256 MiB 缓冲区预算自适应分块，避免 8 GB Apple Silicon 触发 Metal `Invalid buffer size` 错误。

模型文件不在这里，由插件的「模型货架」按需下载，各模型的许可证写在 `assets/catalog.json`。
