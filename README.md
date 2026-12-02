# MVGen → VGGT-G | 图像生成与重建

论文基线从一张真实图像出发，按固定目标相机用 MVGenMaster 生成七个视角，再用同一组 VGGT-G 权重重建。评测同时保留八张真实图的 `real8` 分支和一张真实图加七张生成图的 `mvgen_1real7gen` 分支。

第二阶段提取生成视角的 VAE 特征，在冻结的 VGGT-G DPT 特征头上训练门控残差。仓库也保留 MVGen UNet 多尺度特征提取和 GeoDiff 接入代码，供后续实验使用。

## 复现

需要 Linux、支持 CUDA 的 NVIDIA GPU、Python 3.10、Git 和 FFmpeg。A40 验证使用 PyTorch 2.5.1+cu124 生成图像、PyTorch 2.2.0+cu121 和 gsplat 重建及训练特征适配器。详见 [环境和数据准备](repro/README.md)。

```bash
bash repro/bootstrap.sh /root/vggt
bash repro/install_envs.sh
```

准备好固定相机清单中的 RGB、mask，以及本地预训练模型后，先跑一组真实样本：

```bash
MVGEN_STEPS=2 VGGT_MAX_SIDE=252 bash run_image_baseline.sh \
  outputs/local_check apple_350_36665_68011
FEATURE_SMOKE_SCENE=apple_350_36665_68011 FUSION_RENDER_SIZE=96 \
  bash run_feature_stage.sh outputs/local_check
```

正式基线用 `bash run_image_baseline.sh outputs/test30_mvgen_vggt`，默认 30 个场景、50 个去噪步骤。生成图、点云、指标、特征缓存和新训练权重由入口写到各自的 `outputs/` 路径。历史特征试验的 8 训练 / 4 验证场景来自 30 场景协议，论文最终结论需要另行固定独立测试集。

## 布局

- `candidates/`：固定相机生成、VGGT 对照重建及评测入口。
- `bridge/`：VAE/UNet 特征提取、DPT 残差和 GeoDiff 训练。
- `config/`：场景、视角和实验拆分清单。
- `repro/`：上游版本、环境锁定和共用 VGGT 修改。

源码快照不包含数据、模型权重或实验产物。MVGenMaster 和 VGGT 的源代码及权重适用各自的上游许可。
