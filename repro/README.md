# 环境、模型和数据

Linux 默认检出位置为 `/root/mvgen_thesis`，共用 VGGT-G 为 `/root/vggt`。也可在其他位置检出，执行 `python3 repro/configure_paths.py --vggt-root /绝对路径/VGGT-G --dataset-root /绝对路径/datasets --vggt-python /绝对路径/vggt-env/bin/python` 后再运行入口。安装时将 `VGGT_ENV_PREFIX` 设为所选 VGGT 环境的目录。路径使用不含空格的 Linux 绝对路径。

运行 bootstrap 后，把下列冻结权重放在 `candidates/MVGenMaster/check_points/`：

- `pretrained_model/` 下有 `config.yaml`、`ratio_set.json`、`ema_unet.pt`，可从 [MVGenMaster 发布页](https://huggingface.co/ewrfcas/MVGenMaster) 的预训练压缩包取得。
- `depth_pro.pt` 用于固定相机单图生成；`DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth` 用于上游基于多张未定姿图像估计相机的工作流。
- `sd2-community-stable-diffusion-2-1/` 包含 Stable Diffusion 2.1 的配置、tokenizer、scheduler 和可加载的 UNet、VAE 及文本编码器权重。

VGGT-G 另需原 VGGT-1B snapshot `860abec7937da0a4c03c41d3c269c366e82abdf9`，以及本地高斯重建头 `ckpts/ckpt.pth`（旧实验 step 35999）。bootstrap 安装的是代码和补丁，权重由使用者从各自来源准备。

`config/test30_mvgen/` 保留旧实验使用的公开 CO3D 样本编号、固定相机和场景清单。原图和遮罩仍需放在清单引用的位置（默认 `/root/vggt/my_test_multiview/` 和 `/root/datasets/co3d_legacy/`）。旧 GeoDiff/LoRA 入口还需要各自的上阶段训练权重、协议与特征缓存，可按历史分阶段代码重新生成。VAE 特征阶段的标准入口是 `run_feature_stage.sh`。
