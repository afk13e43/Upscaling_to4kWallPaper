"""
atd_loader.py — 原生載入 ATD v2 超解析度權重（spandrel 不支援 v2 架構）

v2（TPAMI 改良版）的 ATD 架構與 spandrel 內建的 v1（CVPR 版）不同，
故直接使用官方 repo 的 atd_arch.py 建構模型。

只依賴 timm；以假的 basicsr registry shim 避免安裝笨重的 BasicSR。
目前支援 SR 的完整版（embed_dim 216）與輕量版（embed_dim 48），皆 x2。
（去噪用的 ATDUNet 是另一個類別，未涵蓋。）
"""

import os
import sys
import types

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH_DIR = os.path.join(_HERE, "atd_repo", "basicsr", "archs")

# 依 embed_dim 區分的 ATD SR 設定（取自官方 options/test/sr/*.yml）
_CONFIGS = {
    216: dict(  # 001_ATD_SRx2_finetune（完整版）
        upscale=2, in_chans=3, img_size=96, embed_dim=216,
        depths=[6, 6, 6, 6, 6, 6], num_heads=[4, 4, 4, 4, 4, 4],
        window_size=16, dim_ffn_td=16, category_size=256, num_tokens=512,
        reducted_dim=16, convffn_kernel_size=5, mlp_ratio=2, img_range=1.0,
        upsampler="pixelshuffle", resi_connection="1conv",
    ),
    48: dict(  # 101_ATD_light_SRx2_scratch（輕量版）
        upscale=2, in_chans=3, img_size=64, embed_dim=48,
        depths=[6, 6, 6, 6], num_heads=[3, 3, 3, 3],
        window_size=16, dim_ffn_td=4, category_size=128, num_tokens=128,
        reducted_dim=12, convffn_kernel_size=7, mlp_ratio=1, img_range=1.0,
        upsampler="pixelshuffledirect", resi_connection="1conv",
    ),
}

# ATDUNet 彩色去噪設定（201/202/203_ATD_U_denoising_color_sigma15/25/50 共用，僅權重不同）
_UNET_COLOR_CONFIG = dict(
    in_chans=3, embed_dim=48, depths=[6, 8, 8, 6], num_heads=[1, 2, 4, 8],
    window_size=[16, 8, 8, 8], dim_ffn_td=[6, 12, 12, 12],
    category_size=[128, 128, 128, 128], num_tokens=[128, 128, 128, 128],
    reducted_dim=[6, 12, 24, 24], convffn_kernel_size=5, bias=False, mlp_ratio=2.66,
)


def _ensure_fake_basicsr():
    """注入假的 basicsr.utils.registry，讓 atd_arch.py 的 @ARCH_REGISTRY.register() 可用。"""
    for name in ("basicsr", "basicsr.utils", "basicsr.utils.registry"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)

    class _Reg:
        def register(self, *a, **k):
            def deco(cls):
                return cls
            return deco

    sys.modules["basicsr.utils.registry"].ARCH_REGISTRY = _Reg()


def _import_atd_class():
    _ensure_fake_basicsr()
    if _ARCH_DIR not in sys.path:
        sys.path.insert(0, _ARCH_DIR)
    import atd_arch  # noqa: E402
    return atd_arch.ATD


def _import_atdunet_class():
    _ensure_fake_basicsr()
    if _ARCH_DIR not in sys.path:
        sys.path.insert(0, _ARCH_DIR)
    import atd_u_arch  # noqa: E402
    return atd_u_arch.ATDUNet


def _is_unet(sd) -> bool:
    return any(k.startswith("encoders.") for k in sd)


def can_load(model_path: str) -> bool:
    """是否為本載入器支援的 ATD 權重（SR v2 或 ATDUNet 彩色去噪）。"""
    try:
        sd = _read_state_dict(model_path)
        if "conv_first.weight" not in sd:
            return False
        if _is_unet(sd):  # ATDUNet 去噪：僅支援彩色（in_chans=3, embed_dim=48）
            return sd["conv_first.weight"].shape[1] == 3 and sd["conv_first.weight"].shape[0] == 48
        return sd["conv_first.weight"].shape[0] in _CONFIGS \
            and "layers.0.residual_group.layers.0.wqkv.weight" in sd  # v2 特徵鍵
    except Exception:
        return False


def _read_state_dict(model_path: str):
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        for k in ("params_ema", "params", "state_dict"):
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
    return ckpt


def load(model_path: str, device):
    """載入 ATD 權重，回傳 (model, scale)。model 為可呼叫的 nn.Module（[0,1] NCHW 進出）。

    SR 模型 scale=2；ATDUNet 去噪模型 scale=1（輸出同尺寸）。
    """
    sd = _read_state_dict(model_path)

    if _is_unet(sd):  # ATDUNet 彩色去噪
        ATDUNet = _import_atdunet_class()
        model = ATDUNet(**_UNET_COLOR_CONFIG)
        model.load_state_dict(sd, strict=True)
        model.to(device).eval()
        return model, 1

    embed_dim = sd["conv_first.weight"].shape[0]
    if embed_dim not in _CONFIGS:
        raise ValueError(f"不支援的 ATD embed_dim={embed_dim}（目前支援 {list(_CONFIGS)}）")

    cfg = dict(_CONFIGS[embed_dim])
    ATD = _import_atd_class()
    model = ATD(**cfg)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, cfg["upscale"]
