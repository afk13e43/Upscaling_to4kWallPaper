# Upscaling to 4K Wallpaper

把遊戲截圖／插畫批次升到 **4K（3840×2160）桌布**，主打**最還原原始風格、低 AI 感**。

核心想法：避開會「幻覺」假紋理的 GAN 模型，改用**保真度導向（PSNR/L1 訓練）的 Transformer 超解析度模型**
（[ATD](https://github.com/CVL-UESTC/Adaptive-Token-Dictionary) / [SwinIR](https://github.com/JingyunLiang/SwinIR)），
並讓 AI 只做保守的 2x、其餘交給乾淨的 LANCZOS，把幻覺降到最低。

## 效果

左：傳統 Bicubic 放大　右：本工具（ATD x2 → 4K）

![comparison](samples/comparison.jpg)

完整 4K 成品範例見 [`samples/sample_4k_方舟102.jpg`](samples/sample_4k_方舟102.jpg)。

## 特色

- **保真度模型優先**：ATD（CVPR 2024 SOTA）、SwinIR classical，不無中生有假紋理。
- **與模型無關**：透過 [spandrel](https://github.com/chaiNNer-org/spandrel) 可載入幾乎任何 `.pth`（DAT/HAT/RGT/DRCT…）；ATD v2 因架構較新另用官方程式碼原生載入（見 `atd_loader.py`）。
- **保持長寬比**：自動把結果塞進 4K 框，非 16:9 圖不會被拉變形；已比目標大的圖自動跳過 AI、直接縮放。
- **JPG + PNG**：同時處理，**保留 PNG 透明通道**，依原副檔名存檔。
- **切塊（tiling）**：把顯存壓在固定上限（12GB 的 RTX 4070 實測峰值約 2.8GB），不會溢出到共用記憶體。
- **可調旋鈕**：`--blend`（與原圖混合，回找質感）、`--denoise` / `--denoise-strength`（ATD-U 去 JPEG 雜訊，可部分套用）。

## 環境安裝

需要 NVIDIA GPU（建議 ≥8GB）。以 conda 為例：

```bash
conda create -n upscale python=3.11 -y
conda activate upscale
# PyTorch CUDA（依你的 CUDA 版本，4070 = cu121）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 下載 ATD 官方程式碼（atd_loader.py 需要其 arch 定義）

```bash
git clone https://github.com/CVL-UESTC/Adaptive-Token-Dictionary.git atd_repo
```

### 下載模型權重，放到 `models_pth/`

| 模型 | 用途 | 來源 |
|---|---|---|
| `ATD_SRx2.pth`（001_ATD_SRx2_finetune） | 最佳保真放大 | [ATD 官方 Google Drive](https://github.com/CVL-UESTC/Adaptive-Token-Dictionary) |
| `ATD_light_SRx2.pth`（101，輕量快速） | 快速放大 | 同上 |
| `ATD_U_denoise_color_s15.pth`（201，彩色去噪） | 去 JPEG 雜訊 | 同上 |
| `SwinIR_classical_x2.pth` | 保真放大（較快） | [SwinIR releases](https://github.com/JingyunLiang/SwinIR/releases) |
| `realesr-general-x4v3.pth` | 溫和去噪型放大 | [Real-ESRGAN releases](https://github.com/xinntao/Real-ESRGAN/releases) |

## 使用方式

```bash
conda activate upscale

# 用 ATD 完整版把資料夾內所有圖片升 4K（最佳品質）
python upscale_natural.py --model models_pth/ATD_SRx2.pth --input ARKNIGHT --output ARKNIGHT_4k --target 4k

# 先試跑一張
python upscale_natural.py --model models_pth/ATD_SRx2.pth --input ARKNIGHT --output test --limit 1

# 想更貼近原圖質感（與原圖 LANCZOS 混合 20%）
python upscale_natural.py --model models_pth/ATD_SRx2.pth --input ARKNIGHT --output out --blend 0.2

# JPEG 雜訊重時：先去噪（可部分套用避免磨掉細節）
python upscale_natural.py --model models_pth/ATD_SRx2.pth --denoise models_pth/ATD_U_denoise_color_s15.pth --denoise-strength 0.5 --input ARKNIGHT --output out
```

常用參數：`--target {4k,2k,fhd}` 或 `--width/--height`、`--tile`（切塊邊長，0=不切塊）、`--blend`、`--denoise`、`--denoise-strength`、`--limit`、`--pattern`。

## 流程

```
原圖 → [可選] ATD-U 去噪 → 保真模型 AI 放大 2x → LANCZOS 縮到目標（保持比例）
     → [可選] 與原圖混合 → 依原格式存檔（PNG 保留透明）
```

## 引用 / Citation

本專案站在以下研究與工具之上，使用時請一併引用：

### Adaptive Token Dictionary (ATD) — 主要超解析度模型
- Repo: https://github.com/CVL-UESTC/Adaptive-Token-Dictionary
```bibtex
@inproceedings{zhang2024atd,
  title     = {Transcending the Limit of Local Window: Advanced Super-Resolution Transformer with Adaptive Token Dictionary},
  author    = {Zhang, Leheng and Li, Yawei and Zhou, Xingyu and Zhao, Xiaorui and Gu, Shuhang},
  booktitle = {CVPR},
  year      = {2024}
}
```

### SwinIR — 保真度超解析度模型
- Repo: https://github.com/JingyunLiang/SwinIR
```bibtex
@inproceedings{liang2021swinir,
  title     = {SwinIR: Image Restoration Using Swin Transformer},
  author    = {Liang, Jingyun and Cao, Jiezhang and Sun, Guolei and Zhang, Kai and Van Gool, Luc and Timofte, Radu},
  booktitle = {ICCVW},
  year      = {2021}
}
```

### Real-ESRGAN — 溫和去噪型放大模型
- Repo: https://github.com/xinntao/Real-ESRGAN
```bibtex
@inproceedings{wang2021realesrgan,
  title     = {Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data},
  author    = {Wang, Xintao and Xie, Liangbin and Dong, Chao and Shan, Ying},
  booktitle = {ICCVW},
  year      = {2021}
}
```

### 工具與框架
- **spandrel**（通用模型載入器）— https://github.com/chaiNNer-org/spandrel
- **BasicSR**（ATD 所依賴的框架）— https://github.com/XPixelGroup/BasicSR
- **timm** — https://github.com/huggingface/pytorch-image-models

## 授權

本專案程式碼為 MIT。模型權重與第三方程式碼（ATD/SwinIR/Real-ESRGAN/BasicSR）各自依其原始授權，使用前請參閱對應 repo。
