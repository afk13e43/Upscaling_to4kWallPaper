"""
upscale_natural.py — 保真度導向的圖片超解析度（降低 AI 感）

流程：
  1. 用保真度模型（DAT / HAT / SwinIR classical 等，透過 spandrel 載入任意 .pth）做保守的 AI 放大
  2. 用 Pillow LANCZOS 精準縮放到目標尺寸（2K / 4K / FHD）
  3. （可選）與「原圖直接 LANCZOS 到目標」混合，把 AI 感調到喜好程度
  4. 輸出 JPEG quality=95

設計重點：AI 只負責保守放大（預設 2x），其餘放大交給乾淨的 LANCZOS，
避免 GAN 模型「幻覺」假紋理 → 最大化還原原始風格。

用法範例：
  python upscale_natural.py --model models_pth/2x_DAT.pth --target 4k
  python upscale_natural.py --model models_pth/realesr-general-x4v3.pth --target 2k --blend 0.3
  python upscale_natural.py --model ... --width 3840 --height 2160 --limit 1   # 先試跑一張
"""

import os
import glob
import argparse

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from spandrel import ModelLoader, ImageModelDescriptor

# === 目標尺寸預設 ===
TARGETS = {
    "4k": (3840, 2160),
    "2k": (2560, 1440),
    "fhd": (1920, 1080),
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def fit_within(w, h, box_w, box_h):
    """保持長寬比，回傳塞進 box 的目標尺寸與縮放倍率。"""
    s = min(box_w / w, box_h / h)
    return max(1, round(w * s)), max(1, round(h * s)), s

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description="保真度超解析度（降低 AI 感）")
    p.add_argument("--model", required=True, help=".pth 模型路徑（spandrel 會自動辨識架構）")
    p.add_argument("--input", default=os.path.join(SCRIPT_DIR, "source"),
                   help="輸入資料夾（預設：source/）")
    p.add_argument("--output", default=os.path.join(SCRIPT_DIR, "output_4k"),
                   help="輸出資料夾（預設：output_4k/）")
    p.add_argument("--pattern", default="*", help="檔名比對樣式（預設所有圖片檔）")
    p.add_argument("--target", choices=list(TARGETS), default="4k",
                   help="目標尺寸預設（4k/2k/fhd）；若指定 --width/--height 則以後者為準")
    p.add_argument("--width", type=int, default=None, help="自訂目標寬（覆蓋 --target）")
    p.add_argument("--height", type=int, default=None, help="自訂目標高（覆蓋 --target）")
    p.add_argument("--blend", type=float, default=0.0,
                   help="與原圖 LANCZOS 混合比例 0~1；0=純 AI，越大越還原（預設 0）")
    p.add_argument("--denoise", default=None,
                   help="去噪模型路徑（如 ATD-U 彩色去噪）；放大前先對原圖去噪，解決 JPEG 雜訊")
    p.add_argument("--denoise-strength", dest="denoise_strength", type=float, default=1.0,
                   help="去噪強度 0~1：1=全量去噪，0.5=與原圖各半（保留細節），0=不去噪。預設 1")
    p.add_argument("--quality", type=int, default=95, help="輸出 JPEG 品質")
    p.add_argument("--tile", type=int, default=512,
                   help="切塊邊長（像素）；越小越省顯存、略慢。0=不切塊整張處理")
    p.add_argument("--overlap", type=int, default=32, help="切塊重疊邊（避免接縫）")
    p.add_argument("--fp16", action="store_true", default=False,
                   help="使用半精度（較快省顯存，但 SwinIR 等模型可能溢位成 NaN，預設關）")
    p.add_argument("--limit", type=int, default=0, help="只處理前 N 張（0=全部），用於試跑")
    return p.parse_args()


def load_model(model_path, device):
    """載入 SR 模型，回傳 (runner, scale)。runner 為可呼叫物件（NCHW [0,1] 進出）。

    先試 spandrel；若不支援（例如 ATD v2 架構）則改用原生 atd_loader。
    """
    try:
        descriptor = ModelLoader().load_from_file(model_path)
        assert isinstance(descriptor, ImageModelDescriptor), "這不是影像超解析度模型"
        descriptor.to(device).eval()
        return descriptor, descriptor.scale
    except Exception as e:
        import atd_loader
        if atd_loader.can_load(model_path):
            print(f"  (spandrel 不支援，改用原生 ATD 載入器)")
            return atd_loader.load(model_path, device)
        raise


def _infer(descriptor, t, use_fp16, device):
    """對一塊 tensor 做模型推論，回傳 fp32 結果。"""
    if use_fp16 and device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            out = descriptor(t)
    else:
        out = descriptor(t)
    return out.float()


@torch.no_grad()
def upscale_tensor(descriptor, img, device, use_fp16, scale, tile, overlap):
    """對單張 PIL 圖做 AI 放大，支援切塊（tiling）以限制顯存。回傳放大後 PIL 圖。"""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0  # HWC
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)  # NCHW
    _, _, h, w = t.shape

    if tile <= 0 or (h <= tile and w <= tile):
        out = _infer(descriptor, t, use_fp16, device)
    else:
        # 切塊處理：重疊邊取平均，避免接縫
        out = torch.zeros((1, 3, h * scale, w * scale), device=device)
        weight = torch.zeros_like(out)
        step = max(tile - overlap, 1)
        ys = list(range(0, h, step))
        xs = list(range(0, w, step))
        for y in ys:
            for x in xs:
                y2, x2 = min(y + tile, h), min(x + tile, w)
                y1, x1 = max(y2 - tile, 0), max(x2 - tile, 0)
                sr = _infer(descriptor, t[:, :, y1:y2, x1:x2], use_fp16, device)
                out[:, :, y1 * scale:y2 * scale, x1 * scale:x2 * scale] += sr
                weight[:, :, y1 * scale:y2 * scale, x1 * scale:x2 * scale] += 1
        out = out / weight.clamp(min=1)

    out = out.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()  # HWC
    out = (out * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def main():
    args = parse_args()

    if args.width and args.height:
        target = (args.width, args.height)
    else:
        target = TARGETS[args.target]
    tw, th = target

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"裝置: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    descriptor, scale = load_model(args.model, device)
    print(f"模型: {os.path.basename(args.model)} | 放大倍率 x{scale} | 目標 {tw}x{th} | blend={args.blend}")

    denoiser = None
    if args.denoise:
        denoiser, _ = load_model(args.denoise, device)
        print(f"去噪: {os.path.basename(args.denoise)}（放大前先對原圖去噪）")

    os.makedirs(args.output, exist_ok=True)
    candidates = sorted(glob.glob(os.path.join(args.input, args.pattern)))
    images = [f for f in candidates if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        print(f"在 {args.input} 找不到符合 {args.pattern} 的圖片")
        return
    print(f"找到 {len(images)} 張圖片\n")

    use_fp16 = args.fp16 and device.type == "cuda"
    ok = err = 0

    for path in tqdm(images, desc="處理中", unit="張"):
        name = os.path.basename(path)
        ext = os.path.splitext(name)[1].lower()
        try:
            with Image.open(path) as im:
                w, h = im.size
                # 保持長寬比塞進目標框（16:9 圖會剛好等於整個框）
                ow, oh, fit_scale = fit_within(w, h, tw, th)
                # PNG 透明通道：另外用 LANCZOS 放大後再合回
                alpha = None
                if im.mode in ("RGBA", "LA") or "transparency" in im.info:
                    alpha = im.convert("RGBA").getchannel("A").resize((ow, oh), Image.LANCZOS)
                src = im.convert("RGB")

                if fit_scale <= 1.0:
                    # 來源已 >= 目標：跳過 AI，直接 LANCZOS 縮到目標
                    out = src.resize((ow, oh), Image.LANCZOS)
                else:
                    if denoiser is not None and args.denoise_strength > 0:  # 放大前先去噪（同尺寸）
                        dn = upscale_tensor(denoiser, src, device, use_fp16,
                                            1, args.tile, args.overlap)
                        src = dn if args.denoise_strength >= 1.0 else \
                            Image.blend(src, dn, args.denoise_strength)
                    ai = upscale_tensor(descriptor, src, device, use_fp16,
                                        scale, args.tile, args.overlap)
                    out = ai if ai.size == (ow, oh) else ai.resize((ow, oh), Image.LANCZOS)
                    if args.blend > 0:
                        out = Image.blend(out, src.resize((ow, oh), Image.LANCZOS), args.blend)

                if alpha is not None:  # 合回透明通道
                    out = out.convert("RGBA")
                    out.putalpha(alpha)

                out_path = os.path.join(args.output, name)
                if ext == ".png":
                    out.save(out_path, "PNG")
                elif ext in (".webp",):
                    out.save(out_path, "WEBP", quality=args.quality)
                else:  # jpg/jpeg/bmp → JPEG
                    out.convert("RGB").save(out_path, "JPEG", quality=args.quality)
                ok += 1
        except Exception as e:
            err += 1
            tqdm.write(f"  [FAIL] {name}: {e}")

    print("\n" + "=" * 50)
    print(f"完成！成功 {ok} 張，失敗 {err} 張")
    print(f"輸出資料夾: {args.output}")


if __name__ == "__main__":
    main()
