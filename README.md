---
title: RoopBoost
emoji: 🎭
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: "3.11"
suggested_hardware: t4-small
pinned: false
license: agpl-3.0
short_description: Face swap with HyperSwap, BiSeNet occlusion and FLAME geometry
---

# RoopBoost — Hugging Face Space

Üz dəyişdirmə (face swap) tətbiqi: HyperSwap-256, FAN 68 landmark, BiSeNet
oklüziya qoruması, AdaFace çoxmənbə yoxlaması və FLAME həndəsəsi.
Bu qovluq `modal_app.py`-nin Gradio SDK üçün portudur — **Dockerfile lazım deyil**.

## Necə işə salınır

1. huggingface.co → **New Space** → **Gradio** SDK seçin.
2. Bu qovluğun **içindəki bütün faylları** Space repo-suna yükləyin
   (`README.md`, `app.py`, `requirements.txt`, `packages.txt`, `scripts/`).
3. Space avtomatik `requirements.txt` və `packages.txt`-i quraşdırır, sonra
   `python app.py` işlədir.

Lokal test:

```bash
pip install -r requirements.txt
python app.py            # http://localhost:7860
```

## Nəyi dəyişdirdik (orijinal repo ilə müqayisədə)

- `app.py` — Modal asılılığı yoxdur, `/root/roopboost` kimi sabit yollar yoxdur.
  Modellər `ROOP_MODEL_ROOT`-a yüklənir (`/data/roopboost-models` varsa orada,
  əks halda `./models`).
- ONNX provayderləri avtomatik seçilir: CUDA varsa GPU, yoxsa CPU.
- `requirements.txt` — Python 3.11 üçün yeniləndi. `gradio==6.33.0` istifadə olunur:
  köhnə 4.44.1 yeni `pydantic` ilə uyğun deyil və səhifə HTTP 500 verir.
- `ifnude` artıq məcburi deyil: NSFW yoxlaması əlçatan deyilsə, swap davam edir.
- `scripts/api.py`-də çatışmayan `raise` bərpa olundu (model tapılmayanda səssiz
  keçmir, xəta verir).

## Donanım

- `hyperSwap` ONNX modelləri CPU-da da işləyir, lakin yavaşdır. **t4-small**
  (və ya daha güclü GPU) tövsiyə olunur.
- SDXL-Turbo və IC-Light yalnız `torch` + `diffusers` quraşdırılanda aktiv olur.
  İstəsəniz `requirements.txt`-ə əlavə edin (GPU vacibdir):

  ```
  torch==2.4.0
  torchvision==0.19.0
  diffusers==0.30.3
  transformers==4.38.0
  accelerate>=0.33,<1.0
  safetensors
  ```

- Modellər ilk istifadədə endirilir (HyperSwap ~403 MB). Space-in yaddaşı
  daimi deyilsə, hər yenidən başlamada yenidən endirilir.

## İstifadə qaydaları

Yalnız istifadəsinə icazəniz olan şəxslərin şəkillərindən istifadə edin.
HyperSwap çəkiləri ResearchRAIL lisenziyası ilə yayımlanır — istifadə etməzdən
əvvəl model şərtləri ilə tanış olun. Bu proqram AGPL-3.0 altındadır.
