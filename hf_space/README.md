---
title: RoopBoost
emoji: 🎭
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: "3.11"
suggested_hardware: l4x1
pinned: false
license: agpl-3.0
short_description: Head swap with Qwen-Image-Edit-2511 and BFS Head Swap V5 LoRA
---

# RoopBoost — Qwen-Image-Edit-2511 baş dəyişmə

Bu Space **yalnız baş dəyişmə** (head swap) funksiyasını göstərir. Hədəf
şəkildəki baş, rəsmi **Qwen-Image-Edit-2511** modeli və **BFS Head Swap V5**
LoRA-sı ilə mənbə şəxsin başı ilə əvəz olunur. Başqa face-swap modeli, ağız
kilidi və ya əlavə mərhələ işlədilmir.

## Nə edir

- Mənbədən: saç, göz rəngi, burun quruluşu və baş quruluşu.
- Hədəfdən: işıq, fon, bədən, baxış istiqaməti, baş fırlanması və mimika.
- Rəsmi BFS "Head Swap 2511 - V5 Simple Workflow" ayarları:
  - Model: `Qwen/Qwen-Image-Edit-2511` (bf16, ≥ 40 GB VRAM) və ya
    `seochan99/Qwen-Image-Edit-2511-bnb-nf4` (NF4, ~17 GB VRAM, 24 GB kart).
  - LoRA: `Alissonerdx/BFS-Best-Face-Swap` →
    `bfs_head_v5_2511_merged_version_rank_16_fp16.safetensors`, güc 1.1.
  - 20 addım, CFG (`true_cfg_scale`) 2.5, `guidance_scale` 1.0, modelin öz
    scheduler-i, Lightning LoRA söndürülüb.
  - Picture 1 = hədəf şəkil, Picture 2 = mənbə baş/üz şəkli.
  - Çıxış ~1 MP, sonra orijinal ölçüyə qaytarılıb kənarları yumşaq
    qarışdırılır.

## Necə işə salınır

1. Bu qovluqdakı 4 faylı Space repo-suna yükləyin:
   `app.py`, `requirements.txt`, `packages.txt`, `README.md`.
2. Space `requirements.txt` və `packages.txt`-i qurur, sonra `python app.py`
   işlədir.
3. `scripts/` qovluğu `Elsen001/roopBoost` repo-sunun `test` budağından
   endirilib keşlənir (`ROOP_SOURCE_REF`, `ROOP_SOURCE_REPO`,
   `ROOP_SCRIPTS_URL` ilə dəyişdirilə bilər).

Lokal test:

```bash
pip install -r requirements.txt
python app.py            # http://localhost:7860
```

## Donanım

- CUDA GPU mütləqdir. **l4x1 (24 GB)** tövsiyə olunur: NF4 model (~17 GB)
  rahat yerləşir.
- 40 GB-dan çox VRAM olan kartda (A100 80 GB, H200) rəsmi bf16 model
  avtomatik seçilir.
- 16 GB kartda NF4 yüklənəndə model hissələri CPU-ya offload olunur (yavaş).
- Model və LoRA ilk istifadədə Hugging Face Hub-dan endirilir
  (`ROOP_MODEL_ROOT`, defolt `/data/roopboost-models` və ya `./models`).

## Mühit dəyişənləri (istəyə bağlı)

- `ROOP_QWEN_EDIT_MODEL` — başqa model repo-sunu göstərmək üçün.
- `ROOP_QWEN_STEPS` (defolt 20), `ROOP_QWEN_CFG` (2.5),
  `ROOP_QWEN_GUIDANCE` (1.0), `ROOP_QWEN_LORA_SCALE` (1.1),
  `ROOP_QWEN_CROP` (3.0), `ROOP_QWEN_SEED` (42).
- `ROOP_QWEN_LIGHTNING=1` — CustomLightning LoRA-sını aktivləşdirir (8 addım,
  CFG 1.0); rəsmi V5 iş axınında söndürülüb, keyfiyyət üçün tövsiyə olunmur.

## İstifadə qaydaları

Yalnız istifadəsinə icazəniz olan şəxslərin şəkillərindən istifadə edin.
Qwen-Image-Edit-2511 Apache-2.0, BFS LoRA-ları MIT lisenziyası ilə yayımlanır;
istifadə etməzdən əvvəl model şərtləri ilə tanış olun. Bu proqram AGPL-3.0
altındadır.
