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
short_description: Face swap with HyperSwap, whole-head swap, BiSeNet masking and FLAME mesh
---

# RoopBoost — Hugging Face Space

Üz dəyişdirmə (face swap) tətbiqi: HyperSwap-256, baş dəyişmə (head swap),
FAN 68 landmark, BiSeNet oklüziya qoruması, AdaFace çoxmənbə yoxlaması, FLAME
3D mesh həndəsəsi, SDXL-Turbo keyfiyyət refiner-i və IC-Light neyral
işıqlandırması. Bu qovluq `modal_app.py`-nin Gradio SDK üçün portudur —
**Dockerfile lazım deyil**.

## Necə işə salınır

1. huggingface.co → **New Space** → **Gradio** SDK seçin.
2. Bu qovluqdakı 4 faylı Space repo-suna yükləyin:
   `app.py`, `requirements.txt`, `packages.txt`, `README.md`.
3. Space avtomatik `requirements.txt` və `packages.txt`-i quraşdırır, sonra
   `python app.py` işlədir.

Böyük əsas fayllar Space repo-suna yüklənmir — `app.py` onları işə salınanda
GitHub repo-sundan çəkir:

- `scripts/` qovluğu (bütün swap pipeline-ı) `Elsen001/roopBoost` repo-sunun
  `test` budağından endirilir və `/data/roopboost-models/src` altında keşlənir
  (daimi yaddaş yoxdursa `./models/src`).
  Başqa budaq/mənbə üçün `ROOP_SOURCE_REF`, `ROOP_SOURCE_REPO` və ya
  `ROOP_SCRIPTS_URL` mühit dəyişənlərini təyin edin.
- LivePortrait mənbə kodu yalnız LivePortrait seçiləndə GitHub-dan endirilir.
- Model çəkiləri (HyperSwap, AdaFace, BiSeNet, FLAME, SDXL-Turbo, IC-Light,
  LivePortrait weights, HRFFA) ilk istifadədə Hugging Face Hub-dan endirilir.

Lokal test:

```bash
pip install -r requirements.txt
python app.py            # http://localhost:7860
```

## Xüsusiyyətlər

- **Baş dəyişmə (head swap):** Qwen-Image-Edit-2511 + BFS head-swap V5 LoRA
  (Lightning sürət LoRA-sı ilə) hədəfin başını mənbənin başı ilə yenidən çəkir:
  saç, göz rəngi və burun quruluşu mənbədən, işıq/fon/bədən, baxış istiqaməti,
  baş fırlanması və mikromimika hədəfdən qalır; sonra üz dəyişdirmə və ağız
  kilidi işləyir. Torch/diffusers/CUDA olmayanda və ya `head_backend="classic"`
  ilə model-siz qabıq köçürməsinə düşür. Güc `0..1` slider ilə tənzimlənir.
- **HyperSwap pixel boost:** 256 / 512 / 768 / 1024 phase-plane seçimləri.
- **68 nöqtəli landmark:** Auto (InsightFace 1k3d68 / FaceFusion FAN) və HRFFA
  variantları (kəskin bucaqlar üçün).
- **Əlavə modellər:** AdaFace, BiSeNet oklüziya qoruması, FLAME həndəsəsi,
  SDXL-Turbo (IP-Adapter-FaceID ilə), IC-Light, LivePortrait.
- **Video:** kadrlar arası sabitlik və landmark hamarlanması.
- **NSFW filtri:** istəyə bağlı (ifnude quraşdırılmayıbsa, yoxlama keçir).

## Nəyi dəyişdirdik (orijinal repo ilə müqayisədə)

- `app.py` — Modal asılılığı yoxdur, `/root/roopboost` kimi sabit yollar yoxdur.
  Modellər `ROOP_MODEL_ROOT`-a yüklənir (`/data/roopboost-models` varsa orada,
  əks halda `./models`).
- ONNX provayderləri `scripts.flame_identity.onnx_providers` ilə seçilir: CUDA
  varsa GPU, yoxsa CPU (səbəb loga yazılır).
- `requirements.txt` — Python 3.11 üçün yeniləndi. `gradio==6.33.0` istifadə
  olunur: köhnə 4.44.1 yeni `pydantic` ilə uyğun deyil və səhifə HTTP 500 verir.
- `ifnude` artıq məcburi deyil: NSFW yoxlaması əlçatan deyilsə, swap davam edir.

## Donanım

- `hyperSwap` ONNX modelləri CPU-da da işləyir, lakin yavaşdır. **t4-small**
  (və ya daha güclü GPU) tövsiyə olunur.
- SDXL-Turbo (IP-Adapter-FaceID ilə) və IC-Light `requirements.txt`-dəki
  `torch`, `diffusers`, `transformers`, `accelerate` ilə işləyir.
  - GPU-da `float16`, CPU-da `float32` avtomatik seçilir.
  - CPU-da SD1.5 (IC-Light) 512 px crop üçün ~6 GB, SDXL-Turbo isə ~9 GB yaddaş
    istəyir; t4-small (16 GB) rahat bəs edir.
- Modellər ilk istifadədə endirilir (HyperSwap ~403 MB). Space-in yaddaşı
  daimi deyilsə, hər yenidən başlamada yenidən endirilir.

## Çətin bucaqlar və 3D mesh

- Detektor profil/əyik üzlərdə sıfır nəticə verəndə `get_face_single` əvvəl
  şəkli aynalayır, sonra ±25…±75° fırladıb yenidən axtarır və tapılan üzü
  orijinal koordinatlara geri çevirir (`scripts/swapper.py`).
- FLAME mesh-inin proyeksiyası Y oxu ilə düzgün uyğunlaşdırıldı (FLAME Y-up,
  şəkillər Y-down).
- «FLAME həndəsə» üçün fit faylı verilməlidir (`.npz` / `.json`).

## İstifadə qaydaları

Yalnız istifadəsinə icazəniz olan şəxslərin şəkillərindən istifadə edin.
HyperSwap çəkiləri ResearchRAIL lisenziyası ilə yayımlanır — istifadə etməzdən
əvvəl model şərtləri ilə tanış olun. Bu proqram AGPL-3.0 altındadır.
