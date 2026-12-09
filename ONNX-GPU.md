# Niyə hər şey CPU-da işləyirdi (və nə dəyişdi)

**Qısa cavab:** provayder seçimi `try/except` içində udulurdu. CUDA provayderi
yüklənməyəndə (CPU-only `onnxruntime` paketi, uyğunsuz cuDNN versiyası, çatışmayan
`libcudnn`/`libcublas`) proses heç bir xəta göstərmədən prosessora keçirdi —
"proqram işləyir, sadəcə 20 dəfə yavaşdır" görüntüsü.  İndi:

1. provayder **bir yerdə** seçilir (`scripts/flame_identity/onnx_providers.py`);
2. CPU-ya düşəndə səbəb **WARNING** kimi loga yazılır;
3. GPU yolunu əvvəl sındıran üç konkret səbəb düzəldildi.

## Düzəldilən səbəblər

| # | Səbəb | Düzəliş |
|---|-------|---------|
| 1 | `requirements.txt` **CPU-only** `onnxruntime==1.15.0` pinləyirdi — GPU olsa da `CUDAExecutionProvider` ümumiyyətlə mövcud olmurdu | pin silindi; `install.py` CUDA varsa `onnxruntime-gpu`, yoxsa `onnxruntime` qurur |
| 2 | Modal image `onnxruntime-gpu==1.18.0` (cuDNN **8**) + `torch==2.4.0` (cuDNN **9**) → `libcudnn.so.8` tapılmır, CUDA sessiyası yaranmır | `onnxruntime-gpu==1.19.2` (CUDA 12 / cuDNN 9) |
| 3 | `except Exception: return False` — xəta tamamilə itirdi; üstəlik `onnx` paketi yoxdursa probe heç işə düşmürdü | probe xətası loglanır; `onnx` yoxdursa build-in provayder siyahısına etibar edilir; ORT-dən əvvəl `torch` yüklənir ki, cuDNN/cuBLAS tapılsın |

Əlavə: `HyperSwap256`, `OnnxFaceParser`, `AdaFace`/`ONNX` embedding və FAN
landmark modelləri əvvəl öz sabit siyahılarını (`CPU` və ya `CUDA,CPU`) istifadə
edirdilər — yəni biri GPU-da, digəri CPU-da işləyə bilərdi.  İndi hamısı
`onnx_providers()`-dən oxuyur.  `insightface` üçün `ctx_id` də provayder siyahısı
ilə uyğunlaşdırıldı (`0` GPU, `-1` CPU).

## Yoxlama

```bash
python -c "from scripts.flame_identity import describe_onnx_runtime; print(describe_onnx_runtime())"
# GPU:  ONNX: GPU (CUDAExecutionProvider, CPUExecutionProvider, device 0)
# CPU:  ONNX: CPU — get_available_providers() CUDAExecutionProvider təklif etmir …
```

Modal-da container logunda `[roopboost] ONNX: GPU (...)` sətri görünməlidir.
`prefetch_assets` funksiyasının GPU-su yoxdur — orada CPU normaldır, o funksiya
yalnız faylları yükləyir.

## Mühit dəyişənləri

```bash
ROOP_FORCE_CPU=1        # həmişə CPU (GPU olsa da), səs-küysüz
ROOP_ONNX_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider
ROOP_ONNX_DEVICE_ID=1   # ikinci GPU
```

## Testlər

```bash
python -m pytest tests/test_onnx_providers.py -q
```

Testlər sübut edir ki, CUDA işləyəndə seçilir, işləməyəndə isə səbəb loga düşür
(əvvəlki davranış: səssiz CPU).
