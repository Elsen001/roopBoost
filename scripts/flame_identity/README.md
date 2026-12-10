# FLAME / 3DMM əsaslı identity retargeting (prototip)

Bu modul **üz həndəsəsini** dəyişir, teksturanı yox. Məqsəd: `inswapper` / LivePortrait
kimi tekstura-swap mərhələsindən **əvvəl** hədəf üzün sümük-strukturu nisbətlərini
mənbə şəxsiyyətinə yaxınlaşdırmaq. Beləliklə "yapışdırılmış üz" effektinin ən böyük
səbəbi olan **proporsiya uyğunsuzluğu** aradan qalxır.

```
mənbə (foto / FLAME β)          hədəf kadr (68 landmark)
        │                                │
        ▼                                ▼
  10 ölçüsüz forma nisbəti  ───►  Gauss-Newton həlli (10×136)
                                          │
                                          ▼
                              TPS ilə yalnız üz bölgəsinin deformasiyası
```

## Nə edir / nə etmir

**Edir**

- Mənbədən 10 ölçüsüz forma deskriptoru çıxarır (en/hündürlük, yanaq, çənə, alın,
  göz məsafəsi, burun/ağız eni, alt-üçdə bir balansı).
- Hədəf üzünü həmin deskriptora doğru deformasiya edir; `strength` 0..1 arası.
- FLAME `.npz` modeli varsa, identity-ni **həqiqi 3D β əmsallarından** götürür.
- Eyni deskriptor hər iki tərəf üçün istifadə olunduğu üçün 2D foto və 3D model
  birbaşa müqayisə olunur.
- Hər çağırışda ölçülə bilən hesabat qaytarır: `distance_before/after`,
  `improvement`, hər mod üzrə dəyişiklik, piksel yerdəyişməsi.
- Fonu və saçı qoruyur: TPS iki sabit halqadan keçirilir (anchor pinning).
- Videoda titrəməni azaldır: yerdəyişmə sahəsi üzrə temporal filtr.
- Swap-dan sonra işıq/rəng fərqini düzəldir (`harmonize_colors`), neyral refiner
  üçün `Refiner` interfeysi verir.

**Etmir (və bunu gizlətmirik)**

- Yeni piksel **uydurmur**. Kəllə həcmini genişləndirmək üçün diffuziya/inpainting
  lazımdır — bu modul yalnız mövcud pikseli yenidən paylaşdırır. Ona görə də
  `strength > 0.8` tövsiyə olunmur.
- Tekstura identity-sini (ArcFace) əvəz etmir; `inswapper` onu etməyə davam edir.
- 60°–90° profillərdə landmark dəqiqliyi düşdüyü üçün nəticə də zəifləyir.

## Riyazi model

`landmarks.measure_modes` 68 iBUG nöqtəsindən 10 nisbət ölçür (hamısı uzunluq/uzunluq,
yəni miqyas, fırlanma və translyasiyaya invariant):

| mod | düstur | nəyi təyin edir |
|---|---|---|
| `width_height` | en(p0,p16) / hündürlük(p27,p8) | üzün ümumi proporsiyası |
| `cheek_ratio` | en(p2,p14) / üz eni | yanaq sümüyü həcmi |
| `jaw_ratio` | en(p4,p12) / yanaq eni | enli vs. dar çənə |
| `jaw_taper` | en(p6,p10) / en(p4,p12) | kvadrat vs. iti çənə |
| `chin_length` | məsafə(p8, ağız mərkəzi) / hündürlük | çənə uzunluğu |
| `eye_spacing` | göz mərkəzləri / üz eni | gözlərin yerləşməsi |
| `eye_width` | göz yarığı / göz mərkəzləri | göz forması |
| `nose_width` | en(p31,p35) / üz eni | burun eni |
| `mouth_width` | en(p48,p54) / üz eni | ağız eni |
| `lower_third` | göz xətti–çənə / hündürlük | alt-üçdə bir balansı |

Retargeting kanonik fəzada kiçik bir xətti sistemi həll edir:

```
J = ∂m/∂p                      (10 × 136, sonlu fərqlərlə)
dp = Jᵀ (J Jᵀ + λI)⁻¹ (m* − m)  minimal normalı addım
```

Sonra 3 dəfə Gauss-Newton təkrarı (nisbətlər qeyri-xəttidir — çənəni genişlətmək
hündürlük məxrəcini də dəyişir), hər addımda:

- nisbi dəyişiklik `±max_rel_change` ilə məhdudlaşdırılır,
- nöqtə başına yerdəyişmə `±max_displacement` (interokulyar məsafə vahidi) ilə kəsilir,
- **similarity komponenti proyeksiyadan çıxarılır** — deskriptor miqyasa invariant
  olduğu üçün həll "pulsuz" olaraq üzü kiçildə/yerindən tərpədə bilərdi; bu, onun qarşısını alır.

Nəticə hədəf landmark-larına TPS ilə köçürülür və yalnız üz bölgəsi kompozit olunur.
Maska **içəri doğru** feather olunur ki, warped dəri fonun üzərinə çəkilib "halo"
yaratmasın.

### Kənar sabitlənməsi (boundary anchor pinning)

TPS yalnız 68 nöqtə ilə qurulanda üzdən kənarda *ekstrapolyasiya* edir: çənənin
yanındakı fon əyilir, saç xətti dartılır. Ona görə spline üzün ətrafındakı **iki
sabit halqadan** (1.35× və 1.9× yarım-ölçü) keçirilir; halqa nöqtələri özlərinə
map olunur, yəni deformasiya orada sıfıra düşür.

| məsafə (üz eninə nisbətən) | anchorsız sürüşmə | anchor ilə |
|---|---|---|
| 1.35× | 15.5 px | **0.0 px** |
| 1.6× | 18.4 px | **1.0 px** |
| 2.5× | 28.7 px | **1.5 px** |

68 landmark yenə də dəqiq köçür (`< 1e-6 px`), çünki onlar kontrol nöqtələridir.
`anchor_scale=0` köhnə davranışı qaytarır.

### Zaman sabitlənməsi (temporal smoothing)

Videoda kadr-kadr titrəməni azaltmaq üçün `TemporalSmoother` **mütləq
koordinatları yox, yerdəyişmə sahəsini** (`retargeted − landmarks`) filtrləyir.
Fərq vacibdir: mütləq koordinat hamarlananda baş hərəkət edəndə warp 1–2 kadr
geridə qalır və üz "üzür". Yerdəyişmə sahəsi isə kamera hərəkətindən asılı deyil,
ona görə baş hərəkəti 1:1 keçir, yalnız identiklik dəyişikliyi hamarlanır.

```python
smoother = TemporalSmoother(alpha=0.7, velocity=0.0, max_step=0.05)
for plan in per_frame_plans:
    steady = smoother.smooth(plan)
    frame = warp_image(frame, steady.landmarks, steady.retargeted)
```

- `alpha` — yaddaş (0.7 ≈ 3 kadr, 0.9 ≈ 10 kadr),
- `velocity` — sürət kompensasiyası (0 = sıçrayışsız, 0.3 = gecikmə azalır),
- `max_step` — bir kadrda yerdəyişmənin maksimal dəyişməsi (səhv deteksiyaya qarşı).

Birbaşa face-swap üçün (`RetargetPlan` olmadan) `LandmarkSmoother` 5 hizalama
nöqtəsini One Euro filtri ilə sabitləşdirir: duran üzdə titrəməni kəsir, sürətli
baş hərəkətində gecikmə yaratmır. `swap_face(..., landmark_smoother=smoother)`
həm kropu, həm də 68 nöqtəli maskaları eyni rigid delta ilə hərəkət etdirir.

```python
from scripts.flame_identity import LandmarkSmoother

smoother = LandmarkSmoother(fps=30.0)
result = swap_face(..., landmark_smoother=smoother)  # video loop
```

### İşıq / rəng harmonizasiyası

Swap-dan sonra yapışdırılmış üz mənbə fotosunun ekspozisiyasını gətirir, boyun və
fon isə hədəfin. `harmonize_colors` yalnız **aşağı tezlikli** LAB statistikasını
(orta və standart sapma) köçürür, ona görə dəri teksturası və kölgələr qalır.

Referans **swap-dan əvvəlki kadr** olmalıdır — məqsəd hədəfin işığını saxlamaqdır.
Ətrafdakı halqadan təxmin etmək səhvdir (o, əsasən saç/fondur) və API bunu
məcburi referansla bağlayır:

```python
swapped = ...                      # inswapper çıxışı
fixed = harmonize_colors(swapped, face_points, reference=target_frame, strength=0.6)

# OpenCV kadrları BGR-dir — kanal sırasını mütləq bildirin:
fixed_bgr = harmonize_colors(
    frame_bgr, face_points, reference=pre_swap_bgr, strength=0.6, color_order="bgr"
)
```

`color_order` səhv verilsə proqram çökmür — sadəcə **yanlış rəng oxunu** düzəldir
(a/b kanalları yerini dəyişir). Ona görə OpenCV pipeline-ında açıq şəkildə yazılmalıdır.

Ölçmə (süni "yapışdırılmış üz", rəng fərqi orta piksel): **20.3 → 4.05**.

Neyral refiner üçün interfeys hazırdır — `Refiner` protokolu və `CallableRefiner`:
istənilən `(image, mask_points=...) -> uint8` funksiyası (məsələn diffusers
pipeline) qoşulur. Modul özü model daşımır və piksel uydurmur.

## Asılılıqlar

- `numpy`, `opencv-python`, `Pillow` — artıq layihənin asılılıqlarındadır.
- `insightface` — yalnız avtomatik landmark detection üçün (opsional).
- `onnxruntime` — HRFFA / FaceFusion / AdaFace ONNX provider-ləri üçün (opsional).
- FLAME modeli — yalnız 3D identity yolu üçün (opsional): `flame2020.npz`.

Heç bir ağır ML framework tələb olunmur; bütün riyaziyyat numpy-dir.

### Kəskin bucaqlar üçün HRFFA (opsional)

Adi 68-nöqtə regressor frontal üzlər üçün öyrədilib; profil, yuxarı/aşağı baxış
və fırlanmış başda nöqtələr sürüşür. `HRFFA68LandmarkProvider`
[PINTO0309/HRFFA](https://github.com/PINTO0309/High-Angle_Robust_Fast_FaceAlignment)
ONNX modelini işlədir: yaw ±90°, pitch ±85°-dən kənar, roll 360°. Model bütöv
**baş** crop-u gözləyir; provider detektorun üz bbox-ını təqribi baş bbox-ına
genişləndirir və nəticəni şəkil koordinatlarına qaytarır.

```python
from scripts.flame_identity.extractors import HRFFA68LandmarkProvider

provider = HRFFA68LandmarkProvider(
    "models/hrffa/hrffa_vitt_ibug68_1x3x256x256.onnx",
)
points68 = provider.predict(
    face.kps, image=frame_bgr, bbox=face.bbox
)
```

`prefer_over_native = True` sayəsində `swap_face(..., landmark_provider=provider)`
detektorun `landmark_3d_68` nəticəsini əvəz edir; ağız kilidi, parser maskaları
və FLAME həndəsəsi də bu nöqtələri istifadə edir. Tövsiyə olunan model
`hrffa_vitt_256` (34 MB, WFLW pose NME 5.64); maksimum dəqiqlik üçün
`hrffa_vitl_320` (1.17 GB, 2.54), sürət üçün `hrffa_hg0_256` (6.6 MB, 9.53).
Çəkilər repo-nun `weights` release-indən gəlir; kod MIT, törəmə çəkilər
DINOv3/DEIMv2 şərtlərinə tabedir.

## İstifadə

### 1. CLI — iki foto

```bash
python -m scripts.flame_identity.cli --source mənbə.jpg --target hədəf.png \
    -o nəticə.png --strength 0.6 --report report.json
```

### 2. CLI — tam oflayn (landmark JSON-ları)

```bash
python -m scripts.flame_identity.cli --source-landmarks s.json \
    --target hədəf.png --target-landmarks t.json -o nəticə.png
```

`{"points": [[x, y], ...]}` — 68 iBUG nöqtəsi.

### 3. Python API

```python
from scripts.flame_identity import retarget_identity_geometry

result = retarget_identity_geometry(
    target_image,          # PIL / np / yol
    source_image,          # PIL / np / 68 landmark / FaceShape / FlameFit
    strength=0.6,          # 0..1
    feather=0.25,          # kənar yumşaldılması (üz eninə nisbətən)
)
result.save("normalised.png")
print(result.report.improvement, result.report.delta())
```

Detector-u özünüz vermək (məsələn dlib/mediapipe adapteri):

```python
from scripts.flame_identity import CallableProvider, retarget_identity_geometry

provider = CallableProvider(lambda rgb: my_detector(rgb))  # -> (68, 2)
result = retarget_identity_geometry(target, source, provider=provider)
```

### 4. FLAME identity

```bash
set ROOP_FLAME_MODEL=C:\models\flame\flame2020.npz
python -m scripts.flame_identity.cli --flame-fit fit.npz --target kadr.png -o out.png
```

`fit.npz` / `fit.json` açar adları: `shape` | `shape_params` | `beta` | `betas`,
`expression` | `exp`. EMOCA/DECA çıxışını birbaşa bu formatda saxlayın.

Model axtarış qaydası: `ROOP_FLAME_MODEL` → `models/flame/*.npz` → `models/roop/*.npz`.
Dəstəklənən açarlar: `v_template`, `shapedirs`, `expressiondirs` (opsional),
`landmark_embedding` (opsional; yoxdursa 68 landmark şablonla ən yaxın vertex
uyğunluğu ilə tapılır — çənə konturunda təqribidir).

### 5. Vizual demo (foto və model lazım deyil)

```bash
python -m scripts.flame_identity.demo --output-dir demo_out --strength 0.8
```

`synthetic` portret çəkib `demo_before.png` / `demo_after.png` yazır.

## `inswapper` pipeline-na qoşulma

Modul `scripts/swapper.py`-yə toxunmur; qoşulma 3 sətirdir:

```python
from scripts.flame_identity import retarget_identity_geometry

normalised = retarget_identity_geometry(face_crop, source_face, strength=0.5).image
swapped = face_swapper.get(np.asarray(normalised)[:, :, ::-1], target_face, source_face)
```

Video üçün kadr-kadr titrəməni azaltmaq:

```python
from scripts.flame_identity import plan_retarget, smooth_plans, warp_image

plans = [plan_retarget(pts_t, source_shape, strength=0.6) for pts_t in per_frame_landmarks]
for plan in smooth_plans(plans, alpha=0.7):
    frame = warp_image(frame, plan.landmarks, plan.retargeted)
```

Landmark-ları yenidən deteksiya etmədən warped kadra köçürmək (inswapper 5 kps
istəyir, `warp_image` ilə eyni spline istifadə olunur):

```python
from scripts.flame_identity import plan_retarget, warp_image, warp_points

plan = plan_retarget(pts, source_shape, strength=0.6)
frame = warp_image(frame, plan.landmarks, plan.retargeted)
face.kps = warp_points(plan.landmarks, plan.retargeted, face.kps).astype("float32")
frame = swapper.get(frame, face, source_face, paste_back=True)
```

## 6. Çox-şəkilli identity fusion

Tək ön şəkil yan dönmələrdə zəifləyir. `identity_fusion.py` 2–4 mənbə görünüşünü
həm ArcFace embedding, həm də 10 ölçüsüz forma deskriptoru səviyyəsində birləşdirir:

```python
from scripts.flame_identity import fuse_source_embeddings, fuse_source_shapes

texture = fuse_source_embeddings([front, left, right])   # normed_embedding ortalaması
geometry = fuse_source_shapes([front, left, right])      # 10 mode-un robust ortalaması

print(texture.embedding.shape, texture.mean_similarity, texture.outliers)
print(geometry.shape.as_dict(), geometry.spread, geometry.outliers)
```

Embedding-lər əvvəlcə L2-normalizasiya olunur, sonra çəkili ortalama götürülür və
yenidən normalizasiya edilir. Robust rejim hər mənbənin cari fused istiqamətə
oxşarlığına görə çəki verir; səhv deteksiya və ya ekstrem profil avtomatik
zəiflədilir. `robust=False` sadə ortalamanı qaytarır.

`swap_face` artıq bu yolu dəstəkləyir:

```python
result = swap_face(
    front, target,
    model="inswapper_128.onnx",
    source_images=[left, right],   # 2-4 əlavə görünüş
)
```

## 7. Oklüziya və saç/eynək qoruması

`parsing.py` 19 sinifli `face_parser.onnx` (BiSeNet / CelebAMask-HQ) label map-ını
kompozit maskasına çevirir. Yalnız dəri, göz, qaş (və istəyə görə dodaq) üzərində
swap saxlanılır; saç, eynək, papaq, paltar və fon orijinal kadrdan **bit-exact**
qaytarılır:

```python
from scripts.flame_identity import OnnxFaceParser, composite_with_parsing

parser = OnnxFaceParser("models/roop/face_parser.onnx")
fixed = composite_with_parsing(
    swapped_rgb, original_rgb, parser,
    include_lips=True,      # False -> dodaqlar orijinal qalır
    include_neck=False,
)
```

`build_swap_mask` / `protect_occlusions` ayrıca istifadə oluna bilər. ONNX runtime
yoxdursa, əvvəlcədən hesablanmış `labels` array-i ilə eyni funksiya işləyir.

## 8. 128 limitini aşmaq: 256/512 swapper + sürətli refiner

`onnx_model_input_size` / `describe_swapper_model` modelin native giriş ölçüsünü
oxuyur; `select_swapper_model` mövcud modellərdən ən yüksək qətnaməli olanı seçir.
`inswapper_128` üçün ikinci yol — yalnız üz crop-u üzərində 2–4 addımlıq yüngül
diffusion refiner:

```python
from scripts.flame_identity import DiffusionRefiner, FaceCropRefiner

refiner = FaceCropRefiner(
    DiffusionRefiner(pipe, steps=4, strength=0.25, guidance=0.0),
    crop_size=512,
    padding=0.35,
)
fixed = refiner(swapped_rgb, mask_points=face_landmarks, reference=target_rgb)
```

`FaceCropRefiner` üzün ətrafında kvadrat crop götürür, 512-yə qaldırır, refiner-i
işlədir və feathered maska ilə geri kompozit edir; crop-dan kənar pikselə toxunmur.
`DiffusionRefiner` istənilən `pipeline(image=..., prompt=..., num_inference_steps=...)`
callable-ını qəbul edir; FaceID/IP-Adapter parametrləri `pipeline_kwargs` ilə ötürülür.

## 9. Embedding əsaslı tracking + async pipeline

`tracking.py` çoxüzlü videoda indeks yerinə `face.embedding` oxşarlığı ilə şəxsi
izləyir. Hər `FaceTrack` öz `TemporalSmoother`-inə malikdir, yəni iki şəxsin
həndəsi filtri heç vaxt qarışmır:

```python
from scripts.flame_identity import EmbeddingTracker, FaceObservation

tracker = EmbeddingTracker(similarity_threshold=0.35, max_age=15)
for frame in video:
    matches = tracker.update([
        FaceObservation(bbox=face.bbox, embedding=face.normed_embedding)
        for face in detector(frame)
    ])
    for match in matches:
        if match.track.track_id != wanted_track:
            continue
        plan = plan_retarget(match.observation.landmarks, source_shape)
        plan = tracker.smooth_plan(match.track.track_id, plan)
        frame = warp_image(frame, plan.landmarks, plan.retargeted)
```

`async_pipeline.py` kamera/ video producer-i ilə neural swap-ı üst-üstə salır.
`max_pending` dolanda ən köhnə gözləyən kadr atılır və `dropped` sayğacı artır;
nəticələr submission sequence-i daşıyır:

```python
from scripts.flame_identity import AsyncPipeline

pipeline = AsyncPipeline(process_frame, max_pending=2, result_history=8)
for frame in camera:
    pipeline.submit(frame)
    for done in pipeline.drain():
        if done.ok:
            show(done.value)
pipeline.close()
```

## 10. Kamera xarakteristikalarının klonlanması

Swap olunmuş üz adətən hədəf kadrdan **daha kəskin** və **daha təmiz** olur: mənbə
fotosu yaxşı işıqda çəkilib, hədəf isə video-kadr, yüngül fokus bulanıqlığı və sensor
grain-i daşıyır. `camera.py` hədəfin "kamera imzasını" ölçüb swap-a köçürür:

```python
from scripts.flame_identity import CameraMatcher, measure_camera_profile

profile = measure_camera_profile(target_rgb, mask_points=face_points)
print(profile.as_dict())
# {'sharpness': 12.3, 'noise_sigma': 0.34, 'motion_angle': 58.1,
#  'motion_length': 15.6, 'motion_strength': 1.78, 'contrast': 2.95}

fixed = CameraMatcher(seed=0)(swapped_rgb, reference=target_rgb,
                              mask_points=face_points)
```

Üç ölçmə modeli:

- **Kəskinlik** — maska daxilində Laplacian dispersiyası (0..255 şkalası).
- **Hərəkət bulanıqlığı** — istiqamətli törəmə `cos θ·gx + sin θ·gy` dispersiyası
  hərəkət istiqamətində **ən kiçikdir**. 3° addımla skan edilib parabola ilə
  dəqiqləşdirilir; dipin dərinliyi (anizotropiya) bulanıqlığın uzunluğunu verir.
  İzotrop defokus əyri düzdür, ona görə uzunluq `0` qaytarılır.
- **Sensor grain** — Immerkaer operatoru `[[1,-2,1],[-2,4,-2],[1,-2,1]]`; ağ Gauss
  səsi üçün cavab `6σ/√(π/2)`-dir, yəni mütləq sigma alınır. Yalnız aşağı qradiyentli
  dəri pikselləri hesablanır.

Uyğunlaşdırma **nisbi**dir: kəskinlik fərqi bisection ilə Gauss bulanıqlığı artıraraq
bağlanır (maksimum `max_sigma`), grain isə `√(σ_hədəf² − σ_cari²)` qədər əlavə olunur.
Ona görə "hədəf nə qədər yumşaqdırsa, o qədər yumşalt" işləyir, sabit sigma yox.

Ölçmə: 15 px hərəkət bulanıqlığında bucaq xətası **< 8°**, uzunluq 15.1–16.2 px;
kəskinlik 39.8 → **8.55** (hədəf 7.99). Maska xaricində piksel **bit-exact** qalır.
`seed` verildikdə hər çağırış eyni grain ardıcıllığını başladır (stil şəkilləri/test),
`seed=None` olduqda generator davam edir (videoda grain kadrdan kadra dəyişir).

## 11. Fiziki işıqlandırma (spherical harmonics)

`harmonize_colors` yalnız ekspozisiya/balansı düzəldir, işığın **istiqamətini** yox.
`relight.py` üz səthinin normal xəritəsini qurub hədəfin işığını 9 əmsallı real
spherical harmonics ilə təxmin edir (Ramamoorthi–Hanrahan):

```python
from scripts.flame_identity import estimate_light, relight

light = estimate_light(target_rgb, face_points)      # direction, intensity, confidence
fixed = relight(swapped_rgb, light, face_points, strength=0.7)
```

Normal xəritə 68 landmark-dan analitik Gauss günbəzi kimi qurulur (ürək sahəsi
daha qabarıq, kənarlar sıfıra enir), 9 SH bazisi `[Y00, Y1-1, Y10, Y11, Y2-2..Y22]`
üzərində ən kiçik kvadratlar həlli verir. Körpü **yalnız L kanalına** tətbiq olunur
və `max_gain` ilə kəsilir, ona görə dəri rəngi "yanmır". Maska xarici toxunulmur.

`SphericalHarmonicsRelighter` eyni işi `Refiner` kimi təqdim edir. Neyral yol üçün
`ICLightRelighter` istənilən `pipeline(image=..., **kwargs)` callable-ını sarır və
hədəf kadrı `reference_image` kimi ötürür; model ağırlıqları bu repoda deyil.

Ölçmə: soldan işıqlanmış süni kadrda istiqamət `(+1.0, 0.05, 0.05)`, güvən 0.97;
boz üzdə orta parlaqlıq dəyişməsi **10.6**, aralıq `[−36, +35]`, maska xarici dəyişmir.

## 12. Optical-flow ilə temporal sabitlik

`TemporalSmoother` yalnız **koordinat** titrəməsini kəsir; refiner hər kadrda dərini
bir az fərqli çəkdiyi üçün **tekstura qaynaması** qalır. `temporal.py` əvvəlki kadrın
swap-ını cari kadra optical flow ilə daşıyıb yüngül qarışdırır:

```python
from scripts.flame_identity import CrossFrameRefiner

refiner = CrossFrameRefiner(weight=0.4, method="dis")
for frame, original in clip:
    stable = refiner(frame, reference=original, mask_points=points)
```

Flow **orijinal** kadrlar arasında hesablanır (swap olunmuş dəri flow-u korlayır).
DIS default-dur, `method="farneback"` və ya xarici `raft=` callable-ı da işləyir;
heç biri model endirmir. OpenCV konvensiyası `prev(x) → cur(x + flow)` olduğu üçün
geri çağırış `grid − flow` ilə aparılır. `weight=0` no-op, `1` ilk kadrı dondurur;
klip/identity dəyişəndə `reset()` çağırın.

4–8 kadrlıq **temporal attention** modeli üçün pəncərə meneceri var — kadrlar tək-tək
yox, qrupla verilir, heç bir kadr iki dəfə emal olunmur:

```python
from scripts.flame_identity import temporal_attention_refine

refined = temporal_attention_refine(frames, pipe, window=6, overlap=1)
```

Ölçmə: 4 px sürüşmədə kadr fərqi MSE **63.4 → 2.0**; 8 kadrlıq süni grain
ardıcıllığında titrəmə **9.03 → 5.47** (`weight=0.6`).

## 13. Laplacian pyramid (multiband) blending

Adi alpha/feather maska ya kəskin tikiş, ya da "halo" verir, çünki bütün tezliklər
eyni enli keçiddən keçir. `blending.py` maskanı Gaussian, təsvirləri Laplacian
piramidasına ayırır və hər səviyyəni öz maskası ilə qarışdırır: aşağı tezliklər
geniş, yüksək tezliklər kəskin keçir.

```python
from scripts.flame_identity import PyramidBlender, multiband_blend

fixed = multiband_blend(swapped_rgb, target_rgb, mask, levels=6)
# və ya son kompozitor kimi:
fixed = PyramidBlender(levels=6)(swapped_rgb, reference=target_rgb,
                                 mask_points=points)
```

`levels=None` ölçüdən avtomatik seçilir (`min_size=8`). Laplacian piramidası
itkisiz bərpa olunur (ölçmədə maksimal xəta **0**), maska xarici isə həmişə
fondan **bit-exact** götürülür. Çoxüzlü kadrda bütün üzlərin maskaları birləşdirilib
**bir dəfə** tətbiq olunmalıdır; `swap_face(..., seam_blender=PyramidBlender())`
bunu avtomatik edir.

## 14. 468-nöqtəli alın və gaze/blink qoruması

68 iBUG şablonu qaşlarda bitir; alın və gicgah üçün kontrol nöqtəsi yoxdur, ona görə
TPS orada ekstrapolyasiya edir. `forehead.py` iki mənbə dəstəkləyir:

- **MediaPipe FaceMesh** (468/478 nöqtə, `MediaPipeFaceMesh`, lazy import — model
  endirmir, quraşdırılmayıbsa `available=False`);
- mesh yoxdursa, qaş xəttindən yuxarı **sintetik alın qövsü** (mərkəzdə hündür,
  gicgahlara doğru enən).

Əlavə nöqtələr mövcud retargetinqin **affine** komponenti ilə hərəkət etdirilir,
yerdəyişmə `max_displacement × face_span` ilə kəsilir; 68-lik plan dəyişmir:

```python
from scripts.flame_identity import plan_retarget_with_forehead, warp_with_forehead

plan = plan_retarget_with_forehead(points68, source_shape, mesh=mesh_points)
frame = warp_with_forehead(frame, plan)
print(plan.landmarks.shape, plan.retargeted.shape)   # (77, 2)
```

`gaze.py` göz açıqlığını (hündürlük/en) və iris ofsetini ölçür. Qırpma zamanı və ya
baxış `drift_threshold`-dan çox sürüşəndə həmin göz orijinal hədəf kadrından geri
qaytarılır; açıq və düz baxan gözə toxunulmur:

```python
from scripts.flame_identity import GazeLock

lock = GazeLock(blink_threshold=0.6, drift_threshold=0.25)
fixed = lock(swapped_rgb, reference=target_rgb, mask_points=points,
             iris=iris_points, reference_iris=target_iris)
```

`iris` olmadan yalnız blink yoxlanılır. Göz maskası göz qapaqlarını da əhatə edən
yumşaq ellipsdir; ondan kənar piksel **bit-exact** qalır.

Tam render zənciri (`swap_face` ilə, köhnə çağırışlar dəyişmir):

```python
result = swap_face(
    source, target, model="inswapper_128.onnx",
    refiner=[CameraMatcher(), SphericalHarmonicsRelighter(), GazeLock()],
    seam_blender=PyramidBlender(),
    face_parser=parser,          # ən sonda: saç/eynək qorunur
)
```

## Testlər və ölçmələr

```bash
python -m pytest tests -q      # 100 test, ~3 s
```

Testlər insightface/torch/model olmadan işləyir: üzlər kanonik şablondan sintez olunur,
FLAME isə kiçik saxta `.npz` ilə yoxlanılır. Yoxlanılanlar: miqyas/fırlanma invariansı,
TPS-in kontrol nöqtələrində dəqiqliyi, similarity proyeksiyası (nəticədə miqyas
dəyişmir), `strength` monotonluğu, yerdəyişmə limiti, anchor-ların fonu sabit saxlaması,
zaman hamarlamasının baş hərəkətini gecikdirməməsi, rəng harmonizasiyası,
pipeline və CLI axını.

Performans (bu maşında, tək nüvə, numpy; anchor-lar daxil):

| ölçü | plan | warp | harmonize | cəmi |
|---|---|---|---|---|
| 512×512 | 36 ms | 60 ms | 23 ms | **~120 ms/kadr** |
| 1024×1024 | 36 ms | 127 ms | 96 ms | **~260 ms/kadr** |

Anchor-sız warp 47 ms (512²) / 114 ms (1024²) — `anchor_scale=0` ilə sürət
prioriteti seçilə bilər. `TemporalSmoother` kadr başına ~0.09 ms-dir.

## Limitlər və növbəti addımlar

1. **Həcm yoxdur.** Yalnız piksel redistribusiyası; real həcm dəyişikliyi üçün
   diffuziya əsaslı inpainting lazımdır (orijinal təklif #1/#4).
2. **68 nöqtə tələbi.** `insightface buffalo_l` paketi `landmark_2d_106` verir, 68 yox.
   Yanlış 106→68 xəritəsi çənə ölçmələrini səssizcə korlayardı, ona görə modul
   xəta verir və `CallableProvider` ilə başqa detector təklif edir.
3. **FLAME landmark uyğunluğu** `landmark_embedding` olmadıqda təqribidir.
4. `harmonize_colors` klassik üsuldur (LAB statistikası); işıq istiqaməti üçün
   `relight.py` (spherical harmonics) var, amma **diffuz** modeldir: sərt kölgələr,
   spekulyar parıltı və işıq mənbəyinin rəngi tam modelləşdirilmir. Neyral IC-Light
   adapteri (`ICLightRelighter`) hazırdır, model ağırlıqları repoda deyil.
5. `DiffusionRefiner` və `FaceCropRefiner` interfeysi hazırdır, amma model ağırlıqları
   bu repoya daxil deyil. FaceID/IP-Adapter adapterini `pipeline_kwargs` ilə ötürün;
   temporal attention üçün refiner-i `AsyncPipeline` daxilində kadr ardıcıllığı ilə
   işlətmək lazımdır.
6. `EmbeddingTracker` + `AsyncPipeline` + `CrossFrameRefiner` video üçün var. Optical
   flow səhnə hərəkətini izləyir, amma əl/obyekt kimi **oksan** tərəfindən üzün
   qismən örtülməsi hələ flow ilə aşkarlanmır — bunun üçün `OnnxFaceParser` və ya
   ayrıca oklüziya seqmentatoru lazımdır.
7. `OnnxFaceParser` yalnız 19 sinifli CelebAMask-HQ label setini gözləyir. Başqa
   parser işlədirsinizsə, `num_labels` və label sabitlərini uyğunlaşdırın.
8. Multi-image fusion keyfiyyəti mənbə görünüşlərinin həqiqətən eyni şəxs olmasından
   asılıdır; robust rejim bir səhvi zəiflədir, amma tam kompensasiya etmir.

> Eyni şəxsin razılığı olmadan real üzlərdən istifadə etməyin. Repo-nun orijinal
> müəllifi layihəni məhz bu risklərə görə arxivləyib.

## 15. Ağız və dodaq problemi (əlavə)

Swap-un ən görünən qüsuru ağızdır: mənbə şəxsin dişləri hədəfin bağlı ağzına
"sızır", açıq ağızda diş hərəkəti itir, dodaq rəngi mənbə fotosunda qalır.
`mouth.py` bunu üç qatla düzəldir:

- **Daxili ağız kilidi** — diş, damaq və ağız boşluğu həmişə hədəf kadrından
  götürülür; swap yalnız xarici dodaqlara tətbiq olunur. Parser varsa `MOUTH`
  sinfi, yoxsa 68 nöqtədən qurulan daxili dodaq poliqonu + parlaqlıq/aşağı
  doyum əsaslı diş detektoru istifadə olunur.
- **Dodaq rəngi transferi** — yalnız LAB-ın aşağı tezlikli statistikası
  köçürülür, dodaq teksturası qalır.
- **Histerezis** — `MouthLock` açıq/bağlı qərarını kadr-kadr yumşaldır.

Bağlı ağızda daxili dodaq poliqonu demək olar ki, sahəsizdir; bu halda
`lock_mouth` `mouth_seam_mask` ilə yalnız dodaq tikişi boyunca ensiz zolaq
qoruyur. Beləliklə mənbənin açıq ağzı hədəfin bağlı dodaqlarına diş "sızmır",
swap olunmuş dodaq teksturası isə qalır.

```python
from scripts.flame_identity import MouthLock, lock_mouth

fixed = lock_mouth(
    swapped_rgb, target_rgb, points68,
    preserve_teeth=True,   # daxili ağız hədəfdən
    lip_color=0.4,         # dodaq tonu hədəfə uyğunlaşsın
)

# Refiner kimi (swap_face-in refiner=[...] siyahısında):
fixed = MouthLock(lip_color=0.4)(swapped_rgb, reference=target_rgb,
                                 mask_points=points68)
```

`swap_face(..., preserve_mouth=True, lip_color=0.4)` bunu avtomatik tətbiq edir;
`composite_with_parsing(..., protect_mouth=True)` isə parser yolunda `MOUTH`
sinfini swap maskasından çıxarır. Hər iki yol bir-birini tamamlayır.

## 16. Multi-source AdaFace / ArcFace

`AdaFaceEmbeddingProvider` və ümumi `OnnxEmbeddingProvider` 112px ArcFace
hizalaması, konfiqurasiya olunan mean/std və L2 normalizasiyası ilə istənilən
ONNX recognition modelini qoşur. `fuse_source_embeddings` artıq bu provider-lə
də işləyir:

```python
from scripts.flame_identity import (
    AdaFaceEmbeddingProvider, fuse_source_embeddings,
)

provider = AdaFaceEmbeddingProvider("models/roop/adaface_ir101.onnx")
fused = fuse_source_embeddings(
    [front, left, right], provider=provider, robust=True,
)
```

`ROOP_ADAFACE_MODEL` və ya `models/roop/*adaface*.onnx` avtomatik tapılır.
ArcFace üçün `OnnxEmbeddingProvider(...)` və ya mövcud
`InsightFaceEmbeddingProvider` istifadə olunur; fusion riyaziyyatı eynidir.

## 17. FLAME-in tam 68-nöqtə warp-ı

`plan_retarget` yalnız 10 nisbəti həll edir. `flame_warp.py` isə FLAME mesh-inin
bütün 68 landmarkını proyeksiya edib hədəfə similarity ilə hizalayır və qalan
fərqi TPS yerdəyişməsi kimi tətbiq edir:

```python
from scripts.flame_identity import (
    FlameFit, FlameModel, plan_retarget_from_flame,
)

model = FlameModel("models/flame/flame2020.npz")
fit = FlameFit.from_file("fit.npz")
plan = plan_retarget_from_flame(points68, model, fit, strength=0.6)
```

`strength`, `max_displacement` və baş bucağı (`yaw/pitch/roll`) parametrləri var;
nəticə `RetargetPlan` olduğu üçün `warp_image` və `TemporalSmoother` ilə birbaşa
işləyir.

## 18. HyperSwap-256 və LivePortrait

`hyperswap.py` 256px ONNX swapper-i üçün model-agnostik backend verir: 5 nöqtəli
hizalama, embedding/mənbə şəkli, tərs affin paste-back və yumşaq üz maskası.
Model adları versiyaya görə dəyişdiyi üçün `input_names`, `input_layout`,
`mean/std` və `runner=` ilə tam konfiqurasiya olunur.

```python
from scripts.flame_identity import HyperSwap256, load_hyperswap_model

swapper = load_hyperswap_model("models/roop/hyperswap_256.onnx")
result = swap_face(
    source, target, model=None, swapper=swapper,
)
```

`HyperSwap` modelinin özü 256px-dir; ayrı 512px ONNX çəkisi yoxdur. FaceFusion
**pixel boost** ilə 512/768/1024 ölçülü hizalı crop-un sub-pixel phase
plane-lərində eyni 256px modeli işlədir (512 = 2×2, 4 run):

```python
swapper = HyperSwap256(
    "models/roop/hyperswap_256.onnx",
    pixel_boost=512,   # 256 | 512 | 768 | 1024
)
```

512 keyfiyyət/sürət balansı üçün tövsiyə olunur; 768/1024 daha ağırdır və
tile/phase sərhədlərində artefakt riski artır.

`liveportrait.py` istənilən LivePortrait pipeline-ını `Refiner` kimi sarır.
Video swap üçün tövsiyə olunan sıra:

```
target frame
  → FLAME / plan_retarget (geometriya)
  → HyperSwap-256 (identiklik)
  → LivePortraitRefiner(driving=target frame) (mimika + baş bucağı)
  → CameraMatcher + SH relight + Catchlight
  → CrossFrameRefiner (optical flow)
  → MouthLock (diş/dodaq)
```

`estimate_head_pose` və `expression_signature` model-siz ölçmələrdir; profil
kadrlarını atmaq, keyfiyyət qapısı qurmaq və loq üçün istifadə olunur.

## 19. Catchlight, frequency separation, SDXL-Turbo

- `transfer_catchlight` / `EyeCatchlightTransfer` hədəf gözünün işıq nöqtəsini
  swap gözünə köçürür; göz bölgəsindən kənar piksel dəyişmir.
- `frequency_separation` / `FrequencySeparationRefiner` swap-ın aşağı
  tezliyini saxlayıb yüksək tezliyi hədəf dərisindən götürür — 128px modelin
  "plastik" görünüşünü ucuz yolla düzəldir.
- `SDXLTurboRefiner` 4 addım / `strength=0.18` presetidir; `FaceCropRefiner`
  içində 512px üz crop-unda işlədilir. `from_pretrained()` yalnız diffusers və
  torch quraşdırılanda model yükləyir; repoda ağırlıq yoxdur.

```python
from scripts.flame_identity import (
    EyeCatchlightTransfer, FrequencySeparationRefiner,
    SDXLTurboRefiner, FaceCropRefiner,
)

refiner = [
    EyeCatchlightTransfer(),
    FrequencySeparationRefiner(sigma=3.0, strength=0.5),
    FaceCropRefiner(SDXLTurboRefiner(pipe), crop_size=512),
]
```

