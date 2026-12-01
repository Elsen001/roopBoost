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
- FLAME modeli — yalnız 3D identity yolu üçün (opsional): `flame2020.npz`.

Heç bir ağır ML framework tələb olunmur; bütün riyaziyyat numpy-dir.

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

## Testlər və ölçmələr

```bash
python -m pytest tests -q      # 47 test, ~1.7 s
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
4. `harmonize_colors` klassik üsuldur (LAB statistikası): ekspoziya/balans fərqini
   düzəldir, amma işıq **istiqamətini** dəyişmir (məsələn, soldan işıqlanmış üzü
   sağdan işıqlandırmır). Onun üçün neyral refiner lazımdır — `Refiner` interfeysi
   hazırdır, model isə bu modula daxil deyil.
5. Növbəti məntiqi addım: həndəsə + harmonizasiya üzərinə **aşağı denoise-lu
   diffusion refiner** (FaceID adapter + temporal attention) qoymaq — təklif #4.
   Həndəsə və rəng artıq hazır olduğu üçün refiner yalnız tekstura/işıqla məşğul olur.
6. Video üçün `TemporalSmoother` var, amma optical-flow əsaslı maska daşınması hələ yoxdur.

> Eyni şəxsin razılığı olmadan real üzlərdən istifadə etməyin. Repo-nun orijinal
> müəllifi layihəni məhz bu risklərə görə arxivləyib.
