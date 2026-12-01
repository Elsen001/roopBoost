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

## Testlər və ölçmələr

```bash
python -m pytest tests -q      # 37 test, ~1 s
```

Testlər insightface/torch/model olmadan işləyir: üzlər kanonik şablondan sintez olunur,
FLAME isə kiçik saxta `.npz` ilə yoxlanılır. Yoxlanılanlar: miqyas/fırlanma invariansı,
TPS-in kontrol nöqtələrində dəqiqliyi, similarity proyeksiyası (nəticədə miqyas
dəyişmir), `strength` monotonluğu, yerdəyişmə limiti, kadrlararası hamarlama,
pipeline və CLI axını.

Performans (bu maşında, tək nüvə, numpy):

| ölçü | plan | warp | cəmi |
|---|---|---|---|
| 512×512 | 35 ms | 47 ms | **~83 ms/kadr** |
| 1024×1024 | 36 ms | 113 ms | **~148 ms/kadr** |

## Limitlər və növbəti addımlar

1. **Həcm yoxdur.** Yalnız piksel redistribusiyası; real həcm dəyişikliyi üçün
   diffuziya əsaslı inpainting lazımdır (orijinal təklif #1/#4).
2. **68 nöqtə tələbi.** `insightface buffalo_l` paketi `landmark_2d_106` verir, 68 yox.
   Yanlış 106→68 xəritəsi çənə ölçmələrini səssizcə korlayardı, ona görə modul
   xəta verir və `CallableProvider` ilə başqa detector təklif edir.
3. **FLAME landmark uyğunluğu** `landmark_embedding` olmadıqda təqribidir.
4. Növbəti məntiqi addım: bu həndəsi normallaşmanın üzərinə **aşağı denoise-lu
   diffusion refiner** (FaceID adapter + temporal attention) qoymaq — yəni təklif #4.
   Həndəsə artıq hazır olduğu üçün refiner yalnız tekstura/işıqla məşğul olur.
5. Video üçün `smooth_plans` var, amma optical-flow əsaslı maska daşınması hələ yoxdur.

> Eyni şəxsin razılığı olmadan real üzlərdən istifadə etməyin. Repo-nun orijinal
> müəllifi layihəni məhz bu risklərə görə arxivləyib.
