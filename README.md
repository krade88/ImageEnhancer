# ImageEnhancer

Локальное приложение для улучшения качества **фотографий** и **видео** (сериалы, старое аниме)
на видеокарте через DirectML (ONNX Runtime) с откатом на CPU. Всё считается на вашем ПК:
исходники никуда не загружаются.

- **GUI**: `ImageEnhancer.exe` — окно с drag-and-drop (фото, папки, серии), рендерер wgpu (DX12).
- **CLI**: `ImageEnhancerCLI.exe` — пакетная обработка, диагностика, загрузка моделей.

## Возможности

### Фото
| Профиль | Что делает | Модель |
|---|---|---|
| Фото (реалистичные снимки) | Апскейл ×2 / ×4, восстановление размытых и старых сканов | Real-ESRGAN x2plus / x4plus |
| Графика, текст, скриншоты | Чистые линии и читаемый текст, апскейл ×2 / ×4 | Real-ESRGAN x4plus anime_6B (×4; для ×2 — уменьшение Lanczos) |
| Манга (ч/б, скринтон) | Чистые линии, читаемая фуригана и **восстановление скринтона**; страница переводится в ч/б. ×4 (для ×2 — уменьшение Lanczos) | MangaJaNai 4x, модель подбирается по высоте страницы (1200…2048 px) и качается лениво |

- Форматы: JPEG, PNG, WebP (lossless на выходе), BMP, TIFF. Формат исходника сохраняется;
  для JPEG переносятся EXIF и ICC-профиль.
- Пакетная обработка папок с сохранением структуры.
- Защита от переполнения памяти: результат больше 260 Мп отклоняется с подсказкой выбрать ×2.

### Видео
| Профиль | Обработка | Модель |
|---|---|---|
| Старое аниме (480p, DVD/рипы) | Определение телесина/интерлейса (`idet`), IVTC (`fieldmatch+decimate`) или `bwdif`, мягкий `hqdn3d`, апскейл ×2 | Real-ESRGAN animevideov3 (веса ×4 → Lanczos ×2) |
| Аниме HD (720–1080p) | При необходимости деинтерлейс, апскейл ×2 | Real-ESRGAN animevideov3 (веса ×4 → Lanczos ×2) |
| Сериал (live-action, 720–1080p) | При необходимости деинтерлейс, апскейл ×2 | Real-ESRGAN x2plus (×2) |

- Кадры идут по пайпу ffmpeg → ONNX Runtime → ffmpeg, без выгрузки секвенций на диск.
- Кодирование: `libx265` 10-bit (yuv420p10le, BT.709); качество: «Быстро» (fast, CRF 20),
  «Баланс» (medium, CRF 19), «Максимум» (slow, CRF 18).
- **Цель видео**: ×2 от исходника (по умолчанию) или 1080p / 1440p / **4K (2160p)** по высоте
  с сохранением пропорций и SAR (анаморфный DVD 720×480 с SAR 8:9 → 3240×2160 с SAR 8:9,
  дисплей 2880×2160 4:3 без растяжения).
- Звук, субтитры, вложения (шрифты) и метаданные исходника копируются в итоговый **MKV**
  (`mov_text`-субтитры конвертируются в SRT).
- Сегментная обработка (~60 с на сегмент) с докачкой: после прерывания готовые сегменты
  переиспользуются (теряется не больше минуты). Крупный сегмент уменьшает число перезапусков x265
  и даёт более стабильный rate-control. Служебные файлы — в `%LOCALAPPDATA%\ImageEnhancer\work`,
  после успеха удаляются.
- Пауза/отмена в GUI, прогресс по кадрам/сегментам.

### Общее
- Результаты: подпапка `enhanced/` рядом с исходником; для папки — `enhanced/` с сохранением
  относительных путей. Оригиналы не изменяются.
- Существующие результаты по умолчанию пропускаются (есть флаг/чекбокс перезаписи).
- Модели скачиваются один раз при первом запуске (GitHub Releases, тег `models-v1`) с проверкой
  SHA-256 в `%LOCALAPPDATA%\ImageEnhancer\models`.
- Тайловый апскейл с перекрытием 16 px и фиксированным размером тайла (DirectML перекомпилирует
  граф под новую форму, поэтому постоянная форма входа заметно быстрее).
- **Оптимизации без потери качества (v0.3.0–0.4.0):**
  - **fp16-версии моделей Real-ESRGAN** (x2plus, x4plus, anime_6B, animevideov3) — теперь все
    модели, как и MangaJaNai, в float16: вес вдвое меньше (67→34 МБ, 17.9→9 МБ, 2.5→1.3 МБ),
    тайл на DirectML быстрее в 1.5–2× (x2plus 49→33 мс, x4plus 229→121 мс, anime_6B 79→41 мс,
    animevideov3 12.7→6.3 мс при 320×320). Качество: PSNR к fp32 59–69 дБ (визуально
    неотличимо), fp16-выход пишется в u8 напрямую без промежуточного `Vec<f32>`, CPU-фолбэк
    работает через Cast-узлы. Конвертация: `scripts/convert_models_fp16.py`
    (onnxconverter-common + `Resize` в fp32);
  - таблицы преобразования fp16↔u8 (`f16→u8` на 65 536 значений, `u8→f16` на 256): вход и выход
    тайлов пишутся без попиксельных конвертаций fp16→fp32→u8 (заметно на больших ×4-тайлах);
  - сегмент видео увеличен с 10 до 60 с: меньше запусков ffmpeg/x265 и стабильнее rate-control,
    докачка после прерывания теряет не больше минуты;
  - сохранение **SAR** анаморфных DVD (8:9 и др.) и доводка кадра до целевого размера через
    `swscale` ffmpeg (SIMD/потоки) вместо однопоточного Lanczos в Rust: 480p→4K ускорилось
    почти в 4 раза (477→120 с на 20-секундном клипе);
  - входная форма тайла фиксируется через `dimension_override` ONNX Runtime (`height`/`width` =
    размер тайла): DirectML не пересобирает ядра под каждую форму — +5–22% к скорости тайла и
    резко короче первый инференс; выходные измерения моделей переименованы в `out_height/out_width`
    (`scripts/patch_onnx_dims.py`), результаты побитово совпадают с динамическими моделями;
  - **автоподбор размера тайла** (`tile = 0` по умолчанию; `--tile 0` в CLI): из набора 160…512 px
    выбирается тайл с минимальной суммарной площадью обрабатываемых квадратов с учётом перекрытия —
    на 10–40% меньше лишних вычислений на краях (например, 836×1200 → 480, 1080p → 416,
    640×480 → 192, 320×240 → 352); качество не меняется (SSIM 0.9996 к старой сетке тайлов);
  - кэш сессий по паре (модель, тайл) с LRU-лимитом 4 сессии (защита VRAM в пакетном режиме);
  - быстрый пропуск повторного SHA-256: после проверки рядом с моделью пишется маркер
    `<модель>.onnx.sha256`, при следующих запусках 34–67 МБ не перехешируются.
- Уменьшение ×4→×2 (профили «Графика»/«Манга» и аниме-видео) выполняется **в линейном свете**
  (sRGB → linear → усреднение 2×2 → sRGB): тон скринтона получается точнее, а растровые точки —
  чище, без «муара» и потемнения, которые даёт ресемплинг в sRGB (идея из MangaJaNaiGUI / ReLine).
- Лог GUI: `%LOCALAPPDATA%\ImageEnhancer\ImageEnhancer.log`.

## Примеры

### Пример 1: страница с выраженным скринтоном

Апскейл страницы манги: 764×1200 → 3056×4800. Исходник и все результаты лежат в
[`examples/manga-upscale/`](examples/manga-upscale/README.md).

**Профиль «Манга (ч/б, скринтон)» — MangaJaNai 4x-1200p (≈4.5 с на RTX 4070, fp16/DirectML):**
линии и фуригана чистые, а растровые точки скринтона восстановлены в регулярный рисунок.

| Оригинал (764×1200) | Результат ×4, профиль «Манга» — MangaJaNai (3056×4800) |
|---|---|
| ![Оригинал](examples/manga-upscale/original.jpg) | ![Результат ×4, MangaJaNai](examples/manga-upscale/x4_manga_mangajanai.jpg) |

Сравнение фрагментов (слева направо: оригинал ×4; Real-ESRGAN anime_6B; Real-ESRGAN x4plus; **MangaJaNai**):

![Сравнение: текст и волосы](examples/manga-upscale/compare4_text.png)

![Сравнение: скринтон, лицо, повязка](examples/manga-upscale/compare4_tone.png)

На этих фрагментах видно разницу подходов:

- **anime_6B** («Графика») — линии чистые, но скринтон превращается в ровный серый;
- **x4plus** («Фото») — скринтон сохраняет, но вместе с ним усиливает JPEG-шум и «рябь»;
- **MangaJaNai** («Манга») — чистит линии/текст и заново рисует ровные регулярные точки тона.

Другие варианты для этой же страницы:
[`x4_manga_mangajanai.jpg`](examples/manga-upscale/x4_manga_mangajanai.jpg),
[`x4_photo_x4plus.jpg`](examples/manga-upscale/x4_photo_x4plus.jpg),
[`x4_graphics_anime6b.jpg`](examples/manga-upscale/x4_graphics_anime6b.jpg),
[`x2_graphics_anime6b.jpg`](examples/manga-upscale/x2_graphics_anime6b.jpg) (1528×2400).

Модели MangaJaNai — **CC BY-NC 4.0** (только некоммерческое использование, атрибуция
the-database и Lolle2000la); подробности в [`models/README.txt`](models/README.txt).

### Пример 2: манга с восстановлением скринтона (сверка с референсом)

Страница 836×1200 → **3344×4800** (×4, RTX 4070). Исходник, результаты, референс и подробные
подписи — в [`examples/manga2-upscale/`](examples/manga2-upscale/README.md).

Лучший прогон сохранён как [`examples/manga2-upscale/прогон.jpg`](examples/manga2-upscale/прогон.jpg)
(профиль «Манга» ×4, 3344×4800, 4.8 с).

Ориентир — [`reference.jpg`](examples/manga2-upscale/reference.jpg) (1093×1568): та же страница
из источника лучшего качества с настоящим скринтоном. В исходном JPEG 836×1200 растр был «смыт»
сжатием; по SSIM к референсу **MangaJaNai даёт 0.91–0.93**, тогда как оригинал и anime_6B/x4plus —
0.45–0.75. Итог: **для манги рекомендуется профиль «Манга» (MangaJaNai)** — он восстанавливает
растр, как в эталоне; anime_6B и x4plus оставляют гладкий серый и с референсом не совпадают.

| Оригинал (836×1200) | «Манга» — MangaJaNai (4.9 с) | «Графика» — anime_6B (2.4 с) | «Фото» — x4plus (5.6 с) |
|---|---|---|---|
| ![Оригинал](examples/manga2-upscale/original.jpg) | ![MangaJaNai: скринтон восстановлен, как в референсе](examples/manga2-upscale/x4_manga_mangajanai.jpg) | ![anime_6B: гладкие градиенты без скринтона](examples/manga2-upscale/x4_graphics_anime6b.jpg) | ![x4plus: гладкие градиенты и шум](examples/manga2-upscale/x4_photo_x4plus.jpg) |
| Исходник (растр смыт JPEG) | **Рекомендуется:** линии и текст чистые, скринтон восстановлен — совпадает с референсом (SSIM 0.91–0.93) | Линии чистые, но скринтон заменён гладким серым — не совпадает с эталоном (SSIM 0.45–0.73) | Сохраняет исходную текстуру, но растр не восстанавливает и добавляет шум (SSIM 0.45–0.73) |

![Референс | оригинал | anime_6B | x4plus | MangaJaNai — лицо проводника](examples/manga2-upscale/vs_ref_conductor_face.png)

*Сверка с референсом (слева направо): референс → оригинал → anime_6B → x4plus → MangaJaNai.
Только MangaJaNai воспроизводит скринтон эталона.*

Сравнение фрагментов (слева направо: **оригинал → anime_6B → x4plus → MangaJaNai**):

![Кепка проводника и лицо: оригинал | anime_6B | x4plus | MangaJaNai](examples/manga2-upscale/compare_conductor.png)

*Кепка проводника: у anime_6B ровный серый и чистые линии; x4plus сохраняет фактуру, но
добавляет шум; MangaJaNai рисует крупные регулярные точки скринтона.*

![Волосы со спины и текст: оригинал | anime_6B | x4plus | MangaJaNai](examples/manga2-upscale/compare_middle.png)

*Волосы и пиджак: anime_6B/x4plus сохраняют гладкий градиент, MangaJaNai заменяет его плотной
сеткой точек.*

![Причёска и плечо: оригинал | anime_6B | x4plus | MangaJaNai](examples/manga2-upscale/compare_bottom.png)

*Серые участки: у MangaJaNai они залиты Halftone-точками, у anime_6B — гладкие.*

Вся страница (уменьшено до 836×1200): **оригинал | anime_6B | MangaJaNai**:

![Вся страница: оригинал | anime_6B | MangaJaNai](examples/manga2-upscale/compare_full_original_graphics_manga.png)

### Пример 3: 480p → 4K (старый мультфильм, DVD 720×480)

Легальный источник: «Superman: The Mechanical Monsters» (1941, Fleischer Studios, public domain US,
[Internet Archive](https://archive.org/details/superman_the_mechanical_monsters)) — 720×480,
MPEG-2 interlaced (`bb`), SAR 8:9 / DAR 4:3. Профиль «Старое аниме» → `bwdif` + `hqdn3d` +
animevideov3 ×4 → 3240×2160 SAR 8:9 (дисплей **2880×2160, 4:3**), HEVC 10-bit, 95 с на 20 с.
Подробности и демо-клип 4K — в [`examples/480p-to-4k/`](examples/480p-to-4k/README.md).

![480p 4:3 исходник | результат 4K](examples/480p-to-4k/compare_superman.png)

*Деинтерлейс убирает «гребёнку», контуры и градиенты становятся чище; пропорции 4:3 сохранены.*

## Требования

- Windows 10 1903+ / Windows 11, x64.
- GPU с DirectX 12 (проверено на RTX 4070). CUDA-тулкит не нужен: используется DirectML.
- `ffmpeg` и `ffprobe` в `PATH` (проверено на ffmpeg 9.0.1 full build; нужна сборка с `libx265`
  и 10-bit).
- Для сборки: Rust stable (MSVC) + Visual Studio Build Tools (C++). Проверено на rustc 1.100.1.

## Сборка

```powershell
cargo build --release
```

Бинарники: `target\release\ImageEnhancer.exe`, `target\release\ImageEnhancerCLI.exe`.
`build.rs` сам копирует рядом с ними `onnxruntime.dll`, `onnxruntime_providers_shared.dll`,
`DirectML.dll` из папки `runtime/` и встраивает иконку/метаданные exe.

Упаковка готового дистрибутива (zip с exe, CLI, DLL и README):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\package.ps1
```

Результат — `dist\ImageEnhancer-v0.1.0-win64.zip` (≈26 МБ).

- `runtime/onnxruntime.dll` — официальная DirectML-сборка ONNX Runtime 1.24.4 (NuGet
  `Microsoft.ML.OnnxRuntime.DirectML`), загружается динамически (`ort` features `load-dynamic`,
  `api-24`, `directml`). Причина: статическая сборка `ort` требует нового MSVC STL.
- `runtime/DirectML.dll` — DirectML 1.15.4 (NuGet `Microsoft.AI.DirectML`); системная
  `DirectML.dll` в Windows 10 22H2 слишком старая и даёт `DXGI_ERROR_UNSUPPORTED`.

## Использование

### GUI
Запустите `ImageEnhancer.exe`, перетащите фото/папки/видео в окно (или «Добавить файлы…» /
«Добавить папку…»), выберите профили и нажмите «Старт».

### CLI
```powershell
# Папка со старым аниме (профиль видео по умолчанию — «Старое аниме»)
ImageEnhancerCLI.exe enhance "D:\Anime\Season1"

# Фото: апскейл ×4 реалистичной моделью
ImageEnhancerCLI.exe enhance "D:\Photos" --photo-profile photo --photo-scale 4

# Скриншоты/графика: ×2 через anime_6B с уменьшением
ImageEnhancerCLI.exe enhance "D:\Shots" --photo-profile graphics --photo-scale 2

# Live-action сериал, максимальное качество
ImageEnhancerCLI.exe enhance "D:\Show\S01E01.mkv" --video-profile live-action --video-quality max

# Только посмотреть список задач
ImageEnhancerCLI.exe enhance "D:\Anime\Season1" --dry-run

# Диагностика (ffmpeg, модели, DirectML) и загрузка моделей
ImageEnhancerCLI.exe doctor
ImageEnhancerCLI.exe models          # базовые модели (фото/видео)
ImageEnhancerCLI.exe models --all    # + все 7 корзин MangaJaNai (~226 МБ)


# Манга: профиль MangaJaNai, масштаб ×4
ImageEnhancerCLI.exe enhance "D:\Manga" --photo-profile manga --photo-scale 4

# 480p → 4K (старый DVD-мультфильм/аниме)
ImageEnhancerCLI.exe enhance "D:\Anime\ep01.mkv" --video-profile anime-old --video-target 4k
```

Настройки GUI/CLI хранятся в `%LOCALAPPDATA%\ImageEnhancer\settings.toml`; CLI-флаги
переопределяют их на один запуск. Размер тайла по умолчанию — `0` (автоподбор под кадр);
`--tile N` задаёт фиксированный тайл вручную.

## Производительность (RTX 4070, DirectML, тайл 320)

| Сценарий | Время (v0.4.1) | Было (v0.2.1) |
|---|---|---|
| Фото 960×540 → 1920×1080 (x2plus) | ~1.6 с (включая загрузку модели) | ~1.7 с |
| Фото 1920×1080 → 3840×2160 (x2plus) | **~2.2 с** | ~3.3 с |
| Фото 960×540 → 3840×2160 (x4plus) | **~2.4 с** | ~3.4 с |
| Фото 320×240 → 1280×960 (anime_6B) | **~0.8 с** | ~0.9 с |
| Видео 320×240, 288 кадров → ×2 (animevideov3) | **~4.4–4.6 с** | ~19 с |
| Манга 836×1200 → 3344×4800 (MangaJaNai 1200p, fp16) | **~4.1 с** | ~4.8 с |
| Видео 720×480 (480i) → 4K, 20 с (`--video-target 4k`) | **~95–120 с** (x265 4K доминирует) | — |

Per-tile на DirectML (fp16, тайл 320×320): x2plus ~33 мс, x4plus ~121 мс, anime_6B ~41 мс,
animevideov3 ~6.3 мс, MangaJaNai ~180 мс (fp16 и раньше).
Оценка для серий (одна 4070, ориентировочно): 480p-аниме — ~25–40 мин на эпизод (GPU-часть);
live-action 1080p→4K — ~8–10 ч на эпизод; 1080p-аниме — GPU-часть вдвое быстрее, итог зависит
от времени кодирования x265. Для 4K-сериалов разумнее запускать на ночь. Дальнейшие резервы —
TensorRT (~×1.7 для MangaJaNai, но +~3 ГБ рантайма, см. исследования) или более лёгкие модели
(SPAN 2x, PurePhoto-compact) с компромиссом по качеству.

## Модели

| Файл | Масштаб | Назначение |
|---|---|---|
| `realesrgan_x2plus.onnx` (fp16) | ×2 | фото, live-action видео |
| `realesrgan_x4plus.onnx` (fp16) | ×4 | фото |
| `realesrgan_x4plus_anime_6b.onnx` (fp16) | ×4 | графика/текст/иллюстрации |
| `realesr-animevideov3-x4.onnx` (fp16) | ×4 → выход ×2 | аниме-видео (официальные веса только ×4) |
| `4x_MangaJaNai_<bucket>p_V1_ESRGAN_*.onnx` (7 шт.: 1200…2048) | ×4 (fp16) | манга, профиль «Манга»; качается лениво только нужная по высоте страницы корзина |

Веса Real-ESRGAN: [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD-3-Clause);
архитектуры RRDBNet/SRVGGNetCompact — basicsr (Apache-2.0). Экспорт в ONNX: `scripts/export_onnx.py`
(самодостаточный, с авто-скачиванием и проверкой весов). Веса MangaJaNai:
[the-database/MangaJaNai](https://github.com/the-database/MangaJaNai), ONNX-конверсия fp16 —
[Lolle2000la](https://github.com/Lolle2000la/MangaJaNai/releases/tag/v3.0.0-onnx), файлы
раздаются через [komi-kun/komi-kun-upscale-models](https://github.com/komi-kun/komi-kun-upscale-models/releases/tag/upscale-models-v1)
(лицензия **CC BY-NC 4.0** — некоммерческое использование, атрибуция обязательна).

Манифест с размерами, SHA-256, типом данных (`dtype: f16`) и URL вшит в бинарник из
`models/manifest.json`; базовые модели раздаются через GitHub Releases (тег `models-v1`).

## Тесты

```powershell
cargo test --lib --release
```

18 unit-тестов: целостность манифеста моделей, выбор корзины MangaJaNai по высоте страницы,
сериализация настроек, автоподбор размера тайла и целевых размеров видео (1080p/1440p/4K),
согласованность f16-LUT, даунскейл в линейном свете
(шахматка/плоские цвета/края), разбор fps/idet, экранирование путей concat, выбор фильтров по
профилю, сбор задач из файлов/папок, пропуск готовых файлов, флаги отмены/паузы.

## Структура проекта

```
src/config.rs      настройки, пути, манифест моделей
src/models.rs      скачивание/проверка моделей (SHA-256)
src/inference.rs   ONNX Runtime (DirectML/CPU), тайловый апскейл, кэш моделей
src/photo.rs       фото-пайплайн (форматы, EXIF/ICC, апскейл)
src/video.rs       ffprobe/idet, фильтры IVTC/деинтерлейс/denoise, сегменты, x265, мукс MKV
src/pipeline.rs    очередь задач, раннер, события для GUI/CLI
src/gui.rs         egui/eframe-интерфейс
src/main.rs        GUI-точка входа (windows_subsystem)
src/bin/cli.rs     ImageEnhancerCLI
build.rs           копирование runtime-DLL, иконка/метаданные exe
runtime/           onnxruntime.dll (DirectML), DirectML.dll, лицензия ONNX Runtime
models/            manifest.json, README.txt (веса .onnx — в Releases, не в git)
scripts/           export_onnx.py, make_icon.py
```

## Известные ограничения

- Восстановление лиц (GFPGAN/CodeFormer) в интерфейсе отключено (чекбокс-заглушка): нужна
  детекция и выравнивание лиц; ONNX-модель GFPGAN 1.4 найдена и проверена, но не интегрирована.
- Видео-апскейл на DirectML медленный для 1080p→4K (см. «Производительность»).
- Для фото переносятся метаданные только JPEG (EXIF/ICC); PNG/WebP сохраняются без метаданных.
- WebP на выходе всегда lossless (в `image` 0.25 нет lossy-энкодера).
- Переменная `IE_FFMPEG`/`IE_FFPROBE` позволяет указать путь к ffmpeg/ffprobe; `IE_ORT_DLL` — к
  onnxruntime.dll.

## Лицензия

MIT (код). ONNX Runtime — MIT (см. `runtime/ONNXRUNTIME_LICENSE.txt`), DirectML — по лицензии
Microsoft. Веса Real-ESRGAN — BSD-3-Clause. Веса MangaJaNai — CC BY-NC 4.0 (только
некоммерческое использование; атрибуция: the-database — веса, Lolle2000la — ONNX-конверсия);
они не входят в поставку и скачиваются по запросу пользователя.
