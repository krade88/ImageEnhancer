# Пример 3: 480p → 4K (старый мультфильм, DVD-подобный источник)

**Источник (легальный):** «Superman: The Mechanical Monsters» (1941, Fleischer Studios),
общественное достояние в США, файл с [Internet Archive](https://archive.org/details/superman_the_mechanical_monsters)
(`superman_the_mechanical_monsters.mpeg`). Фрагмент 20 с (~70–90 с): 720×480, MPEG-2,
**interlaced `bb`**, 29.97 fps, **SAR 8:9 / DAR 4:3**, AC3.

**Результат:** 3240×2160, SAR 8:9 → корректный дисплей **2880×2160 (4:3, 2160p)**,
HEVC 10-bit (yuv420p10le), 29.97 fps, AAC, 12.7 МБ (~5 Мбит/с). Время обработки: **95 с** на RTX 4070
(деинтерлейс → animevideov3 ×4 → доводка в ffmpeg → libx265 medium CRF 19).

## Команда

```powershell
ImageEnhancerCLI.exe enhance superman_scene_480p.mkv `
  --video-profile anime-old --video-target 4k
```

GUI: профиль «Старое аниме (480p, DVD/рипы)», «Цель: 4K (2160p)».

## Что происходит

1. `idet` по первым 25 с: `Repeated Fields: 0`, `BFF: 297` → настоящий **interlaced**, а не телесин;
   выбран `bwdif=mode=send_frame` + мягкий `hqdn3d=1.2:1.2:4:4` (без выброса кадров, 29.97 fps).
2. `realesr-animevideov3-x4` (fp16, DirectML, тайл 288, автоподбор) даёт 2880×1920 пикселей
   с анаморфной геометрией исходника.
3. Доводка до 3240×2160 и перевод в yuv420p10le делает **swscale ffmpeg** за один проход
   (`scale=3240:2160:flags=lanczos:out_color_matrix=bt709:out_range=tv`); SAR 8:9 сохраняется
   через `setsar=8/9`, поэтому дисплейный размер — 2880×2160 (4:3), без растяжения.
4. x265 medium, CRF 19, 10-bit; звук AAC скопирован.

## Сравнения (лева: исходник 480i → справа: 4K)

![Супермен: исходник 480i | результат 4K](compare_superman.png)

![Злодей: исходник 480i | результат 4K](compare_villain.png)

Оба кадра приведены к одному дисплейному размеру 1280×960 (4:3). Видно устранение «гребёнки»
через деинтерлейс, более чистые контуры и градиенты, меньше цветного шума.

## Нативный кроп 4K (800×600, без уменьшения)

![Кроп 4K: Супермен](crop_native_4k_superman.png)

![Кроп 4K: злодей](crop_native_4k_villain.png)

## Демо-видео

Готовый 20-секундный клип 4K приложен к [релизу v0.5.0](https://github.com/krade88/ImageEnhancer/releases/tag/v0.5.0)
(`superman_scene_4k.mkv`). Исходный фрагмент — `source_frame_480i.png` (720×480, SAR 8:9).

## Примечание о 4K

Из 95 с основное время (~70 с) занимает CPU-кодирование **x265 4K 10-bit**; GPU-инференс и
деинтерлейс — единицы секунд. На полный 10-минутный эпизод 4K-кодирование на CPU может занять
десятки минут-часы; это главный практический лимит режима 4K на текущий момент.
