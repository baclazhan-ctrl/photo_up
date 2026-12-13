import sys
import types
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Патч совместимости для новых версий torchvision + basicsr
if "torchvision.transforms.functional_tensor" not in sys.modules:
    import torchvision.transforms.functional as _F

    _ft = types.ModuleType("torchvision.transforms.functional_tensor")
    _ft.rgb_to_grayscale = _F.rgb_to_grayscale
    sys.modules["torchvision.transforms.functional_tensor"] = _ft

import cv2
import torch
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

# Укажите имя или путь к вашему файлу прямо здесь
IMAGE_PATH = "pop_ai_4x_run1.png"
OUTPUT_DIR_NAME = "kruto"

MODEL_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    "v0.1.0/RealESRGAN_x4plus.pth"
)


def next_available_path(directory: Path, stem: str, suffix: str = ".png") -> Path:
    """Возвращает свободный путь в папке: если файл уже есть, добавляет _1, _2 и т.д."""
    candidate = directory / f"{stem}{suffix}"
    if not candidate.exists():
        return candidate

    counter = 1
    while True:
        candidate = directory / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def build_upsampler(device: torch.device, tile: int, use_fp16: bool) -> RealESRGANer:
    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=4,
    )
    return RealESRGANer(
        scale=4,
        model_path=MODEL_URL,
        model=model,
        tile=tile,
        tile_pad=10,
        pre_pad=0,
        half=use_fp16,
        device=device,
    )


def run_single_upscale(
    worker_id: int,
    img,
    src: Path,
    out_dir: Path,
    scale_factor: int,
    tile: int,
    device: torch.device,
    use_fp16: bool,
) -> Path:
    upsampler = build_upsampler(device=device, tile=tile, use_fp16=use_fp16)
    output, _ = upsampler.enhance(img.copy(), outscale=scale_factor)

    base_stem = f"{src.stem}_ai_{scale_factor}x_run{worker_id}"
    dst = next_available_path(out_dir, base_stem, suffix=".png")
    cv2.imwrite(str(dst), output)
    return dst


def upscale_parallel(
    image_path: str,
    scale_factor: int,
    parallel_runs: int,
    tile: int = 512,
) -> list[Path]:
    src = Path(image_path)
    if not src.exists():
        raise FileNotFoundError(f"Файл не найден: {src}")

    if scale_factor not in (2, 4):
        raise ValueError("Масштаб должен быть 2 или 4.")

    if parallel_runs < 1:
        raise ValueError("Количество параллельных улучшений должно быть не меньше 1.")

    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Не удалось прочитать изображение: {src}")

    out_dir = src.parent / OUTPUT_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    effective_tile = max(128, tile // parallel_runs) if parallel_runs > 1 else tile

    print(
        f"Файл: {src} | Папка сохранения: {out_dir}\n"
        f"Устройство: {device} | Масштаб: {scale_factor}x | "
        f"Параллельных потоков: {parallel_runs} | tile={effective_tile}"
    )

    saved_files: list[Path] = []
    with ThreadPoolExecutor(max_workers=parallel_runs) as executor:
        futures = [
            executor.submit(
                run_single_upscale,
                i,
                img,
                src,
                out_dir,
                scale_factor,
                effective_tile,
                device,
                use_fp16,
            )
            for i in range(1, parallel_runs + 1)
        ]

        for future in as_completed(futures):
            result_path = future.result()
            saved_files.append(result_path)
            print(f"Готово: {result_path}")

    return sorted(saved_files)


def ask_int(prompt: str, allowed: set[int] | None = None, min_val: int | None = None) -> int:
    while True:
        raw = input(prompt).strip()
        if not raw.isdigit():
            print("Введите целое число.")
            continue
        val = int(raw)
        if allowed is not None and val not in allowed:
            print(f"Выберите один из вариантов: {sorted(allowed)}")
            continue
        if min_val is not None and val < min_val:
            print(f"Значение должно быть не меньше {min_val}.")
            continue
        return val


if __name__ == "__main__":
    scale = ask_int("Выберите улучшение (2 или 4): ", allowed={2, 4})
    workers = ask_int("Сколько параллельных улучшений одной картинки запустить?: ", min_val=1)

    outputs = upscale_parallel(
        image_path=IMAGE_PATH,
        scale_factor=scale,
        parallel_runs=workers,
        tile=512,
    )
    print("\nВсе сохраненные файлы:")
    for path in outputs:
        print(" -", path)