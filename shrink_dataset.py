from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resize a dataset into smaller grayscale images for training."
    )
    parser.add_argument("--input", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("dataset_small"))
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--quality", type=int, default=75, help="JPEG quality 1-95.")
    parser.add_argument(
        "--format",
        choices=["jpg", "png"],
        default="jpg",
        help="Output image format.",
    )
    return parser.parse_args()


def convert_image(
    source_path: Path,
    target_path: Path,
    width: int,
    height: int,
    output_format: str,
    quality: int,
) -> None:
    with Image.open(source_path) as image:
        resized = image.convert("L").resize((width, height))
        target_path.parent.mkdir(parents=True, exist_ok=True)

        if output_format == "jpg":
            resized.save(target_path, format="JPEG", quality=quality, optimize=True)
        else:
            resized.save(target_path, format="PNG", optimize=True)


def main() -> None:
    args = parse_args()
    image_paths = [path for path in args.input.rglob("*") if path.is_file()]
    if not image_paths:
        raise FileNotFoundError(f"No images found under {args.input}")

    converted = 0
    for source_path in image_paths:
        relative_dir = source_path.parent.relative_to(args.input)
        target_name = f"{source_path.stem}.{args.format}"
        target_path = args.output / relative_dir / target_name
        convert_image(
            source_path=source_path,
            target_path=target_path,
            width=args.width,
            height=args.height,
            output_format=args.format,
            quality=args.quality,
        )
        converted += 1

    print(f"Converted {converted} images into {args.output}")


if __name__ == "__main__":
    main()
