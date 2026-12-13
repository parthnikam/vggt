
import argparse
from pathlib import Path

import numpy as np
import torch

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="intrinsics.npz")
    parser.add_argument("--max_images", type=int, default=5, help="Maximum number of images to load for intrinsics extraction (default: 5). Use -1 to load all images.")
    args = parser.parse_args()

    image_dir = Path(args.input)

    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )

    # Apply maximum image limit if specified (default is 5, -1 means no limit)
    if args.max_images is not None and args.max_images != -1:
        image_paths = image_paths[:args.max_images]

    if not image_paths:
        raise RuntimeError("No images found.")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        dtype = (
            torch.bfloat16
            if torch.cuda.get_device_capability()[0] >= 8
            else torch.float16
        )
    else:
        dtype = torch.float32

    print(f"Loading {len(image_paths)} images...")

    images = load_and_preprocess_images(
        [str(p) for p in image_paths]
    ).to(device)

    print("Loading VGGT...")
    model = VGGT.from_pretrained("facebook/VGGT-1B")
    model = model.to(device).eval()

    print("Running inference...")

    with torch.inference_mode():
        if device == "cuda":
            with torch.autocast("cuda", dtype=dtype):
                predictions = model(images)
        else:
            predictions = model(images)

        extrinsic, intrinsic = pose_encoding_to_extri_intri(
            predictions["pose_enc"],
            images.shape[-2:]
        )

    # Remove batch dimension and move to CPU.
    intrinsic = intrinsic[0].float().cpu().numpy()
    extrinsic = extrinsic[0].float().cpu().numpy()

    for i, path in enumerate(image_paths):
        K = intrinsic[i]

        print(f"\n{path.name}")
        print(K)
        print(f"fx: {K[0, 0]:.2f}")
        print(f"fy: {K[1, 1]:.2f}")
        print(f"cx: {K[0, 2]:.2f}")
        print(f"cy: {K[1, 2]:.2f}")

    np.savez(
        args.output,
        filenames=np.array([p.name for p in image_paths]),
        intrinsics=intrinsic,
        extrinsics=extrinsic,
    )

    print(f"\nSaved predictions to {args.output}")


if __name__ == "__main__":
    main()

