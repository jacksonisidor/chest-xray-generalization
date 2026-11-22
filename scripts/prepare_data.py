"""Shrink a folder of chest X-rays to 224x224, ready for src/data.py.

Every model we use takes 224x224 images, so we crop and resize once here instead of
keeping the full-size images (PadChest alone is about 1 TB). This is the same center crop
and resize that src/data.py applies when loading, so a shrunk image loads as almost exactly
the same model input as the original. The only difference is rounding back to whole pixel
values when saving.

    python scripts/prepare_data.py nih RAW_DIR OUT_DIR
    python scripts/prepare_data.py pc RAW_DIR OUT_DIR
    python scripts/prepare_data.py chex RAW_DIR OUT_DIR

Finds every image under RAW_DIR (in any subfolder) and writes it to OUT_DIR in the layout
torchxrayvision expects:
    nih, pc   .png files, all in one folder under their own file names
    chex      .jpg files, keeping their folders (train/patient00001/study1/view1_frontal.jpg).
              RAW_DIR is the folder that holds train/ and valid/.

Pixel values keep their original type (8-bit for NIH and CheXpert, 16-bit for PadChest),
because torchxrayvision scales them differently. CheXpert stays JPEG to match the file names
in its label file, saved at full quality so pixels change by at most 1 out of 255.

Images already in OUT_DIR are skipped, so an interrupted run can be restarted, and a dataset
can be done one downloaded piece at a time.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import skimage.io
import skimage.transform

SIZE = 224

# The brightest possible pixel value, as torchxrayvision assumes for each dataset
MAXVAL = {"nih": 255, "pc": 65535, "chex": 255}

# CheXpert is the only dataset that's JPEG and organized in folders
EXTENSION = {"nih": ".png", "pc": ".png", "chex": ".jpg"}
KEEP_FOLDERS = {"chex"}


def shrink(img, maxval, size=SIZE):
    """Center-crop to a square and resize to size x size, keeping the pixel type.

    Matches torchxrayvision's XRayCenterCrop and XRayResizer.
    """
    if img.ndim == 3:
        img = img[:, :, 0]  # a few images are saved with color channels; torchxrayvision uses the first
    h, w = img.shape
    side = min(h, w)
    top, left = h // 2 - side // 2, w // 2 - side // 2
    img = img[top:top + side, left:left + side]
    # Resizing blurs in padding around the edges. torchxrayvision resizes after rescaling
    # pixels to [-1024, 1024], where its padding of 0 is mid-gray, so we pad with mid-gray too.
    # Padding with 0 here (black) would visibly darken the outermost pixels.
    resized = skimage.transform.resize(img, (size, size), mode="constant", cval=maxval / 2, preserve_range=True)
    return np.clip(np.round(resized), 0, np.iinfo(img.dtype).max).astype(img.dtype)


def convert(src, dst, maxval):
    """Shrink one image. Returns an error message if it fails, otherwise None."""
    try:
        img = shrink(skimage.io.imread(src), maxval)
        # Write to a temporary name first, so a run that stops midway never leaves a
        # half-written file that the next run would skip
        tmp = dst.with_name(".tmp-" + dst.name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.suffix == ".jpg":
            iio.imwrite(tmp, img, quality=100)
        else:
            skimage.io.imsave(tmp, img, check_contrast=False)
        os.replace(tmp, dst)
    except Exception as e:
        return f"{src}: {e}"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=MAXVAL, help="which dataset the images are from")
    parser.add_argument("raw_dir", type=Path, help="folder with the original images (searched recursively)")
    parser.add_argument("out_dir", type=Path, help="folder to write the 224x224 images to")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel processes")
    args = parser.parse_args()

    def destination(src):
        return args.out_dir / (src.relative_to(args.raw_dir) if args.dataset in KEEP_FOLDERS else src.name)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    srcs = sorted(args.raw_dir.rglob("*" + EXTENSION[args.dataset]))
    pairs = [(s, destination(s)) for s in srcs]
    todo = [(s, d, MAXVAL[args.dataset]) for s, d in pairs if not d.exists()]
    print(f"{len(srcs)} images found, {len(srcs) - len(todo)} already done, {len(todo)} to shrink")

    failed = []
    with ProcessPoolExecutor(args.workers) as pool:
        results = pool.map(convert, *zip(*todo), chunksize=64) if todo else []
        for i, error in enumerate(results, 1):
            if error:
                failed.append(error)
                print(error, file=sys.stderr)
            if i % 5000 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} done")

    if failed:
        print(f"{len(failed)} images failed (listed above); rerun to retry them", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
