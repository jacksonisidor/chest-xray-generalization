"""Copy the images the experiments use from our bucket to this machine.

Meant for Kaggle, where every session starts with an empty disk, but works anywhere. Only
the images src/data.py loads (PA views) are copied: about 187k for all three datasets,
roughly 15 minutes on Kaggle. Files already present are skipped, so an interrupted copy
can be rerun.

    python -m scripts.fetch_images --datasets nih chex pc

Images go to XRAY_DATA_ROOT, laid out the way src/data.py expects. Signs in with Google's
standard credentials: on Kaggle, point GOOGLE_APPLICATION_CREDENTIALS at the read-only key
first; elsewhere, an existing Google login works.
"""
import argparse
import time

import requests.adapters
from google.cloud import storage
from google.cloud.storage import transfer_manager

from src import data

PROJECT = "phys240-xray"
BUCKET = "phys240-xray-data"
PREFIX = "xray-224/"  # bucket folder holding the same layout as XRAY_DATA_ROOT


def client(workers):
    """A storage client that keeps one open connection per download thread.

    The default keeps 10, so with more threads it keeps opening and dropping connections
    (the "Connection pool is full" warnings). Downloads and sign-ins use separate
    connections, and at the start every thread signs in at once, so both get the limit.
    """
    c = storage.Client(project=PROJECT)
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
    c._http.mount("https://", adapter)
    c._http._auth_request.session.mount("https://", adapter)
    return c


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=data.DATASETS, choices=data.DATASETS)
    parser.add_argument("--workers", type=int, default=32, help="parallel downloads")
    parser.add_argument("--limit", type=int, help="copy only the first N images per dataset (quick checks)")
    args = parser.parse_args()

    # torchxrayvision won't load a dataset until its image folder exists
    for folder in data.image_folders().values():
        folder.mkdir(parents=True, exist_ok=True)

    wanted, present = [], 0
    for name in args.datasets:
        files = data.image_files(data.load_dataset(name))[:args.limit]
        missing = [f for f in files if not (data.DATA_ROOT / f).exists()]
        present += len(files) - len(missing)
        wanted += missing
        print(f"{name}: {len(files)} images, {len(missing)} to copy")

    start = time.time()
    bucket = client(args.workers).bucket(BUCKET)
    results = transfer_manager.download_many_to_path(
        bucket, wanted, destination_directory=str(data.DATA_ROOT), blob_name_prefix=PREFIX,
        max_workers=args.workers, worker_type=transfer_manager.THREAD)
    failed = [(f, r) for f, r in zip(wanted, results) if isinstance(r, Exception)]

    minutes = (time.time() - start) / 60
    print(f"copied {len(wanted) - len(failed)}, already present {present}, failed {len(failed)} "
          f"({minutes:.1f} min) into {data.DATA_ROOT}")
    if failed:
        for f, error in failed[:10]:
            print(f"  {f}: {error}")
        raise SystemExit(f"{len(failed)} images failed to copy; rerun to retry them")


if __name__ == "__main__":
    main()
