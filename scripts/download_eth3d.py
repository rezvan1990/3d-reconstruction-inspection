"""Download the two ETH3D training scenes used by the evaluation.

delivery_area is the low-resolution rig (many views). pipes is the DSLR set.
Ground truth is the scan_eval archive, which includes the Meshlab alignment.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

FILES = {
    "delivery_area_rig_undistorted.7z": "https://www.eth3d.net/data/delivery_area_rig_undistorted.7z",
    "delivery_area_rig_scan_eval.7z": "https://www.eth3d.net/data/delivery_area_rig_scan_eval.7z",
    "pipes_dslr_undistorted.7z": "https://www.eth3d.net/data/pipes_dslr_undistorted.7z",
    "pipes_dslr_scan_eval.7z": "https://www.eth3d.net/data/pipes_dslr_scan_eval.7z",
}


def main() -> None:
    dest = Path("data/eth3d")
    dest.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        path = dest / name
        if path.is_file() and path.stat().st_size > 0:
            print("have", path)
            continue
        print("get", url)
        urllib.request.urlretrieve(url, path)
        print("wrote", path, path.stat().st_size)


if __name__ == "__main__":
    main()
