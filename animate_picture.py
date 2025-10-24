import os
import sys
import urllib.request

import imageio
from skimage import img_as_ubyte

try:
    import torch  # noqa: F401  # torch is required by first-order-model
except ImportError:  # pragma: no cover
    print("PyTorch must be installed in the active environment.")
    sys.exit(1)

from demo import load_checkpoints, make_animation

SOURCE_IMAGE_PATH = "data/source.jpg"
DRIVING_VIDEO_PATH = "data/driving.mp4"
CHECKPOINT_PATH = "checkpoints/vox-cpk.pth.tar"
CHECKPOINT_URL = "https://www.dropbox.com/s/9w3a9w4cqm4f7xq/vox-cpk.pth.tar?dl=1"
CONFIG_PATH = "config/vox-256.yaml"
OUTPUT_PATH = "output.mp4"

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("data", exist_ok=True)


def download_file(url: str, destination: str) -> None:
    """Download a file from ``url`` into ``destination`` if it does not exist."""
    if os.path.exists(destination):
        return

    print(f"🔽 Downloading pretrained model weights to {destination}...")
    try:
        with urllib.request.urlopen(url) as response, open(destination, "wb") as file:
            file.write(response.read())
    except Exception as exc:  # pragma: no cover - network failure reporting
        raise RuntimeError(f"Failed to download file from {url}: {exc}") from exc


def validate_inputs() -> None:
    """Ensure that source image and driving video exist."""
    missing = [
        path
        for path in (SOURCE_IMAGE_PATH, DRIVING_VIDEO_PATH)
        if not os.path.exists(path)
    ]
    if missing:
        joined = ", ".join(missing)
        raise FileNotFoundError(
            f"Required input file(s) not found: {joined}. Place them in the data/ directory."
        )


def main() -> None:
    download_file(CHECKPOINT_URL, CHECKPOINT_PATH)

    validate_inputs()

    print("⏳ Loading model...")
    generator, kp_detector = load_checkpoints(
        config_path=CONFIG_PATH,
        checkpoint_path=CHECKPOINT_PATH,
    )

    print("🎬 Reading inputs...")
    source_image = imageio.imread(SOURCE_IMAGE_PATH)
    driving_video = imageio.mimread(DRIVING_VIDEO_PATH, memtest=False)

    print("✨ Animating...")
    predictions = make_animation(
        source_image,
        driving_video,
        generator,
        kp_detector,
        relative=True,
    )

    imageio.mimsave(
        OUTPUT_PATH,
        [img_as_ubyte(frame) for frame in predictions],
        fps=30,
    )

    print(f"✅ Done! Output saved as: {OUTPUT_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"❌ Animation failed: {error}")
        sys.exit(1)
