
from pathlib import Path
from urllib.request import Request, urlopen
import tarfile
import shutil
import sys


PROJECT_ROOT = Path(__file__).resolve().parent

DOWNLOAD_DIR = PROJECT_ROOT / "dataset" / "downloads"
AUDIO_DIR = PROJECT_ROOT / "dataset" / "audio"

ARCHIVE = DOWNLOAD_DIR / "train-clean-100.tar.gz"

URL = (
    "https://www.openslr.org/resources/12/"
    "train-clean-100.tar.gz"
)

CHUNK_SIZE = 1024 * 1024  # 1 MB


def download_dataset():

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    if ARCHIVE.exists():
        print("Archive already exists:", ARCHIVE)
        print("Skipping download.")
        return

    free_space = shutil.disk_usage(PROJECT_ROOT).free

    required_space = 20 * 1024**3

    if free_space < required_space:
        raise RuntimeError(
            "Please free at least 20 GB of disk space "
            "before downloading and extracting."
        )

    print("Downloading LibriSpeech train-clean-100...")
    print("Download size is approximately 6.3 GB.")

    request = Request(
        URL,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    downloaded = 0

    try:
        with urlopen(request, timeout=60) as response:

            total = response.headers.get("Content-Length")
            total = int(total) if total else None

            with open(ARCHIVE, "wb") as file:

                while True:

                    chunk = response.read(CHUNK_SIZE)

                    if not chunk:
                        break

                    file.write(chunk)
                    downloaded += len(chunk)

                    if total:
                        percent = downloaded / total * 100

                        print(
                            f"\rDownloaded: "
                            f"{downloaded / 1024**3:.2f} GB "
                            f"({percent:.1f}%)",
                            end=""
                        )

        print("\nDownload completed.")

    except Exception:
        if ARCHIVE.exists():
            ARCHIVE.unlink()

        raise


def extract_dataset():

    expected_folder = (
        AUDIO_DIR / "LibriSpeech" / "train-clean-100"
    )

    if expected_folder.exists() and any(
        expected_folder.rglob("*.trans.txt")
    ):
        print("Dataset already extracted.")
        return

    if not ARCHIVE.exists():
        raise FileNotFoundError(
            "Dataset archive not found. "
            "Run the download step first."
        )

    print("Extracting dataset...")
    print("This may take some time.")

    with tarfile.open(ARCHIVE, "r:gz") as archive:

        # Python 3.12 supports the safe data extraction filter.
        archive.extractall(
            path=AUDIO_DIR,
            filter="data"
        )

    if not expected_folder.exists():
        raise RuntimeError(
            "Extraction finished, but the expected "
            "LibriSpeech folder was not found."
        )

    print("Extraction completed.")
    print("Dataset location:", expected_folder)


if __name__ == "__main__":

    try:
        download_dataset()
        extract_dataset()

        print("\nLibriSpeech setup completed.")

    except Exception as error:
        print("\nERROR:", error)
        sys.exit(1)
