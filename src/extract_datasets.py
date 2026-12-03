from pathlib import Path
import zipfile
import subprocess
import shutil


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
EXTRACTED_DIR = PROJECT_ROOT / "data" / "extracted"


def find_7zip():
    """
    Find 7-Zip executable on Windows.
    """
    possible_paths = [
        Path(r"C:\Program Files\7-Zip\7z.exe"),
        Path(r"C:\Program Files (x86)\7-Zip\7z.exe"),
    ]

    for path in possible_paths:
        if path.exists():
            return path

    return shutil.which("7z")


def extract_zip(archive, destination):
    """
    Extract ZIP archive using Python's built-in zipfile.
    """
    print(f"[ZIP] Extracting: {archive.name}")

    with zipfile.ZipFile(archive, "r") as zip_ref:
        zip_ref.extractall(destination)

    print(f"[OK] Extracted to: {destination}")


def extract_rar(archive, destination):
    """
    Extract RAR archive using 7-Zip.
    """
    seven_zip = find_7zip()

    if seven_zip is None:
        raise RuntimeError(
            "7-Zip was not found. Install 7-Zip first."
        )

    print(f"[RAR] Extracting: {archive.name}")

    destination.mkdir(parents=True, exist_ok=True)

    result = subprocess.run(
        [
            str(seven_zip),
            "x",
            str(archive),
            f"-o{destination}",
            "-y",
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError(
            f"Failed to extract {archive.name}"
        )

    print(f"[OK] Extracted to: {destination}")


def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Raw directory not found: {RAW_DIR}"
        )

    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)

    archives = sorted(
        [
            file
            for file in RAW_DIR.iterdir()
            if file.suffix.lower() in [".zip", ".rar"]
        ]
    )

    if not archives:
        print("No ZIP/RAR files found in data/raw/")
        return

    print("=" * 60)
    print("Hardware Trojan Dataset Extraction")
    print("=" * 60)

    for archive in archives:

        # Each benchmark gets its own extraction directory
        destination = EXTRACTED_DIR / archive.stem

        destination.mkdir(parents=True, exist_ok=True)

        try:
            if archive.suffix.lower() == ".zip":
                extract_zip(archive, destination)

            elif archive.suffix.lower() == ".rar":
                extract_rar(archive, destination)

        except Exception as error:
            print(f"[ERROR] {archive.name}: {error}")

    print("=" * 60)
    print("Extraction process completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()