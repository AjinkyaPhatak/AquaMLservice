import shutil
import subprocess
import zipfile
from pathlib import Path


DATASET_SLUG = "apollo2506/eurosat-dataset"
MAX_IMAGES_PER_CLASS = 200

CLASS_TO_RISK = {
    "River": "low",
    "SeaLake": "low",
    "Forest": "medium",
    "Pasture": "medium",
    "HerbaceousVegetation": "medium",
    "Industrial": "high",
    "Residential": "high",
    "Highway": "high",
}


def run_kaggle_download(download_dir: Path) -> Path:
    archive_path = download_dir / "eurosat-dataset.zip"
    if archive_path.exists():
        return archive_path

    download_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "kaggle",
            "datasets",
            "download",
            "-d",
            DATASET_SLUG,
            "-p",
            str(download_dir),
        ],
        check=True,
    )

    if archive_path.exists():
        return archive_path

    zip_files = sorted(download_dir.glob("*.zip"))
    if zip_files:
        return zip_files[0]

    raise FileNotFoundError("Kaggle download completed, but no dataset archive was found.")


def extract_archive(archive_path: Path, extract_dir: Path) -> None:
    if extract_dir.exists() and any(extract_dir.iterdir()):
        return

    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "r") as zip_ref:
        zip_ref.extractall(extract_dir)


def find_source_root(extract_dir: Path) -> Path:
    class_names = set(CLASS_TO_RISK)

    for candidate in [extract_dir, *extract_dir.rglob("*")]:
        if candidate.is_dir():
            available = {path.name for path in candidate.iterdir() if path.is_dir()}
            if class_names.issubset(available):
                return candidate

    raise FileNotFoundError("Unable to locate EuroSAT class directories after extraction.")


def copy_images(source_root: Path, target_root: Path) -> None:
    for risk_name in {"low", "medium", "high"}:
        (target_root / risk_name).mkdir(parents=True, exist_ok=True)

    existing = [path for path in target_root.rglob("*") if path.is_file()]
    if existing:
        print(f"Dataset already prepared at {target_root}. Skipping copy.")
        return

    for class_name, risk_name in CLASS_TO_RISK.items():
        source_dir = source_root / class_name
        destination_dir = target_root / risk_name

        copied = 0
        for image_path in sorted(source_dir.iterdir()):
            if not image_path.is_file():
                continue
            destination_name = f"{class_name}_{copied + 1}{image_path.suffix.lower()}"
            shutil.copy2(image_path, destination_dir / destination_name)
            copied += 1
            if copied >= MAX_IMAGES_PER_CLASS:
                break

        print(f"Copied {copied} images from {class_name} to {risk_name}.")


def main() -> None:
    service_dir = Path(__file__).resolve().parent
    data_root = service_dir / "data"

    expected_dirs = [data_root / "low", data_root / "medium", data_root / "high"]
    if all(directory.exists() and any(directory.iterdir()) for directory in expected_dirs):
        print(f"Prepared dataset already exists at {data_root}. Skipping download.")
        return

    raw_root = service_dir / "raw"
    archive_path = run_kaggle_download(raw_root)

    extracted_root = raw_root / "extracted"
    extract_archive(archive_path, extracted_root)

    source_root = find_source_root(extracted_root)
    copy_images(source_root, data_root)
    print(f"Dataset prepared successfully at {data_root}.")


if __name__ == "__main__":
    main()
