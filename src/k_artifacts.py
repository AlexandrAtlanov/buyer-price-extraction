"""Проверка локальных снимков самостоятельного запуска K."""

import json
from hashlib import file_digest
from pathlib import Path


TRAINING = "training_k.json"
CALIBRATION = "calibration_k.json"
RECORD = "k_files.json"


def digest(path: Path) -> str:
    """Вычислить SHA-256 файла без загрузки в память целиком."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_record(path: Path) -> dict:
    """Прочитать метаданные или указать повреждённый файл."""
    if path.is_file():
        try:
            record = json.loads(path.read_bytes())
        except ValueError as error:
            raise ValueError(f"Повреждён файл {path}") from error
        if isinstance(record, dict):
            return record
    raise ValueError(f"Нет корректных метаданных {path}")


def file_hashes(folder: Path) -> dict[str, str]:
    """Проверить комплект файлов, включая конфигурацию токенизатора."""
    if folder.name == "tokenizer":
        required = {"tokenizer.json", "tokenizer_config.json"}
    else:
        required = {"model.safetensors", "config.json"}
    files = {
        p.name: digest(p) for p in folder.iterdir()
        if p.is_file() and p.name != RECORD
    }
    if not required.issubset(files):
        raise ValueError(f"Неполный снимок {folder}")
    return files


def verify(folder: Path, run: str) -> str:
    """Сверить принадлежность снимка запуску и хеши всех его файлов."""
    path = folder / RECORD
    record = read_record(path)
    if (record.get("run") != run or record.get("name") != folder.name
            or record.get("files") != file_hashes(folder)):
        raise ValueError(f"Снимок не прошёл проверку: {folder}")
    return digest(path)
