"""Установка официальных дистрибутивов Windows x64 без прав администратора."""
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile
import platform
import re

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
PACKAGES = {
    'prometheus': ('https://github.com/prometheus/prometheus/releases/download/v3.4.0/', 'prometheus-3.4.0.windows-amd64.zip', None, 'prometheus.exe'),
    'alertmanager': ('https://github.com/prometheus/alertmanager/releases/download/v0.28.1/', 'alertmanager-0.28.1.windows-amd64.zip', None, 'alertmanager.exe'),
    'grafana': ('https://dl.grafana.com/oss/release/', 'grafana-12.0.1.windows-amd64.zip', '21c87f64ea0a1a42f26cbe585ae2835f70a6937377e23a8e77976cb3a2029820', 'bin/grafana.exe'),
}


def expected_hash(sums, filename):
    for line in sums.splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and parts[1].lstrip('*') == filename and re.fullmatch('[a-fA-F0-9]{64}', parts[0]):
            return parts[0].lower()
    raise ValueError(f'Не найдена официальная сумма SHA256 для {filename}')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def extract_verified(archive, target, expected, executable):
    if digest(archive) != expected:
        raise ValueError(f'Несовпадение SHA256: {archive.name}')
    with zipfile.ZipFile(archive) as z:
        # Запрещаем распаковку за пределы временного каталога.
        for name in z.namelist():
            p = (target / name).resolve()
            if not p.is_relative_to(target.resolve()):
                raise ValueError(f'Недопустимый путь в архиве: {name}')
        z.extractall(target)
    matches = [p for p in (target, *target.iterdir()) if (p / executable).is_file()]
    if len(matches) != 1:
        raise ValueError(f'Не найден единственный каталог дистрибутива: {executable}')
    return matches[0]


def install():
    if platform.system() != 'Windows' or platform.machine().lower() not in ('amd64', 'x86_64'):
        raise SystemExit('Для установки требуется Windows x64.')
    TOOLS.mkdir(exist_ok=True)
    for name, (base, filename, pinned, executable) in PACKAGES.items():
        destination = TOOLS / name
        if (destination / executable).is_file():
            print(f'{name}: уже установлен; для переустановки удалите tools/{name}.')
            continue
        if destination.exists():
            raise RuntimeError(f'Неполная установка в {destination}; удалите каталог и повторите установку.')
        print(f'Скачивание {filename}', flush=True)
        with tempfile.TemporaryDirectory(dir=TOOLS) as temp:
            temp = Path(temp)
            if pinned is None:
                with urllib.request.urlopen(base + 'sha256sums.txt', timeout=60) as response:
                    pinned = expected_hash(response.read().decode(), filename)
            archive = temp / filename
            with urllib.request.urlopen(base + filename, timeout=120) as response, archive.open('wb') as out:
                shutil.copyfileobj(response, out)
            target = temp / 'unpacked'
            target.mkdir()
            dist = extract_verified(archive, target, pinned, executable)
            shutil.move(str(dist), str(destination))
        print(f'{name}: установлен, SHA256 проверена.', flush=True)


if __name__ == '__main__':
    install()
