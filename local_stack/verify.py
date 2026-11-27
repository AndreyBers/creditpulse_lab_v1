"""Проверка импортов зависимостей Python и доступности curl."""
import importlib
import shutil
import subprocess
import sys

MODULES = ('numpy', 'pandas', 'scipy', 'sklearn', 'catboost', 'evidently',
           'fastapi', 'uvicorn', 'prometheus_client', 'dotenv', 'pytest', 'httpx')


def verify():
    for module in MODULES:
        importlib.import_module(module)
        print(f'Импорт выполнен: {module}', flush=True)
    from evidently import ColumnMapping
    from evidently.report import Report
    from evidently.metrics import DatasetDriftMetric, DataDriftTable
    curl = shutil.which('curl.exe' if sys.platform == 'win32' else 'curl')
    if not curl:
        raise RuntimeError('curl.exe не найден. Установите curl и добавьте его в PATH.')
    subprocess.run([curl, '-q', '--version'], check=True, timeout=15)


if __name__ == '__main__':
    verify()
