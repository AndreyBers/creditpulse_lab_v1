"""Установка проекта в локальное окружение Python на Windows."""
from pathlib import Path
import shutil
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    subprocess.run([str(x) for x in args], cwd=ROOT, check=True)


def install():
    if sys.platform != 'win32' or sys.implementation.name != 'cpython' or sys.version_info[:2] not in ((3, 10), (3, 11), (3, 12)) or struct.calcsize('P') != 8:
        raise RuntimeError('Требуется Windows и CPython 3.10, 3.11 или 3.12 x64.')
    python = ROOT / '.venv' / 'Scripts' / 'python.exe'
    print('[1/5] Проверка виртуального окружения', flush=True)
    if not python.is_file():
        run([sys.executable, '-m', 'venv', ROOT / '.venv'])
    run([python, '-c', "import sys,struct; assert sys.implementation.name=='cpython' and sys.version_info[:2] in ((3,10),(3,11),(3,12)) and struct.calcsize('P')==8 and sys.prefix!=sys.base_prefix"])
    if not (ROOT / '.env').exists():
        shutil.copyfile(ROOT / '.env.example', ROOT / '.env')
    print('[2/5] Установка зависимостей Python', flush=True)
    if subprocess.run([str(python), '-m', 'pip', '--version'], cwd=ROOT).returncode:
        run([python, '-m', 'ensurepip', '--upgrade'])
    lock = ROOT / 'requirements.lock.txt'
    log = ROOT / '.runtime' / 'logs' / 'setup-pip.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    args = [python, '-m', 'pip', 'install', '-r', 'requirements.txt', '--log', str(log)]
    if lock.is_file():
        args.extend(['-c', str(lock)])
    run(args)
    run([python, '-m', 'pip', 'check'])
    print('[3/5] Проверка библиотек и curl', flush=True)
    run([python, '-m', 'local_stack.verify'])
    print('[4/5] Установка Prometheus, Alertmanager и Grafana', flush=True)
    run([python, '-m', 'local_stack.install'])
    print('[5/5] Проверка конфигураций и тесты', flush=True)
    run([python, '-m', 'local_stack.runner', 'check'])
    run([python, '-m', 'pytest', '-q'])
    print('Установка завершена. Настройте .env, обучите модель при ее отсутствии и запустите мониторинг по README.md.', flush=True)


if __name__ == '__main__':
    try:
        install()
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'Ошибка установки: {exc}', file=sys.stderr)
        sys.exit(1)
