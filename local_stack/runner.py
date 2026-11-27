"""Управление локальными процессами и их штатной остановкой."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / '.runtime'
PORTS = {'monitor': 8000, 'notifier': 8001, 'prometheus': 9090, 'alertmanager': 9093, 'grafana': 3000}
TOOLS = ROOT / 'tools'


def environment():
    env = os.environ.copy()
    env.update({k:v for k,v in dotenv_values(ROOT / '.env').items() if v is not None})
    env.update(PYTHONUNBUFFERED='1', PYTHONUTF8='1')
    return env


def paths():
    return {name: TOOLS / path for name, path in {
        'prometheus': 'prometheus/prometheus.exe', 'promtool': 'prometheus/promtool.exe',
        'alertmanager': 'alertmanager/alertmanager.exe', 'amtool': 'alertmanager/amtool.exe',
        'grafana': 'grafana/bin/grafana.exe'}.items()}


def verify_tools():
    missing = [str(p) for p in paths().values() if not p.is_file()]
    if not shutil.which('curl.exe' if os.name == 'nt' else 'curl'):
        missing.append('curl.exe (Windows curl)')
    if missing:
        raise RuntimeError('Не найдены компоненты; выполните установку по README.md: ' + ', '.join(missing))


def preflight():
    verify_tools()
    for name, port in PORTS.items():
        with socket.socket() as sock:
            try:
                sock.bind(('127.0.0.1', port))
            except OSError as exc:
                raise RuntimeError(f'{name}: порт {port} занят; остановите другой процесс.') from exc


def check_configs():
    verify_tools()
    p = paths()
    for cmd in ([p['prometheus'], '--version'], [p['alertmanager'], '--version'],
                [p['grafana'], '--version'],
                [p['promtool'], 'check', 'config', ROOT/'prometheus/prometheus.yml'],
                [p['amtool'], 'check-config', ROOT/'alertmanager/alertmanager.yml']):
        subprocess.run([str(x) for x in cmd], cwd=ROOT, check=True, timeout=60)


def specs(env):
    """Настройка локальных адресов и процессов мониторинга."""
    p = paths()
    provision = RUNTIME/'provisioning'
    for folder in ('prometheus', 'alertmanager', 'grafana', 'logs', 'provisioning/datasources', 'provisioning/dashboards'):
        (RUNTIME/folder).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT/'grafana/provisioning/datasources/prometheus.yml', provision/'datasources/prometheus.yml')
    # Абсолютный путь к панели исключает зависимость от текущего каталога Grafana.
    (provision/'dashboards/dashboard.yml').write_text(json.dumps({'apiVersion':1, 'providers':[
        {'name':'CreditPulse','folder':'CreditPulse','type':'file','disableDeletion':False,
         'updateIntervalSeconds':30,'options':{'path':(ROOT/'grafana/dashboards').as_posix()}}]}), encoding='utf-8')
    grafana_home = TOOLS/'grafana'
    grafana_env = {**env, 'GF_SERVER_HTTP_ADDR':'127.0.0.1', 'GF_SERVER_HTTP_PORT':'3000',
        'GF_PATHS_DATA':str(RUNTIME/'grafana'), 'GF_PATHS_LOGS':str(RUNTIME/'logs'),
        'GF_PATHS_PLUGINS':str(RUNTIME/'grafana/plugins'), 'GF_PATHS_PROVISIONING':str(provision),
        'GF_SECURITY_ADMIN_PASSWORD':env.get('GRAFANA_ADMIN_PASSWORD') or 'admin',
        'GF_USERS_ALLOW_SIGN_UP':'false', 'GF_ANALYTICS_REPORTING_ENABLED':'false',
        'GF_ANALYTICS_CHECK_FOR_UPDATES':'false'}
    # Не передаем параметры Telegram сторонним сервисам.
    infra_env = {k:v for k,v in env.items() if k not in ('TELEGRAM_BOT_TOKEN','TELEGRAM_CHAT_ID','LOCAL_PROXY')}
    grafana_env = {k:v for k,v in grafana_env.items() if k not in ('TELEGRAM_BOT_TOKEN','TELEGRAM_CHAT_ID','LOCAL_PROXY')}
    return [
        ('notifier', [sys.executable,'-m','uvicorn','monitoring.notifier:app','--host','127.0.0.1','--port','8001'],ROOT,env),
        ('monitor', [sys.executable,'-m','monitoring'],ROOT,env),
        ('alertmanager', [p['alertmanager'],'--config.file='+str(ROOT/'alertmanager/alertmanager.yml'),'--storage.path='+str(RUNTIME/'alertmanager'),'--web.listen-address=127.0.0.1:9093','--cluster.listen-address='],ROOT,infra_env),
        ('prometheus', [p['prometheus'],'--config.file='+str(ROOT/'prometheus/prometheus.yml'),'--storage.tsdb.path='+str(RUNTIME/'prometheus'),'--web.listen-address=127.0.0.1:9090'],ROOT,infra_env),
        ('grafana', [p['grafana'],'server','--homepath',grafana_home],grafana_home,grafana_env)]


@contextmanager
def exclusive():
    RUNTIME.mkdir(exist_ok=True)
    with (RUNTIME/'supervisor.lock').open('a+b') as f:
        f.seek(0,2)
        if f.tell()==0:
            f.write(b'0'); f.flush()
        f.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def stop_children(children):
    for name,p in reversed(children):
        if p.poll() is None:
            try:
                if os.name == 'nt':
                    p.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    p.terminate()
            except OSError:
                p.terminate()
    for name,p in reversed(children):
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()


def start():
    with exclusive():
        request = RUNTIME/'stop.request'
        request.unlink(missing_ok=True)
        preflight()
        check_configs()
        children=[]
        env = environment()
        timeout = int(env.get('STARTUP_TIMEOUT_SECONDS', '600'))
        if timeout <= 0:
            raise ValueError('STARTUP_TIMEOUT_SECONDS должен быть больше нуля')
        try:
            for name, cmd, cwd, child_env in specs(env):
                with (RUNTIME/'logs'/f'{name}.log').open('ab') as log:
                    p = subprocess.Popen([str(x) for x in cmd], cwd=cwd, env=child_env, stdout=log, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0)
                children.append((name,p))
                print(f'{name}: PID {p.pid}, журнал .runtime/logs/{name}.log', flush=True)
            if not wait_ready(children, request, timeout):
                return
            print('Все сервисы готовы.\nGrafana http://127.0.0.1:3000/d/creditpulse-kontur\nPrometheus http://127.0.0.1:9090/alerts\nMonitor http://127.0.0.1:8000/docs\nНе закрывайте окно CMD. Для остановки нажмите Ctrl+C или выполните команду stop из README.md.', flush=True)
            while not request.exists():
                for name,p in children:
                    if p.poll() is not None:
                        raise RuntimeError(f'{name} завершился с кодом {p.returncode}; журнал: .runtime/logs/{name}.log')
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            stop_children(children)
            request.unlink(missing_ok=True)
            print('Сервисы остановлены.', flush=True)


def stop():
    try:
        with exclusive():
            print('Нет активного процесса управления.')
            return
    except OSError:
        pass
    (RUNTIME/'stop.request').touch()
    print('Запрошена остановка. Дождитесь завершения в окне запуска.')


HEALTH_PATHS = {'monitor':'/health','notifier':'/health','prometheus':'/-/ready',
                'alertmanager':'/-/ready','grafana':'/api/health'}


def probe(name, opener):
    try:
        with opener.open(f'http://127.0.0.1:{PORTS[name]}{HEALTH_PATHS[name]}', timeout=2) as r:
            return r.status == 200
    except (OSError, ValueError):
        return False


def wait_ready(children, request, timeout):
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    pending = set(PORTS)
    while True:
        if request.exists():
            return False
        for name, process in children:
            if process.poll() is not None:
                raise RuntimeError(f'{name} завершился с кодом {process.returncode}; журнал: .runtime/logs/{name}.log')
        pending = {name for name in PORTS if not probe(name, opener)}
        if not pending:
            return True
        if time.monotonic() >= deadline:
            raise RuntimeError('Истекло время запуска: ' + ', '.join(sorted(pending)) + '; журналы: .runtime/logs/')
        print('Ожидание готовности: ' + ', '.join(sorted(pending)), flush=True)
        time.sleep(3)


def status():
    opener = build_opener(ProxyHandler({}))
    results = {name: probe(name, opener) for name in PORTS}
    for name, ready in results.items():
        print(f'{name}: ' + ('готов (HTTP 200)' if ready else 'не готов'))
    if not all(results.values()):
        raise RuntimeError('Один или несколько сервисов не готовы.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['start','stop','status','check'])
    action=parser.parse_args().action
    try:
        {'start':start,'stop':stop,'status':status,'check':check_configs}[action]()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f'Ошибка: {exc}',file=sys.stderr)
        sys.exit(1)
