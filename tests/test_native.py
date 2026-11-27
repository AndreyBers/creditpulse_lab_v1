from pathlib import Path
import json
import zipfile
import pytest
from local_stack import runner, install


def test_specs(tmp_path, monkeypatch):
    monkeypatch.setattr(runner,'RUNTIME',tmp_path)
    specs=runner.specs({'GRAFANA_ADMIN_PASSWORD':'localpass','TELEGRAM_BOT_TOKEN':'secret'})
    assert {s[0] for s in specs}==set(runner.PORTS)
    assert all('0.0.0.0' not in str(s[1]) for s in specs)
    grafana=specs[-1]
    assert grafana[3]['GF_SERVER_HTTP_ADDR']=='127.0.0.1'
    assert grafana[3]['GF_SECURITY_ADMIN_PASSWORD']=='localpass'
    assert 'TELEGRAM_BOT_TOKEN' not in grafana[3]
    p=json.loads((tmp_path/'provisioning/dashboards/dashboard.yml').read_text())
    assert Path(p['providers'][0]['options']['path']).is_dir()
    assert '127.0.0.1:9090' in (tmp_path/'provisioning/datasources/prometheus.yml').read_text()


def test_checksum(tmp_path):
    a=tmp_path/'archive.zip'
    with zipfile.ZipFile(a,'w') as z: z.writestr('folder/test.exe','example')
    h=install.digest(a)
    assert install.expected_hash(f'{h}  archive.zip','archive.zip')==h
    target=tmp_path/'extract'; target.mkdir()
    with pytest.raises(ValueError,match='Несовпадение SHA256'):
        install.extract_verified(a,target,'0'*64,'test.exe')
    assert install.extract_verified(a,target,h,'test.exe')==target/'folder'


def test_native_configs():
    root=runner.ROOT
    assert '127.0.0.1:8000' in (root/'prometheus/prometheus.yml').read_text()
    assert '127.0.0.1:9093' in (root/'prometheus/prometheus.yml').read_text()
    assert '127.0.0.1:8001' in (root/'alertmanager/alertmanager.yml').read_text()
    assert (root/'prometheus/alerts.yml').is_file()
    assert not (root/'compose.yaml').exists()
    assert not (root/'Dockerfile').exists()


def test_readiness_waits_for_every_service(tmp_path, monkeypatch):
    from types import SimpleNamespace
    calls = []
    def probe(name, opener):
        calls.append(name)
        return name != 'monitor' or calls.count('monitor') >= 2
    monkeypatch.setattr(runner, 'probe', probe)
    monkeypatch.setattr(runner.time, 'sleep', lambda _: None)
    children = [(name, SimpleNamespace(poll=lambda: None)) for name in runner.PORTS]
    assert runner.wait_ready(children, tmp_path/'stop.request', 10)
    assert all(calls.count(name) == 2 for name in runner.PORTS)


def test_readiness_fails_on_exit_or_timeout(tmp_path, monkeypatch):
    from types import SimpleNamespace
    request = tmp_path/'stop.request'
    with pytest.raises(RuntimeError, match='monitor завершился'):
        runner.wait_ready([('monitor', SimpleNamespace(poll=lambda: 1, returncode=1))], request, 10)
    monkeypatch.setattr(runner, 'probe', lambda *_: False)
    with pytest.raises(RuntimeError, match='Истекло время запуска'):
        runner.wait_ready([], request, 0)
    request.touch()
    assert not runner.wait_ready([], request, 10)


def test_status_fails_if_service_is_down(monkeypatch):
    monkeypatch.setattr(runner, 'probe', lambda name, _: name != 'grafana')
    with pytest.raises(RuntimeError, match='не готовы'):
        runner.status()
    monkeypatch.setattr(runner, 'probe', lambda *_: True)
    runner.status()


def test_config_checks_include_all_native_servers(monkeypatch):
    calls = []
    monkeypatch.setattr(runner, 'verify_tools', lambda: None)
    monkeypatch.setattr(runner.subprocess, 'run', lambda args, **kw: calls.append((args, kw)))
    runner.check_configs()
    assert len(calls) == 5
    assert all(kw['check'] and kw['timeout'] == 60 for _, kw in calls)
    assert all(any(name in args[0] for args, _ in calls) for name in ('prometheus.exe', 'alertmanager.exe', 'grafana.exe', 'promtool.exe', 'amtool.exe'))



def test_installation_sequence_and_environment_preservation(tmp_path, monkeypatch):
    from scripts import install_project as setup
    from types import SimpleNamespace
    monkeypatch.setattr(setup, 'ROOT', tmp_path)
    monkeypatch.setattr(setup.sys, 'platform', 'win32')
    monkeypatch.setattr(setup.sys, 'version_info', (3, 12, 0))
    monkeypatch.setattr(setup.struct, 'calcsize', lambda _: 8)
    (tmp_path / '.env').write_text('LOCAL_PROXY=unchanged')
    calls = []
    def run(args):
        calls.append([str(x) for x in args])
    monkeypatch.setattr(setup, 'run', run)
    monkeypatch.setattr(setup.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0))
    setup.install()
    stages = ['-m venv', '-c import', '-m pip install', '-m pip check', '-m local_stack.verify', '-m local_stack.install', '-m local_stack.runner check', '-m pytest -q']
    assert len(calls) == len(stages)
    assert all(stage in ' '.join(call) for stage, call in zip(stages, calls))
    assert (tmp_path / '.env').read_text() == 'LOCAL_PROXY=unchanged'


def test_installer_reuses_existing_environment(tmp_path, monkeypatch):
    from scripts import install_project as setup
    from types import SimpleNamespace
    monkeypatch.setattr(setup, 'ROOT', tmp_path)
    monkeypatch.setattr(setup.sys, 'platform', 'win32')
    monkeypatch.setattr(setup.sys, 'version_info', (3, 12, 0))
    monkeypatch.setattr(setup.struct, 'calcsize', lambda _: 8)
    python = tmp_path / '.venv' / 'Scripts' / 'python.exe'
    python.parent.mkdir(parents=True)
    python.touch()
    (tmp_path / '.env.example').write_text('LOCAL_PROXY=')
    (tmp_path / 'requirements.lock.txt').write_text('numpy==1.26.4')
    calls = []
    monkeypatch.setattr(setup, 'run', lambda args: calls.append([str(x) for x in args]))
    monkeypatch.setattr(setup.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0))
    setup.install()
    assert not any('venv' in call for call in calls)
    assert (tmp_path / '.env').read_text() == 'LOCAL_PROXY='
    assert any('-c' in call and str(tmp_path / 'requirements.lock.txt') in call for call in calls)
