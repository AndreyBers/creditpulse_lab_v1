from types import SimpleNamespace
import pytest
from monitoring.telegram import notify, curl_command
from monitoring.notifier import app
from fastapi.testclient import TestClient

P={'alerts':[{'status':'firing','labels':{'alertname':'DataDrift'},'annotations':{'summary':'Дрифт'}}]}

@pytest.mark.parametrize('proxy',['','http://127.0.0.1:7890','socks5h://127.0.0.1:1080'])
def test_curl(monkeypatch,proxy):
    monkeypatch.setenv('TELEGRAM_BOT_TOKEN','123:abc')
    monkeypatch.setenv('TELEGRAM_CHAT_ID','456')
    monkeypatch.setenv('LOCAL_PROXY',proxy)
    def run(args,**kw):
        assert args[args.index('--proxy')+1]==proxy
        assert args[args.index('--noproxy')+1]==('' if proxy else '*')
        assert '123:abc' not in str(args)
        assert b'123:abc' in kw['input']
        assert 'Дрифт'.encode() in kw['input']
        return SimpleNamespace(returncode=0,stdout=b'{"ok":true}')
    assert notify(P,run)=={'dry_run':False}


def test_dry(monkeypatch):
    monkeypatch.setenv('TELEGRAM_BOT_TOKEN','')
    monkeypatch.setenv('TELEGRAM_CHAT_ID','')
    assert notify(P,lambda *a,**k: pytest.fail('must not call curl'))['dry_run']


def test_error(monkeypatch):
    monkeypatch.setenv('TELEGRAM_BOT_TOKEN','123:abc')
    monkeypatch.setenv('TELEGRAM_CHAT_ID','456')
    with pytest.raises(RuntimeError): notify(P,lambda *a,**k: SimpleNamespace(returncode=22,stdout=b'{}'))
    with pytest.raises(RuntimeError): notify(P,lambda *a,**k: SimpleNamespace(returncode=0,stdout=b'{"ok":false}'))
    monkeypatch.setenv('TELEGRAM_CHAT_ID','')
    assert TestClient(app).post('/webhook',json=P).status_code==503


def test_legacy_windows_curl_options():
    command = curl_command('')
    assert command[1] == '-q'
    assert '--fail' in command
    assert '--fail-with-body' not in command
