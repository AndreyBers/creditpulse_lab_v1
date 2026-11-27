import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.error import URLError
import pytest
from scripts import scenario_cli as cli


def test_real_http_round_trip(monkeypatch, capsys):
    paths = []
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, data):
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())
        def do_GET(self):
            paths.append(('GET', self.path))
            self.send_json(200, {'status':'ok'})
        def do_POST(self):
            paths.append(('POST', self.path))
            if 'fairness' in self.path:
                self.send_json(500, {'detail':'Ошибка расчета; проверьте журнал'})
            else:
                self.send_json(200, {'scenario':'data_drift','profile':{'level':3}, 'batch_id':'test',
                    'current':{'f1':.8,'auc':.7,'mae':.2,'di':1}, 'drift':{'psi':{'age':.4,'target':.3}},
                    'report':'/reports/data_drift.html'})
    server = HTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setattr(cli, 'BASE', f'http://127.0.0.1:{server.server_port}')
        assert cli.main(['data_drift','3']) == 0
        assert paths == [('GET','/health'), ('POST','/scenario/data_drift?level=3')]
        assert 'F1=0.800' in capsys.readouterr().out
        assert cli.main(['fairness','3']) == 1
        assert 'HTTP 500' in capsys.readouterr().out
    finally:
        server.shutdown(); thread.join(); server.server_close()


def test_menu(monkeypatch):
    replies = iter(['bad','2','7','4','3','1','0'])
    calls=[]
    monkeypatch.setattr('builtins.input',lambda _:next(replies))
    monkeypatch.setattr(cli,'execute',lambda name,level:calls.append((name,level)))
    assert cli.main([])==0
    assert calls==[('data_drift',3),('normal',0)]


def test_invalid_level(monkeypatch):
    def fail(*args): pytest.fail('Запрос к API не должен выполняться')
    monkeypatch.setattr(cli,'request',fail)
    assert cli.execute('normal',3)==2
    assert cli.execute('age_shift',0)==2


def test_connection_error(monkeypatch,capsys):
    def fail(*args): raise URLError('connection refused')
    monkeypatch.setattr(cli,'request',fail)
    assert cli.execute('normal')==1
    assert 'connection refused' in capsys.readouterr().out
