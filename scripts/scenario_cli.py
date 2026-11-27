"""Управление сценариями мониторинга через CMD."""
import argparse
import json
import sys
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request

BASE = 'http://127.0.0.1:8000'
SCENARIOS = ('normal', 'age_shift', 'portfolio_shift', 'data_drift',
             'quality_drop', 'fairness', 'combined')
NAMES = ('Нормальный режим', 'Сдвиг возраста', 'Изменение состава портфеля',
         'Дрифт данных и целевых классов', 'Снижение качества', 'Предвзятость', 'Комбинированный инцидент')
DEFAULTS = {'normal': 0, 'age_shift': 2}


def request(path, method='GET'):
    # К локальному API обращаемся без прокси.
    opener = build_opener(ProxyHandler({}))
    with opener.open(Request(BASE + path, method=method), timeout=180) as response:
        return json.load(response)


def execute(scenario, level=None):
    if scenario not in SCENARIOS:
        print('Ошибка: неизвестный сценарий: ' + scenario)
        return 2
    if level is None:
        level = DEFAULTS.get(scenario, 3)
    if level not in ((0,) if scenario == 'normal' else (1, 2, 3)):
        print('Ошибка: для normal нужен уровень 0, для инцидентов 1, 2 или 3.')
        return 2
    print(f'Запуск сценария {scenario}, уровень {level}...', flush=True)
    try:
        health = request('/health')
        if health.get('status') != 'ok':
            print('Ошибка: API мониторинга не готов. Проверьте .runtime/logs/monitor.log')
            return 1
        result = request(f'/scenario/{scenario}?level={level}', 'POST')
        if result['scenario'] != scenario or result['profile']['level'] != level:
            raise ValueError('API вернул другой сценарий или уровень')
        m = result['current']
        print(f"Выполнено: {scenario}, уровень {level}; расчет={result['batch_id']}")
        print(f"F1={m['f1']:.3f}; AUC={m['auc']}; MAE={m['mae']}; DI={m['di']}")
        print(f"PSI возраста={result['drift']['psi']['age']:.3f}; PSI целевой переменной={result['drift']['psi']['target']:.3f}")
        print('Evidently: ' + BASE + result['report'])
        print('Prometheus: http://127.0.0.1:9090/alerts')
        return 0
    except HTTPError as exc:
        body = exc.read().decode('utf-8', errors='replace')
        print(f'Ошибка: HTTP {exc.code}: {body}')
    except (URLError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f'Ошибка: {exc}')
    print('Проверьте запуск сервисов и .runtime/logs/monitor.log. При таймауте проверьте /status перед повтором.')
    return 1


def menu():
    while True:
        print('\nУправление сценариями CreditPulse / Контур')
        for i, name in enumerate(SCENARIOS, 1):
            print(f' {i}. {NAMES[i-1]} ({name})')
        print(' 0. Выход')
        try:
            choice = input('Выберите сценарий: ').strip()
            if choice == '0':
                return 0
            if choice not in tuple(str(i) for i in range(1, len(SCENARIOS) + 1)):
                print('Введите число от 0 до 7.')
                continue
            name = SCENARIOS[int(choice) - 1]
            level = 0 if name == 'normal' else DEFAULTS.get(name, 3)
            if name != 'normal':
                raw = input(f'Интенсивность 1/2/3 (по умолчанию {level}): ').strip()
                if raw and raw not in ('1', '2', '3'):
                    print('Недопустимая интенсивность. Запрос не отправлен.')
                    continue
                if raw:
                    level = int(raw)
            execute(name, level)
        except (EOFError, KeyboardInterrupt):
            print('\nВыход.')
            return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenario', nargs='?', choices=SCENARIOS)
    parser.add_argument('level', nargs='?', type=int)
    args = parser.parse_args(argv)
    return menu() if args.scenario is None else execute(args.scenario, args.level)


if __name__ == '__main__':
    sys.exit(main())
