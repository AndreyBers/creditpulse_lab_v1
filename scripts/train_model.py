"""Отдельное обучение CatBoost из корня проекта."""
import argparse
import socket
import sys
from dotenv import load_dotenv


def main():
    parser = argparse.ArgumentParser(description='Обучение модели и сохранение выборок')
    parser.add_argument('--force', action='store_true', help='Явно заменить существующую модель и выборки')
    args = parser.parse_args()
    load_dotenv()
    from monitoring.service import ART, config
    from monitoring.model_store import train_bundle
    from local_stack.runner import PORTS, exclusive
    try:
        # Обучение и запуск мониторинга не выполняются одновременно.
        with exclusive():
            for port in PORTS.values():
                with socket.socket() as sock:
                    sock.bind(('127.0.0.1', port))
            train_bundle(ART, config(), force=args.force)
    except Exception as exc:
        print(f'Ошибка обучения: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
