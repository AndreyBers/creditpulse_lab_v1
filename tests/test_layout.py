from pathlib import Path
from scripts import install_project, demo, scenario_cli
from local_stack import runner


def test_project_layout():
    root = Path(__file__).resolve().parents[1]
    assert install_project.ROOT == demo.ROOT == runner.ROOT == root
    assert not list(root.glob('*.py'))
    assert not list(root.glob('*.bat'))
    for name in ('scripts/install_project.py', 'scripts/demo.py', 'scripts/scenario_cli.py',
                 'docs/REPORT.md', 'docs/TEST_RESULTS.md'):
        assert (root / name).is_file()
    readme = (root / 'README.md').read_text(encoding='utf-8')
    for command in ('-m scripts.install_project', '-m scripts.scenario_cli', '-m scripts.demo'):
        assert command in readme
    assert '.bat' not in readme.lower()
