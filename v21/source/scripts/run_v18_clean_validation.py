"""Validate a source-only copy in a new Windows Python 3.12 environment."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(args, cwd, env):
    print('RUN:', subprocess.list2cmdline([str(x) for x in args]), flush=True)
    subprocess.run([str(x) for x in args], cwd=cwd, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--torch-index', help='Optional explicit wheel index for torch only; default uses configured pip index')
    args = parser.parse_args()
    if os.name != 'nt' or sys.version_info[:2] != (3, 12):
        raise SystemExit('This captured-environment profile requires Windows Python 3.12')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
    for key in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV'):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix='simshift-q-v18-clean-') as temp:
        temp = Path(temp)
        src = temp / 'source'
        src.mkdir()
        ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache', '*.egg-info', '.env', '.env.*', '*.zip')
        for name in ('src', 'scripts', 'tests', 'configs', 'docs'):
            shutil.copytree(ROOT / name, src / name, ignore=ignore)
        for name in ('pyproject.toml', 'pytest.ini', 'README.md', 'requirements.txt', 'requirements-ml.txt', 'requirements-benchmarks.txt'):
            shutil.copy2(ROOT / name, src / name)
        research = src / 'research/v18'
        research.mkdir(parents=True)
        for name in ('artifact_dependent_tests.json', 'requirements-windows-py312.txt', 'environment-capture.json'):
            shutil.copy2(ROOT / 'research/v18' / name, research / name)
        if (src / 'data').exists() or (src / 'results').exists():
            raise RuntimeError('Clean source copy unexpectedly contains research artifacts')
        run([sys.executable, '-B', '-m', 'venv', temp / 'venv'], src, env)
        py = temp / 'venv/Scripts/python.exe'
        pip = [py, '-B', '-m', 'pip', '--disable-pip-version-check']
        capture = json.loads((research / 'environment-capture.json').read_text())
        versions = {p['name'].lower(): p['version'] for p in capture['packages']}
        run(pip + ['install', f"pip=={versions['pip']}", f"setuptools=={versions['setuptools']}"], src, env)
        req = research / 'requirements-windows-py312.txt'
        if args.torch_index:
            no_torch = temp / 'requirements-without-torch.txt'
            no_torch.write_text('\n'.join(line for line in req.read_text().splitlines() if not line.lower().startswith('torch==')) + '\n')
            run(pip + ['install', '-r', no_torch], src, env)
            run(pip + ['install', '--index-url', args.torch_index, '-c', req, f"torch=={versions['torch']}"], src, env)
        else:
            run(pip + ['install', '-r', req], src, env)
        run(pip + ['install', '--no-deps', '--no-build-isolation', '-e', '.'], src, env)
        run(pip + ['check'], src, env)
        run([py, '-B', '-c', "import torch; print('Torch:', torch.__version__, 'CUDA build:', torch.version.cuda, 'CUDA available:', torch.cuda.is_available())"], src, env)
        run([py, '-B', 'scripts/run_v18_source_tests.py'], src, env)
    print('V18 CLEAN SOURCE VALIDATION PASSED')


if __name__ == '__main__':
    main()
