"""Run explicit source-only pytest profile; never suppress unexpected failures."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.dont_write_bytecode = True
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))
    import pytest
    manifest = json.loads((ROOT / 'research/v18/artifact_dependent_tests.json').read_text(encoding='utf-8'))
    excluded = {entry['nodeid'] for entry in manifest['tests']}
    if len(excluded) != len(manifest['tests']) or not excluded:
        raise ValueError('Invalid artifact test manifest')

    class Profile:
        @pytest.hookimpl(trylast=True)
        def pytest_collection_modifyitems(self, config, items):
            found = {item.nodeid for item in items}
            if excluded - found:
                raise pytest.UsageError('Artifact profile is stale: ' + ', '.join(sorted(excluded - found)))
            deselected = [item for item in items if item.nodeid in excluded]
            items[:] = [item for item in items if item.nodeid not in excluded]
            config.hook.pytest_deselected(items=deselected)
            print(f'\nV18 SOURCE PROFILE: {len(items)} selected; {len(deselected)} artifact-dependent tests explicitly deselected')

    return pytest.main(['tests', '-q', '-p', 'no:cacheprovider'], plugins=[Profile()])


if __name__ == '__main__':
    raise SystemExit(main())
