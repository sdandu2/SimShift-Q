"""Verify exact archive and run explicitly selected reproducibility profiles."""
import argparse, hashlib, os, shutil, subprocess, sys, tempfile
from pathlib import Path
V21 = Path(__file__).resolve().parents[1]
SOURCE = V21 / 'source'
LAB = SOURCE / 'web/lab'

def run(*args, cwd=SOURCE, env=None):
    print('RUN:', subprocess.list2cmdline([str(x) for x in args]), flush=True)
    subprocess.run([str(x) for x in args], cwd=cwd, env=env, check=True)

def npm(*args, env=None):
    exe = shutil.which('npm.cmd' if os.name == 'nt' else 'npm')
    if not exe:
        raise SystemExit('Install Node.js 22.13+ and npm first.')
    # Windows .cmd shims are invoked by cmd.exe; arguments here are fixed.
    cli = Path(exe).parent / 'node_modules/npm/bin/npm-cli.js'
    if os.name == 'nt' and cli.is_file():
        cmd = ['node', str(cli), *args]
    elif os.name == 'nt':
        cmd = [exe, *args]
    else:
        cmd = [exe, *args]
    run(*cmd, cwd=LAB, env=env)

def verify_archive(path):
    expected = (V21/'archive_sha256.txt').read_text().split()[0]
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise SystemExit('Archive SHA-256 mismatch. Do not publish or use it.')
    run(sys.executable, '-B', SOURCE/'scripts/verify_v18_release.py', path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--analysis', action='store_true')
    p.add_argument('--web', action='store_true')
    p.add_argument('--source', action='store_true')
    p.add_argument('--all', action='store_true')
    a=p.parse_args(); archive=a.archive.resolve(strict=True)
    verify_archive(archive)
    if a.analysis or a.all:
        with tempfile.TemporaryDirectory(prefix='simshift-analysis-') as tmp:
            d=Path(tmp); run(sys.executable,'-m','venv',d/'venv')
            py=d/'venv'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
            run(py,'-m','pip','install','-r',V21/'requirements-analysis.txt')
            run(py,'-B',SOURCE/'analyze_v17c.py',archive,'--out',d/'reproduced')
    if a.source or a.all:
        if os.name!='nt': raise SystemExit('The original isolated source profile requires Windows Python 3.12.')
        run('py','-3.12','-B',SOURCE/'scripts/run_v18_clean_validation.py')
    if a.web or a.all:
        if not (LAB/'package-lock.json').exists(): raise SystemExit('Missing package-lock.json: run the preparation script first.')
        env=dict(os.environ,SIMSHIFT_ARCHIVE=str(archive))
        npm('ci',env=env); npm('test',env=env); npm('run','build',env=env)
    print('Requested verification profiles passed. Full frozen-input replay is a separate gate.')
if __name__=='__main__': main()
