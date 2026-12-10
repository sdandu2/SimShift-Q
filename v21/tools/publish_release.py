"""Create a reviewed, code-only V21 draft prerelease after merging the PR."""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
from check_release import verify_archive
REPO='sdandu2/SimShift-Q'
TAG='v1.0.0-rc.1'
def gh(*args):
    return subprocess.check_output(['gh',*args], text=True).strip()
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive',type=Path,required=True); a=p.parse_args()
    if not shutil.which('gh'): raise SystemExit('Install GitHub CLI and run gh auth login first.')
    archive=a.archive.resolve(strict=True)
    if archive.name!='SimShift-Q_V17B_Results.zip': raise SystemExit('Use the original archive filename.')
    verify_archive(archive)
    gh('auth','status')
    head=gh('api',f'repos/{REPO}/git/ref/heads/main','--jq','.object.sha')
    tree=json.loads(gh('api',f'repos/{REPO}/git/trees/{head}?recursive=1'))
    if tree.get('truncated'): raise SystemExit('Cannot verify complete main tree.')
    paths={x['path'] for x in tree['tree']}
    if not {'v21/tools/publish_release.py','v21/source/web/lab/package-lock.json','.github/workflows/v21-ci.yml'} <= paths:
        raise SystemExit('Merge the reviewed code-only PR into main first.')
    if any(x.startswith('v21/paper/') or (x.startswith('v21/') and Path(x).suffix.lower() in {'.pdf','.docx','.tex','.pptx'}) for x in paths):
        raise SystemExit('Withheld manuscript or document detected on main. Stop.')
    tags=json.loads(gh('api',f'repos/{REPO}/git/matching-refs/tags/{TAG}'))
    if any(t.get('ref')=='refs/tags/'+TAG for t in tags):
        raise SystemExit('Release tag already exists; inspect it manually.')
    notes='Code and archived evidence release candidate. Primary topology-shift MAE reduction 9.89%; 19/20 settings improved. No hardware validation or full frozen-input replay claimed. The final manuscript is withheld.'
    subprocess.run(['gh','release','create',TAG,str(archive),str(Path(__file__).resolve().parents[1]/'archive_sha256.txt'),'--repo',REPO,'--target',head,'--draft','--prerelease','--title','SimShift-Q V21 — Reproducibility release candidate','--notes',notes],check=True)
    print('Draft created. Inspect the assets and publish manually after review.')
if __name__=='__main__': main()
