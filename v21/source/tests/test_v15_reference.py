from pathlib import Path
import json,runpy
import pytest
M=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/freeze_v15_reference.py'))

def test_paths(tmp_path):
    for p in ('../x','/tmp/x','C:/x','a\\b'):
        with pytest.raises(ValueError):M['checked'](tmp_path,p)

def test_hashes(tmp_path):
    p=tmp_path/'file';p.write_bytes(b'original');h={'file':M['sha'](p)};M['check'](tmp_path,h)
    p.write_bytes(b'changed')
    with pytest.raises(ValueError):M['check'](tmp_path,h)
    with pytest.raises(ValueError):M['check'](tmp_path,{})

def fixture(tmp_path,monkeypatch):
    p=tmp_path/'a';p.write_text('original');files={'a':M['sha'](p)}
    monkeypatch.setitem(M['freeze'].__globals__,'gather',lambda root:files.copy())
    return files

def test_snapshot_and_overwrite(tmp_path,monkeypatch):
    f=fixture(tmp_path,monkeypatch);lock=M['freeze'](tmp_path,f);assert lock['files']==f
    (tmp_path/'a').write_text('live edits allowed');assert M['verify'](tmp_path)==lock
    with pytest.raises(FileExistsError):M['freeze'](tmp_path,f)

def test_snapshot_corruption(tmp_path,monkeypatch):
    f=fixture(tmp_path,monkeypatch);M['freeze'](tmp_path,f);d=tmp_path/M['DEST'];(d/'snapshot/a').write_text('corrupt')
    with pytest.raises(ValueError):M['verify'](tmp_path)

def test_added_file_and_selection(tmp_path,monkeypatch):
    f=fixture(tmp_path,monkeypatch);M['freeze'](tmp_path,f);d=tmp_path/M['DEST'];extra=d/'snapshot/extra';extra.touch()
    with pytest.raises(ValueError):M['verify'](tmp_path)
    extra.unlink();p=d/'lock.json';v=json.loads(p.read_text());v['selection']['throughput_candidate']='other';p.write_text(json.dumps(v))
    with pytest.raises(ValueError):M['verify'](tmp_path)

def test_full_provenance_chain(tmp_path,monkeypatch):
    # Full synthetic chain, including raw exchange and nested V14 snapshot.
    root=tmp_path;g=M['gather'].__globals__;monkeypatch.setitem(g,'PINNED',{})
    def put(rel,data):
        p=root/rel;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(data if isinstance(data,str) else json.dumps(data),encoding='utf-8');return M['sha'](p)
    for rel in (M['LEDGER'],M['GEN'],M['SCRIPT'],M['PROTOCOL'],'scripts/benchmark_v15_compute.py','scripts/review_v15_foundations.py','src/simshift_q/model.py'):
        put(rel,'fixture')
    put('scripts/freeze_v14_reference.py','def verify(root): return {"files":{}}')
    put(M['V14']/'lock.json','fixture')
    source={'src/simshift_q/model.py':M['sha'](root/'src/simshift_q/model.py')}
    hx=put(M['EX']/'history.npz','fixture')
    hashes={}
    for k,(_,role) in M['STAGES'].items():
        d=M['folder'](k);p=dict(role=role,quick_smoke=False,seed=31,training=False,source_sha256=source,output_sha256={'result.csv':put(d/'result.csv',k)})
        for key,up in M['LINKS'].get(k,{}).items():p[key]=hashes[up]
        if k=='c1':
            p['models']={name:dict(revision=rev,smoke=False,weights_sha256={'weight':'fixture'},input_sha256=hx,output_sha256=put(M['EX']/f'{name}.npz',name)) for name,rev in M['REVISIONS'].items()}
            put(M['EX']/'input_manifest.json',dict(role=role,rows=4224,d4_sha256=hashes['d4'],source_sha256=source,input_sha256=hx))
        if k=='e1':p['review_script_sha256']=M['sha'](root/'scripts/review_v15_foundations.py')
        if k=='e2':p['script_sha256']=M['sha'](root/'scripts/benchmark_v15_compute.py')
        hashes[k]=put(d/'provenance.json',p)
    files=M['gather'](root);assert len(files)>25;M['freeze'](root,files);M['verify'](root)
    d=root/M['folder']('e2')/'provenance.json';p=json.loads(d.read_text());p['e1_sha256']='wrong';d.write_text(json.dumps(p))
    with pytest.raises(ValueError,match='Broken upstream'):M['gather'](root)
