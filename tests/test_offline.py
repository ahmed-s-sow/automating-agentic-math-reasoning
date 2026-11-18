"""Test sans GPU : META_FAKE=1 python tests/test_offline.py"""
import os, subprocess, sys, json, shutil, tempfile
os.environ['META_FAKE'] = '1'
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = tempfile.mkdtemp()
run = lambda *args: subprocess.run([sys.executable, os.path.join(root, 'scripts', 'run_meta.py'), '--data', os.path.join(root, 'data', 'sample700'), '--out', out] + list(args), check=True, capture_output=True, text=True, env=os.environ).stdout
for s in ('0/2', '1/2'):
    print(run('--datasets', 'gsm8k,math', '--limit', '6', '--shard', s).splitlines()[-1])
print(run('--datasets', 'gsm8k,math', '--limit', '6', '--shard', '0/2').splitlines()[-2])   # reprise : rien à refaire
rows = {}
for f in os.listdir(out):
    rows.update(json.load(open(os.path.join(out, f)))['rows'])
assert len(rows) == 12, len(rows)
for r in rows.values():
    assert r['final'] is not None or r['decision'] == 'FULL'
    if r['decision'] == 'FULL':
        assert len(r['pool']) == 10 and [c['s'] for c in r['pool']] == ['T0', 'C0', 'C1', 'T1', 'C2', 'T2', 'C3', 'T3', 'C4', 'T4']
        assert ('cands_m4' in r) == (r['share'] < 0.6)
        if 'cands_m4' in r: assert [c['s'] for c in r['cands_m4']] == ['C5', 'C6', 'T5', 'T6']
print('décisions :', {d: sum(r['decision'] == d for r in rows.values()) for d in ('STOP', 'FULL')}, '| M3 :', sum('cands_m4' in r for r in rows.values()))
print(subprocess.run([sys.executable, os.path.join(root, 'scripts', 'evaluate.py'), '--data', os.path.join(root, 'data', 'sample700'), '--runs', out], check=True, capture_output=True, text=True).stdout)
shutil.rmtree(out); print('TEST HORS LIGNE : OK')
