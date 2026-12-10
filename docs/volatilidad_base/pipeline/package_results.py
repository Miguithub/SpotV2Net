"""Compact delivery bundle; complete Parquets are supplied separately."""
from pathlib import Path
import zipfile,json,shutil
ROOT=Path(__file__).resolve().parent
out=ROOT/'results'
assert json.loads((out/'verification.json').read_text())['status']=='passed'
shutil.copy2(ROOT/'LEEME.txt',out/'LEEME.txt')
with zipfile.ZipFile(out/'BTCUSDT_informe_codigo_tablas.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(ROOT.glob('*.py')):z.write(p,'codigo_python/'+p.name)
    for name in ('requirements.txt','LEEME.txt'):z.write(ROOT/name,'codigo_python/'+name)
    for p in sorted(out.iterdir()):
        if p.is_file() and p.suffix in ('.csv','.json','.html','.png','.txt'):z.write(p,p.name)
    for p in sorted((out/'fits').glob('*.json')):z.write(p,'ajustes_auditables/'+p.name)
print('PACKAGED',out/'BTCUSDT_informe_codigo_tablas.zip',flush=True)
