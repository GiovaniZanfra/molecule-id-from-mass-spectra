import sys,json,re,subprocess,pandas as pd
v=sys.argv[1]; k=f'giovanizanfra/casmi26-v532-{v}'
o=subprocess.run(['kaggle','-W','kernels','logs',k],capture_output=True,text=True).stdout
try: t=''.join(x['data'] for x in json.loads(o))
except Exception: t=o
open(f'out_{v}/run.log','w').write(t)
print('==',v,len(t))
for l in t.splitlines():
    if re.search(r'^EXN|^MASS-TOP8|commit dry run|APRIOR|Traceback|Error\b|failed closed|no CUDA|fail',l): print('  ',l[:420])
