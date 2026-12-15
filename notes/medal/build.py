"""Monta as variantes do 0,532 (pastas prontas para `kaggle kernels push`)."""
import json, copy, ast
from pathlib import Path
H = Path(__file__).resolve().parent
U = H / 'upstream'
src = lambda c: c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
b = U / 'casmi26-0-532-explained-small-experiments'
base = json.load(open(next(b.glob('*.ipynb'))))
meta = json.load(open(b / 'kernel-metadata.json'))
mt8 = src(json.load(open(next((U / 'casmi26-mass-top8-lead').glob('*.ipynb'))))['cells'][42])
old = 'assert len(new) == len(cands) and set(new) == set(cands) and len(set(new)) == len(new)'
assert mt8.count(old) == 1
mt8 = mt8.replace(old, 'assert sorted(new) == sorted(cands)')      # SMILES repetido não anula mais a camada
exn = (H / 'exclude_cell.py').read_text()
VAR = {  # nome: (exclusão, APRIOR_KEEP1, braço extra)
    'a': dict(exn=True, keep1=True, armb=False),
    'b': dict(exn=False, keep1=False, armb=False),
    'c': dict(exn=True, keep1=False, armb=False),
    'd': dict(exn=True, keep1=True, armb=True),
    'e': dict(exn=True, keep1=True, armb=False, exn_lib=1.01),   # exclusão sem a proteção de biblioteca
}
CREDIT = """# CASMI26 0.532 stack, variant {v}
Fork of [banany338](https://www.kaggle.com/code/banany338/casmi26-0-532-explained-small-experiments) / [cosmorin](https://www.kaggle.com/code/cosmorin/how-to-reach-silver-casmi26-0-532-reproduction) (0.532), with the MASS-TOP8 cell by [hewulayu](https://www.kaggle.com/code/hewulayu/casmi26-mass-top8-lead). Settings: {s}. Figure cells removed."""
code = lambda s: dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=s)
for v, s in VAR.items():
    nb = copy.deepcopy(base)
    cells = [dict(cell_type='markdown', metadata={}, source=CREDIT.format(v=v.upper(), s=s))]
    for i, c in enumerate(base['cells']):
        if i in (0, 1, 4, 5, 6):                                    # markdown e figuras sem efeito no pipeline
            continue
        t = src(c)
        if i == 2 and not s['keep1']:
            assert t.count('APRIOR_KEEP1 = True ') == 1
            t = t.replace('APRIOR_KEEP1 = True ', 'APRIOR_KEEP1 = False ')
        if i == 42:                                                # antes da prova final
            cells += [code(exn.replace('__EXN_ON__', str(s['exn'])).replace('EXN_LIB = 0.90', f"EXN_LIB = {s.get('exn_lib', 0.90):.2f}")), code(mt8)]
        cells.append(code(t))
        if i == 40 and s['armb']:
            assert t.count("C2_ARM = 'a'\n") == 1
            t2 = t.replace("C2_ARM = 'a'\n", "C2_ARM = 'b'\n")
            assert t2.count("'submission_pre_c2probe.csv'") >= 1
            cells.append(code(t2))
    for c in cells:
        if c['cell_type'] == 'code':
            ast.parse(c['source'])
    nb['cells'] = cells
    nb['metadata'] = {k: base['metadata'][k] for k in ('kernelspec', 'language_info')}
    d = H / f'var_{v}'; d.mkdir(exist_ok=True)
    txt = json.dumps(nb, ensure_ascii=False)
    (d / 'nb.ipynb').write_text(txt)
    m = {k: x for k, x in meta.items() if k not in ('id_no',)}
    m.update(id=f'giovanizanfra/casmi26-v532-{v}', title=f'casmi26 v532 {v}', code_file='nb.ipynb', is_private=True)
    (d / 'kernel-metadata.json').write_text(json.dumps(m, indent=1))
    print(v, len(cells), 'células', len(txt.encode()), 'bytes')
