"""Bundle the source, catalog and kernel excerpts into one offline document."""
from pathlib import Path
import json
import re

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SRC = BASE / 'src'


def build():
    ops = json.loads((ROOT/'catalog.json').read_text(encoding='utf8'))
    for op in ops:
        directory = ROOT/'kernels'/op['name']
        op['code'] = (directory/'kernel.asc').read_text(encoding='utf8')
        notes = (directory/'README.md').read_text(encoding='utf8')
        op['contract'] = notes.split('## 手算一组输入')[0].strip().split('\n')[-1]
        op['note'] = notes.split('## 四种实现')[0].strip().split('\n')[-1]
        op['steps'] = re.findall(r'\| \[v\d\]\(kernel.asc#L\d+\) \| (.+?) \|',notes)
        op['upstream'] = re.search(r'\[算子规格\]\((https://gitcode.com/[^)]+)\)',notes)[1]
        assert len(op['steps']) == 4
    headers = {p.name:p.read_text(encoding='utf8') for p in sorted((ROOT/'include').glob('*.h'))}
    data = json.dumps([ops,headers],ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    template = (SRC/'shell.html').read_text(encoding='utf8')
    scripts = '\n'.join((SRC/f'{n}.js').read_text(encoding='utf8') for n in
                        ['math','content','views','schedule','app'])
    assert '</script' not in scripts
    html = template.replace('/*CSS*/',(SRC/'styles.css').read_text(encoding='utf8'))
    html = html.replace('/*DATA*/','const [catalog,headers]='+data+';').replace('/*JS*/',scripts)
    (BASE/'index.html').write_bytes(html.encode('utf8'))
    print(f'{len(ops)} lessons, {len(html.encode("utf8"))} bytes')


if __name__=='__main__':
    build()
