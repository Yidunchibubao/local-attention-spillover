from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen
here=Path(__file__).resolve().parent
root=here/'NS'
root.mkdir(exist_ok=True)
rev='4700daad696e942f5aba23c957a7423d0de66612'
for line in (here/'NS_hashes.txt').read_text().splitlines():
    digest,name=line.split()
    path=root/name
    remote=name.replace('naturalstories_RTS_','naturalstories_RTS/').replace('freqs_','freqs/')
    if not path.exists():
        with urlopen(f'https://raw.githubusercontent.com/languageMIT/naturalstories/{rev}/{remote}',timeout=120) as f:
            b=f.read()
        assert sha256(b).hexdigest()==digest
        path.write_bytes(b)
    assert sha256(path.read_bytes()).hexdigest()==digest,name
    print('verified',name)
