"""Offline consistency checks for repository links, artifacts and reported gains."""
import csv
import re
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
for document in root.rglob("*.md"):
    for link in re.findall(r"\]\(([^)]+)\)", document.read_text(encoding="utf-8")):
        if not link.startswith(("https:", "http:", "#")):
            assert (document.parent / link).is_file(), (document, link)
for sample, n, trials, gain in [('NS', 10096, 835338, .025), ('Brown', 7032, 133005, -.089)]:
    with (root/'B'/f'{sample}_spill.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 26
    for r in rows:
        assert int(r['n']) == n
        assert abs(100*(1-float(r['mse'])/float(r['ref_mse']))-float(r['gain'])) < 1e-8
    one = next(r for r in rows if r['control']=='lag1' and r['reference']=='w4')
    assert round(float(one['gain']),3)==gain
    with (root/'B'/f'{sample}_mixed.csv').open() as f:
        mixed = list(csv.DictReader(f))
    assert len(mixed)==9 and all(int(r['observations'])==trials for r in mixed)
assert (root/'reports/Reading-time-and-spillover.pdf').read_bytes().startswith(b'%PDF')
with zipfile.ZipFile(root/'reports/Reading-time-interview.pptx') as deck:
    assert deck.testzip() is None
    assert len([x for x in deck.namelist() if re.fullmatch(r'ppt/slides/slide\d+.xml',x)])==5
print("Summary tables, Markdown links and report files verified.")
