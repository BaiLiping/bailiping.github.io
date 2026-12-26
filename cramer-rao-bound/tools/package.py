#!/usr/bin/env python3
"""Package the standalone deck, guide, labs, sources, and published exports."""
import re
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
target = ROOT / 'Cramer-Rao-Bound-site-package.zip'
excluded = {'node_modules', 'exports', '__pycache__', '.DS_Store', '.authoring-backups'}
files = [p for p in sorted(ROOT.rglob('*')) if p.is_file()
         and p != target and not (excluded & set(p.relative_to(ROOT).parts))]
# Match the repository layout so unzipping, opening the presentation
# offline and rebuilding it all use the same local fonts and shared code.
shared = ['scripts/authoring-build.mjs', 'assets/authoring-model.mjs',
          'assets/deck-theme.css', 'assets/slide-annotations.js', 'assets/bento-document-links.js', 'assets/fonts/OFL.txt']
css = (ROOT.parent / 'assets/deck-theme.css').read_text()
shared.extend('assets/' + file for file in re.findall(r'url\((fonts/[^)]+)\)', css))
with ZipFile(target, 'w', ZIP_DEFLATED) as archive:
    for file in shared:
        archive.write(ROOT.parent / file, file)
    for source in files:
        archive.write(source, Path(ROOT.name) / source.relative_to(ROOT))
with ZipFile(target) as archive:
    assert archive.testzip() is None
print(f'Packaged {len(files)+len(shared)} files: {target.name} ({target.stat().st_size:,} bytes)')
