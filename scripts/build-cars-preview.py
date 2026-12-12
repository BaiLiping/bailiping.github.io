#!/usr/bin/env python3
"""Build the Cars gallery and sharing images from the homepage's Cars links.

Each viewer provides a 1200 x 630 preview.jpg of the assembled model on white.
Refresh that still when the model changes, then run this script to update the
gallery, the combined image, and the image URLs used by sharing services.
"""
from hashlib import sha256
from html import escape, unescape
from math import sqrt
from pathlib import Path
import re

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'cars'
SITE = 'https://bailiping.com'
SIZE = (1200, 630)


def versioned(path):
    digest = sha256(path.read_bytes()).hexdigest()[:10]
    return f'/{path.relative_to(ROOT).as_posix()}?v={digest}'


def preview_image(posters):
    """Balance the number of cars per row while preserving their aspect ratios."""
    image = Image.new('RGB', SIZE, 'white')
    rows = round(sqrt(len(posters)))
    inset = 18  # Leave room for services that center-crop a card to 2:1.
    for row in range(rows):
        start = round(row * len(posters) / rows)
        end = round((row + 1) * len(posters) / rows)
        width = (image.width - 2 * inset) // (end - start)
        height = (image.height - 2 * inset) // rows
        for col, poster in enumerate(posters[start:end]):
            tile = ImageOps.contain(poster, (width, height), Image.Resampling.LANCZOS)
            x = inset + col * width + (width - tile.width) // 2
            y = inset + row * height + (height - tile.height) // 2
            image.paste(tile, (x, y))
    image.save(DEST / 'preview.png', optimize=True)


def main():
    home = (ROOT / 'index.html').read_text()
    header = re.search(r'<header class="site-header">.*?</header>', home, re.S)[0]
    header = header.replace('id="tab-cars"', 'id="tab-cars" aria-current="page"')
    section = re.search(r'<section class="group" id="cars".*?</section>', home, re.S)[0]
    models = re.findall(r'<a class="page-link" href="/([\w-]+)/">\s*(?:<span>[^<]+</span>\s*)?'
                        r'<strong>([^<]+)</strong>\s*</a>', section)
    if not models or len(models) != section.count('class="page-link"'):
        raise ValueError('Expected a local viewer and model name for every Cars link')
    DEST.mkdir(exist_ok=True)
    names, posters, links = [], [], []
    for slug, title in models:
        names.append(re.sub(r'^\d{4} | \([^()]+\)$', '', unescape(title)))
        source = ROOT / slug / 'preview.jpg'
        with Image.open(source) as file:
            if file.size != SIZE or file.format != 'JPEG':
                raise ValueError(f'{source} must be a 1200 x 630 JPEG')
            poster = file.convert('RGB')
        posters.append(poster)
        thumbnail = DEST / f'{slug}.webp'
        poster.resize((640, 336), Image.Resampling.LANCZOS).save(thumbnail, quality=86)
        links.append(f'''          <a class="page-link" href="/{slug}/">
            <img src="{versioned(thumbnail)}" alt="" width="640" height="336" loading="lazy">
            <strong>{title}</strong>
          </a>''')

        # Keep the loader and both sharing services on the same model revision.
        viewer = source.with_name('index.html')
        text = viewer.read_text()
        # Signal falls back to the HTML description when og:description is absent.
        description = r'''<meta\b[^>]*\s(?:name|property)\s*=\s*["'](?:(?:og|twitter):)?description["']'''
        if re.search(description, text, re.I):
            raise ValueError(f'Use site-map-summary in {viewer} to keep link previews free of descriptions')
        poster_url = versioned(source)
        image_tag = r'(<meta (?:property="og:image"|name="twitter:image") content=")[^"]+'
        updated, count = re.subn(image_tag, rf'\g<1>{SITE}{poster_url}', text)
        if count != 2:
            raise ValueError(f'Expected both sharing image tags in {viewer}')
        # Some viewers give the loading image an id before the src attribute.
        loader = r'(<img\b[^>]*?\ssrc="\./)preview\.jpg(?:\?v=[0-9a-f]+)?"'
        updated = re.sub(loader, rf'\g<1>{poster_url.rsplit("/", 1)[-1]}"', updated)
        if updated != text:
            viewer.write_text(updated)

    preview_image(posters)
    image_url = SITE + versioned(DEST / 'preview.png')
    listing = escape(' · '.join(names), quote=True)
    gallery = '\n'.join(links)
    footer = re.search(r'<footer class="site-footer">.*?</footer>', home, re.S)[0]
    nav_script = re.search(r'<script src="/assets/home\.js[^"]*"></script>', home)[0]
    page = f'''<!doctype html>
<!-- Generated from the homepage by scripts/build-cars-preview.py. -->
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Cars | Bai Liping</title>
    <meta name="site-map-summary" content="{listing}">
    <link rel="canonical" href="{SITE}/cars/">
    <meta property="og:type" content="website">
    <meta property="og:title" content="Cars">
    <meta property="og:url" content="{SITE}/cars/">
    <meta property="og:image" content="{image_url}">
    <meta property="og:image:type" content="image/png">
    <meta property="og:image:width" content="1200">
    <meta property="og:image:height" content="630">
    <meta property="og:image:alt" content="{listing}">
    <meta name="twitter:card" content="summary_large_image">
    <meta name="twitter:title" content="Cars">
    <meta name="twitter:image" content="{image_url}">
    <meta name="twitter:image:alt" content="{listing}">
    <link rel="icon" href="/favicon.ico">
    <link rel="stylesheet" href="/assets/home.css?v=cars-route-1">
    <style>
      .page-link {{ justify-content: flex-start; align-items: center; gap: 8px; padding: 18px 0; text-align: center; }}
      .page-link img {{ width: 100%; max-width: 340px; height: auto; }}
      @media (max-width: 760px) {{
        .page-link {{ flex-direction: row; gap: 14px; padding: 12px 0; text-align: left; }}
        .page-link img {{ width: 42%; max-width: 200px; flex: none; }}
      }}
    </style>
  </head>
  <body>
    {header}
    <main>
      <section class="group" id="cars" aria-labelledby="group-cars">
        <h2 class="group-title" id="group-cars">Cars</h2>
        <div class="page-list">
{gallery}
        </div>
      </section>
      {footer}
    </main>
    {nav_script}
  </body>
</html>
'''
    (DEST / 'index.html').write_text(page)


if __name__ == '__main__':
    main()
