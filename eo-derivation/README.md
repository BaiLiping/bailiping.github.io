# Joint PDF derivation

The [article](https://bailiping.com/eo-derivation/) opens with a directory of
four scenarios and [GrBP](https://bailiping.com/eo-derivation/#grbp). Each
has direct links to its result, factor graph and presentation. For GrBP, jump
to [Eq. (A.9)](https://bailiping.com/eo-derivation/#grbp-result),
the [factor graph](https://bailiping.com/eo-derivation/#grbp-factor-graph)
or [slide 31](https://bailiping.com/eo-derivation-slides/#grbp-preclustering).

Press `/` or tap the search icon to find a section, equation or slide.
Try `GrBP`, `A.9`, `S4 result` and `GrBP slides`. Use the arrow keys to select
a result, Enter to open it and Escape to clear the search. On a phone, use
**Contents** to see the current step and switch sections.

## Maintenance

The directory, original fragment IDs and handwritten pages work without the
navigation script. `navigation.js` builds the step links from elements with an
`id` and `data-step`. Add alternate search terms to `data-terms`. Keep the
section links in the contents list in reading order.

The article uses MathJax from its CDN. The companion deck uses build-time SVG
math and embedded figures, so it and the matching PDF work offline.
After editing `index.html`, review the content and return links in the
[slide builder](../eo-derivation-slides/README.md), update `expectedSourceHash`
and rebuild the presentation.

Run `python3 -m http.server 8000 --bind 127.0.0.1` from the repository root.
With Chrome and Playwright installed, run `node eo-derivation/qa.cjs` from a
second terminal. Pass the article URL as the first argument to test another
server. `CHROME_BIN` and `PLAYWRIGHT_MODULE` override the local defaults.
