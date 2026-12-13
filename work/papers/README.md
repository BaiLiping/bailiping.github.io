# Radio SLAM Paper Finder

[Open the paper finder](https://bailiping.com/work/papers/) from **Work → Toolkit**.
Titles, metadata, source links, reading notes and individual BibTeX downloads
are static. Search, filters and pagination run in the browser. Bookmark state
uses local storage on the current browser and device. Links with query parameters
recreate the filters. They do not share the saved list.

## Schedule

The existing [weekly workflow](../../.github/workflows/update-potential-jobs.yml)
starts on Mondays around 09:17 Europe/Stockholm. The paper stage runs after the
employer check, even when that check fails. For an independent refresh, choose
**Actions → Update potential jobs and Radio SLAM papers → Run workflow → papers**.
The workflow publishes only `papers.json` and `index.html` for this stage. A final
step requests a single GitHub Pages build if needed and checks that the live
HTML matches the refreshed pages.

## Discovery

- [arXiv](https://info.arxiv.org/help/api/user-manual.html) supplies the latest
  versions and abstracts from three searches ordered by last update. Each checks
  up to 100 records. The client uses one connection at a time and spaces requests
  by at least 3.2 seconds. See [arXiv API terms](https://info.arxiv.org/help/api/tou.html).
- [Crossref](https://www.crossref.org/documentation/retrieve-metadata/rest-api/)
  contributes up to 60 works per title query published since 2024. The journal
  or proceedings record supplies venue and publication date where available.
- [OpenAlex](https://help.openalex.org/api/) contributes up to 60 recent works
  since 2025. Rate limits can reduce coverage. The archive reports the searches
  completed for each source and retains earlier records on partial failure.

The scope includes radio and multipath SLAM, related signal processing, bounds,
and RF Gaussian splatting. The searches are selective. They do not guarantee
complete coverage of every conference or archive. Edit the queries and matching
rules in `scripts/paper_sources.py`.

Exact arXiv IDs, DOIs or OpenAlex identifiers take precedence for deduplication.
A matching normalized title and first-author surname can connect records when
their identifiers do not conflict. Merged entries preserve old bookmark IDs.
Changed arXiv versions invalidate earlier reading notes. A new DOI or revision
is flagged for seven calendar days. The initial import is the baseline.
Dates shown in the list use first submission or publication with the precision
supplied by the index. **Recently updated** includes later revisions.

**Best match** rewards technical overlap, direct relevance to joint pose and
map estimation, recent publication or revision, newly detected records and
available section reviews. A topic tag can refer to a comparison method.
The **Review** menu distinguishes the available evidence, relevance and changes
detected this week.

## API use

Provide `OPENAI_API_KEY` through an encrypted GitHub Actions repository secret
or a local process environment. Never put it in tracked files, static assets
or client-side scripts. Source links are built from validated identifiers.
The model receives source text as untrusted data through the Responses API
with structured output, no tools and `store: false`. The archive omits raw
abstracts, article text, prompts, credentials and provider responses.

- Abstract notes use `gpt-6-luna` for up to 100 uncached papers in 25 batches.
  Each must supply a short matching fragment of its own abstract. Missing
  abstracts or rejected outputs leave a metadata-only entry.
- Up to three high-priority papers per ISO week receive additional readings
  from selected arXiv HTML sections with `gpt-6.1-terra`. The script checks
  the title, version, section ID and a matching fragment for each linked field.
  Unavailable article HTML leaves the abstract review intact. The notes are
  a reading aid. Verify technical claims in the linked paper.
- The paper stage limits one run to 28 API requests and an estimated USD 0.55
  of text usage. The separate job stage limits one run to 20 requests and
  an estimated USD 0.16. Retries count against the same budgets. Manual runs
  and pushes triggering a refresh have separate allowances. These are local
  estimates based on input bytes, output token limits and configured rates.
  Check [current pricing](https://developers.openai.com/api/docs/pricing)
  before changing `RATES` in `scripts/watch_api.py`. Use the platform usage
  dashboard for actual charges.

## Local checks and recovery

Python 3.12 and its standard library are sufficient for discovery and rendering.
Run from the repository root. Tests and render checks are offline.

```sh
python3 -m unittest discover -s tests -p 'test_paper*.py'
python3 scripts/render_papers.py --check
node --check work/papers/papers.js
python3 scripts/build-search-index.py --check
```

Run `python3 scripts/update_papers.py` to refresh the archive. Add
`--metadata-only` to skip model requests, or `--output /tmp/papers.json`
to use a separate archive. Rebuild the public page with
`python3 scripts/render_papers.py`. Edit `template.html` for layout changes.

When every source fails the refresh exits unsuccessfully before writing. If
one fails, check **Sources** for its status and last successful refresh. If a
key is missing or the provider refuses requests, existing notes are reused for
unchanged records and uncached papers remain readable. The page warns when
its snapshot is over nine days old. Re-run the paper stage after recovery.
