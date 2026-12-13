#!/usr/bin/env bash
# Run only after the offline checks on the trusted main branch.
set -euo pipefail

case "$1" in
  jobs)
    outputs=(career/potential-jobs/{jobs.json,index.html})
    inputs=(scripts/{crawl-potential-jobs,render-potential-jobs,review_jobs}.py career/job-sources.json career/potential-jobs/template.html)
    message='Refresh potential jobs from official employer sources'
    ;;
  papers)
    outputs=(work/papers/{papers.json,index.html})
    inputs=(scripts/{paper_sources,update_papers,review_papers,render_papers}.py work/papers/template.html)
    message='Refresh Radio SLAM papers and reading notes'
    ;;
  *) exit 2 ;;
esac
inputs+=(scripts/watch_api.py scripts/publish-watch.sh .github/workflows/update-potential-jobs.yml)
git add -- "${outputs[@]}"
if git diff --cached --quiet; then
  echo "changed=false" >> "$GITHUB_OUTPUT"
  exit 0
fi
git config user.name 'github-actions[bot]'
git config user.email '41898282+github-actions[bot]@users.noreply.github.com'
git commit -m "$message" -- "${outputs[@]}"
for attempt in 1 2 3; do
  if git push origin HEAD:main; then
    echo "changed=true" >> "$GITHUB_OUTPUT"
    exit 0
  fi
  # Only replay onto unrelated changes. Never overwrite another refresh.
  git fetch origin main
  if ! git diff --quiet HEAD...origin/main -- "${inputs[@]}" "${outputs[@]}"; then
    echo 'Refresh files changed during this run. Preserving the newer version.'
    exit 1
  fi
  git rebase origin/main
  if [[ "$1" == jobs ]]; then
    python3 scripts/render-potential-jobs.py --check
    python3 -m unittest discover -s tests -p 'test_job_*.py'
  else
    python3 scripts/render_papers.py --check
    python3 -m unittest discover -s tests -p 'test_paper*.py'
  fi
  python3 scripts/build-search-index.py --check
done
exit 1
