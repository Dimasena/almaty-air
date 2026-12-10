# CI workflows (not active yet)

These GitHub Actions files are parked here because the token that pushed the repo
had no `workflow` scope. To activate them:

```bash
gh auth refresh -s workflow
mkdir -p .github/workflows && git mv ci/*.yml .github/workflows/
git commit -m "Activate CI" && git push
```

- `pages.yml` publishes `site/` to GitHub Pages (Settings → Pages → Source: GitHub Actions; needs a public repo on a free plan).
- `reproduce.yml` reruns the pipeline on every pull request.
