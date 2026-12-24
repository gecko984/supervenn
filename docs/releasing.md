# Releasing supervenn

Publishing is deliberately manual. No push, tag, or GitHub Release triggers an upload.
A maintainer starts `.github/workflows/publish.yml` from the GitHub UI, and the
protected `pypi` environment requires a second approval before anything is uploaded.

## How it works

The workflow uses [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/)
with GitHub Actions OIDC. It does not use a PyPI password, API token, or repository
secret. PyPI verifies the repository, workflow, and environment and issues a
short-lived, project-scoped token for the upload.

The version is the static value in `pyproject.toml`. This workflow does not derive it
from a tag, accept a version override, create a tag, or create a GitHub Release.
It builds exactly the version committed to the selected branch. Before uploading,
it runs the full CI workflow, lints, type-checks, validates the distributions with
Twine, requires a matching section in [CHANGELOG.md](../CHANGELOG.md), and refuses a
version that is already present on PyPI.

## One-time setup

1. On [PyPI's supervenn publishing settings](https://pypi.org/manage/project/supervenn/settings/publishing/),
   add a GitHub Trusted Publisher with:
   - Owner: `gecko984`
   - Repository name: `supervenn`
   - Workflow name: `publish.yml`
   - Environment name: `pypi`

   This is the only step that requires access to the PyPI project. It needs to be
   done once by a project owner, or updated if the repository or workflow moves.

2. In the GitHub repository, open **Settings → Environments → `pypi`**. Configure a
   deployment branch policy that allows only `master`, and add the maintainer as a
   required reviewer.

No GitHub secrets are needed.

## Publishing a release

1. Decide the new version. Move the relevant `Unreleased` notes in
   [CHANGELOG.md](../CHANGELOG.md) under a matching heading, for example
   `## [0.6.0] - 2026-12-24`, and update the `version` field in `pyproject.toml`.
   Commit and merge both changes on `master`. The manual publishing workflow never
   changes the version or the changelog. The first release after dropping the old
   Python support is recommended to be `0.6.0`, because the supported-interpreter
   change is breaking.
2. On GitHub, open **Actions → Publish to PyPI → Run workflow**, select the `master`
   branch, and start the run.
3. Wait for the CI and build jobs to pass, then approve the `pypi` deployment in the
   GitHub UI. Nothing is sent to PyPI before that approval.
4. Verify the new version on PyPI. The run does not create a Git tag or GitHub
   Release; add those separately if you want them.

A dispatch from any branch other than `master` will run the checks but will not
build or publish. A version already present on PyPI is rejected before the approval
gate. To retry after a failed upload, fix the problem and use a new version; PyPI
does not allow replacing an uploaded file. If `CHANGELOG.md` has no heading for the
current version, the build job fails before the approval gate. PyPI shows the
changelog through the project's Changelog link.
