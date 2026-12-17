# AGENTS.md: earthdaily-agriculture

Instructions for AI coding assistants (Claude Code, Codex, Cursor, Copilot, Gemini, ...).
`earthdaily-agriculture` 2.9.0-rc1 is the Python client for bulk analytics extraction from the
EarthDaily Agriculture APIs: vegetation indices, weather, crop identification, emergence,
harvest, scores, sustainability and regional indicators.

If the user pointed you at this repository to **start a project**, follow "Scaffold a new
project" below. It creates a complete, ready-to-run client project; you do not need to read the
package source first. If the user wants to work on this repository itself, see "Working on
this repository".

## Scaffold a new project

The result is a folder with a starter notebook, a workflow file, deployment files, the
documentation under `docs/`, and an `AGENTS.md` + `CLAUDE.md` + extractor skill that take over
from this file.

### 1. Ask the user, then confirm

- **Project folder**: name and location. The folder name becomes the project slug
  (lowercase, `-` or `_`, no spaces). The folder must be new or empty.
- **One-line description** of the project.
- **Environment**: `prod` (default) or `preprod`.

Requirements: Python 3.10 or newer (3.12 recommended) and `git`. Without `git`, download and
unzip `https://github.com/earthdaily/earthdaily-agriculture/archive/refs/tags/v2.9.0-rc1.zip`
in place of the clone.

### 2. Run the bootstrap

`<project>` is the project folder, `<src>` a scratch folder for the template (a temporary
directory works; it can be deleted afterwards). On Windows the venv Python is
`.venv\Scripts\python`; elsewhere it is `.venv/bin/python`.

```bash
git clone --depth 1 --branch v2.9.0-rc1 https://github.com/earthdaily/earthdaily-agriculture.git <src>
mkdir <project> && cd <project>
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install "earthdaily-agriculture==2.9.0-rc1" cookiecutter
.venv/bin/python <src>/init_project.py --template <src> --target . --non-interactive \
    --environment prod --project-description "<one-line description>"
.venv/bin/python -m pip install -r requirements.txt
```

Run `init_project.py` with the venv's Python: the template generates the project's AI context
by importing the package, which is installed only there.

`init_project.py` also installs a personal Claude Code skill in
`~/.claude/skills/earthdaily-agriculture/` when none exists. Tell the user. To keep it inside the
project instead, set `EDAGRO_PERSONAL_SKILL_DIR` before running it.

### 3. Check the result

These must exist in `<project>`:

```text
AGENTS.md
CLAUDE.md
.claude/skills/earthdaily-agriculture/SKILL.md
.env.template
requirements.txt
configuration/workflow.yml
EDAgriculture_<project>.ipynb
docs/
```

If `<project>/AGENTS.md` is missing, the script printed a warning saying why: most often
`init_project.py` ran with a Python that does not have the package installed.

### 4. Credentials (the user does this)

Copy `.env.template` to `.env` and ask the user to fill it in. **Never ask for credentials in the
chat, never read or print `.env`, never commit it.** The user needs EarthDaily Agriculture API
credentials (`PROD_API_*`) and, recommended, an EarthDaily API token (`PROD_EDS_API_TOKEN`) from
https://console.earthdaily.com (account > API tokens). Trial access:
https://earthdaily.com/ag-contact.

### 5. Hand over

From here, the project's own `AGENTS.md` is the guide. Point the user to the starter notebook
`<project>/EDAgriculture_<project>.ipynb` (if they use Jupyter, register the venv as a kernel
with `.venv/bin/python -m ipykernel install --user --name <project>`), or to
`<project>/configuration/workflow.yml` for a scripted run.

## Add the package to an existing project

```bash
pip install "earthdaily-agriculture==2.9.0-rc1"
```

Start with `docs/01 - Quick_Start_Guide.md`; `docs/12 - AI enablement.md` explains how to
generate the extractor skill for an existing project.

## Working on this repository

- Package source: `src/earthdaily/agriculture/`; tests: `tests/`; project template:
  `project_template/` (rendered by `init_project.py`).
- Install for development: `pip install -e ".[test]"`, then `python -m pytest tests/`.
- Every extractor inherits `BaseExtractor` and follows `setup_<type>_parameters()` then
  `process_<type>_bulk_parallel()`. `docs/15 - API_reference.md` lists them all.
- Credentials template: `template.env`. Never commit a `.env`.

## Documentation

- In this repository: `docs/` (start with `docs/index.md`).
- Online: https://docs.earthdaily.com/agro/
