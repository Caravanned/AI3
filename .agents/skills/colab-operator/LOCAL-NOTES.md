# Local notes: colab CLI on this machine

The bundled `SKILL.md` is unmodified vendor documentation for `google-colab-cli 0.8.0`.
These notes record machine-specific findings only.

## Install state
- `colab` lives at `C:/Program Files/Python315/Scripts/colab.exe` (Python 3.15).
- Fixed on 2026-12-01 by installing `click`, `packaging`, `prompt-toolkit`, `pygments`
  into the user site-packages (`%APPDATA%/Python/Python315/site-packages`). Before that,
  every invocation died with `ModuleNotFoundError: No module named 'click'`.
- The installed CLI defaults to `--auth=oauth2` and exposes: new, sessions, status, stop,
  restart-kernel, exec, repl, run, ls, upload/download, edit, rm, install, drivemount, log,
  ssh, pay, url, whoami, version, update, readme, skill.
- There is no `--version` flag; use `colab version`.

## Known blocker: inaccessible lock files
`~/.config/colab-cli/settings.json.lock` and `sessions.json.lock` (0 bytes, dated
2026-11-25) carry a DACL the current user cannot read, open, or delete. Any command that
touches settings state therefore aborts with:

    PermissionError: [WinError 5] Access is denied ... settings.json.lock

Only `colab --help`, `colab version`, and `colab skill` avoid that path.

### Workaround (no admin needed)
Point the CLI at a different home so its `~/.config/colab-cli` resolves elsewhere:

    $env:HOME = "$env:LOCALAPPDATA\colab-home"; colab exec --help   # verified working

### Permanent fix (needs an elevated prompt)
    takeown /f "$env:USERPROFILE\.config\colab-cli\settings.json.lock" /a
    takeown /f "$env:USERPROFILE\.config\colab-cli\sessions.json.lock" /a
    icacls "$env:USERPROFILE\.config\colab-cli" /reset /T /C

## Notebook execution
`colab exec -s <session> -f nb.ipynb` runs each code cell and writes
`<basename>_output.ipynb` beside the input. `colab log -s <session> -o out.ipynb`
exports session history as a notebook. Auth (`colab --auth=adc` with re-minted ADC, or
`oauth2`) must be resolved interactively before any session command works.
