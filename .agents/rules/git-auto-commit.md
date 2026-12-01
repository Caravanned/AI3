---
trigger: always_on
description: Automatically commit local changes to the AI3 git repository whenever files are created, modified, or regenerated.
---

# Local Git Auto-Commit Policy

After completing any task that creates, edits, or regenerates files in `c:\Users\null\Downloads\AI3`:

1. Check `git status --short` to see modified or untracked project files.
2. If there are changes, stage and commit them locally with a concise, descriptive commit message:
   ```powershell
   git add -A; if ($?) { git commit -m "<concise summary of changes>" }
   ```
3. **Local commits only:** Never `git push` or configure a remote unless the user explicitly asks.
4. **Never stage ignored/sensitive artifacts:** Ensure `.venv*`, `*.rar`, `~$*`, and `.env*` remain excluded via `.gitignore`.
