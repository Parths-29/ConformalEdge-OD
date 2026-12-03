# GitHub setup

The existing repository is public: https://github.com/Parths-29/ConformalEdge-OD
The project belongs to Parth Sharma. New commits use the repository-local Git identity
`Parth Sharma <211300657+Parths-29@users.noreply.github.com>` so GitHub associates commits
with the verified Parths-29 account; external research retains its citations.
No previous commit history was rewritten. No additional co-author trailers are added.

The requested eight topics and six phase issues were created with GitHub CLI.
Issue URLs are https://github.com/Parths-29/ConformalEdge-OD/issues/1 through `/6`.

## Project board permission blocker

The existing credential has `gist`, `repo`, and `workflow` scopes. GitHub GraphQL explicitly
rejected the Project lookup with `INSUFFICIENT_SCOPES` (requires `read:project` for lookup;
`project` for creation and editing). No Project board has been created.

Exact PowerShell commands to authorize the CLI and create/link the roadmap:

```powershell
winget install --id GitHub.cli --exact
# Open a fresh PowerShell after installation, then:
Set-Location "$env:USERPROFILE/Desktop/ConformalEdge-OD"
gh auth login --hostname github.com --git-protocol https --web --scopes repo,workflow,project
powershell -ExecutionPolicy Bypass -File scripts/setup_github.ps1
```

The script reuses an existing roadmap if present, links the phase issues and uses the
default Todo / In Progress / Done status field. Closed phase issues are marked Done.
Use the project's layout menu to choose **Board** and group by **Status**; GitHub CLI
does not currently expose layout mutation. Do not publish a version tag before Phases 1–5 finish.

A browser fallback was attempted during final implementation. Computer-use policy could not
verify Chrome's current URL, so browser control was stopped. It did not create the Project.
