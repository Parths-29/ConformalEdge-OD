# Run after gh auth login --web --scopes repo,workflow,project.
$ErrorActionPreference = 'Stop'
$repoName = 'Parths-29/ConformalEdge-OD'
$ownerName = 'Parths-29'
$boardTitle = 'ConformalEdge-OD roadmap'

function Invoke-GhJson {
    param([string[]]$Arguments)
    $result = & gh @Arguments
    if ($LASTEXITCODE -ne 0) { throw "GitHub CLI failed: $($Arguments[0])" }
    return ($result | ConvertFrom-Json)
}

$account = Invoke-GhJson -Arguments @('api', 'user')
if ($account.login -ne $ownerName) { throw 'Sign in to GitHub as Parths-29 first.' }
$projects = Invoke-GhJson -Arguments @('project', 'list', '--owner', $ownerName, '--format', 'json')
$board = $projects.projects | Where-Object title -eq $boardTitle | Select-Object -First 1
if (-not $board) {
    $board = Invoke-GhJson -Arguments @('project', 'create', '--owner', $ownerName,
        '--title', $boardTitle, '--format', 'json')
}
& gh project link $board.number --owner $ownerName --repo $repoName
if ($LASTEXITCODE -ne 0) { throw 'Could not link project to repository.' }
$fields = Invoke-GhJson -Arguments @('project', 'field-list', [string]$board.number,
    '--owner', $ownerName, '--format', 'json')
$statusField = $fields.fields | Where-Object name -eq 'Status'
if (-not $statusField) { throw 'Expected default Status field.' }
foreach ($expectedStatus in @('Todo', 'In Progress', 'Done')) {
    if (-not ($statusField.options | Where-Object { ($_.name -replace '\s', '') -eq
        ($expectedStatus -replace '\s', '') })) { throw "Missing status: $expectedStatus" }
}
$issues = Invoke-GhJson -Arguments @('issue', 'list', '--repo', $repoName, '--state', 'all',
    '--json', 'number,title,url,state', '--limit', '100')
foreach ($issue in ($issues | Where-Object title -Match '^Phase [1-6]:')) {
    $item = Invoke-GhJson -Arguments @('project', 'item-add', [string]$board.number,
        '--owner', $ownerName, '--url', $issue.url, '--format', 'json')
    $targetStatus = if ($issue.state -eq 'CLOSED') { 'Done' } elseif (
        $issue.title -like 'Phase 1:*') { 'InProgress' } else { 'Todo' }
    $option = $statusField.options | Where-Object { ($_.name -replace '\s', '') -eq $targetStatus }
    & gh project item-edit --id $item.id --project-id $board.id --field-id $statusField.id `
        --single-select-option-id $option.id
    if ($LASTEXITCODE -ne 0) { throw "Could not update issue $($issue.number) status." }
}
Write-Output $board.url
Write-Output 'Open the project and choose Board layout, grouped by Status.'
