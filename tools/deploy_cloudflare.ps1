# Publish app/ to Cloudflare Pages (project "second-look").
# First time on a computer, run:  npx wrangler@4.170.0 login
# Usage:  powershell -File tools/deploy_cloudflare.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$site = Join-Path $env:TEMP "second-look-site"
if (Test-Path $site) { Remove-Item $site -Recurse -Force }
Copy-Item (Join-Path $root "app") $site -Recurse
Remove-Item (Join-Path $site ".htaccess") -ErrorAction SilentlyContinue  # Apache only
npx --yes wrangler@4.170.0 pages deploy $site --project-name second-look --branch main --commit-dirty=true
