param(
    [string]$MediaMtx = "mediamtx",
    [string]$Ffmpeg = "ffmpeg",
    [string]$Video = "",
    [string]$RtspUrl = "rtsp://127.0.0.1:8554/restricted-area"
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$ConfigPath = Join-Path $ProjectRoot "mediamtx.yml"

if ([string]::IsNullOrWhiteSpace($Video)) {
    $Video = Join-Path $ProjectRoot "test.mp4"
}

if (-not (Test-Path $Video)) {
    throw "Video file not found: $Video"
}

if (-not (Get-Command $MediaMtx -ErrorAction SilentlyContinue)) {
    throw "MediaMTX executable not found. Install MediaMTX and add it to PATH, or pass -MediaMtx C:\path\to\mediamtx.exe"
}

if (-not (Get-Command $Ffmpeg -ErrorAction SilentlyContinue)) {
    throw "FFmpeg executable not found. Install FFmpeg and add it to PATH, or pass -Ffmpeg C:\path\to\ffmpeg.exe"
}

Write-Host "Starting MediaMTX with $ConfigPath"
Start-Process -FilePath $MediaMtx -ArgumentList "`"$ConfigPath`"" -WorkingDirectory $ProjectRoot
Start-Sleep -Seconds 2

Write-Host "Publishing $Video to $RtspUrl"
& $Ffmpeg `
    -re `
    -stream_loop -1 `
    -i $Video `
    -an `
    -c:v libx264 `
    -preset veryfast `
    -tune zerolatency `
    -f rtsp `
    -rtsp_transport tcp `
    $RtspUrl
