param(
    [string]$Sequence = "fr1_xyz",
    [string]$OutDir = "data"
)

$sequences = @{
    "fr1_xyz"   = "freiburg1/rgbd_dataset_freiburg1_xyz.tgz"
    "fr1_desk"  = "freiburg1/rgbd_dataset_freiburg1_desk.tgz"
    "fr2_desk"  = "freiburg2/rgbd_dataset_freiburg2_desk.tgz"
    "fr3_long"  = "freiburg3/rgbd_dataset_freiburg3_long_office_household.tgz"
}

if (-not $sequences.ContainsKey($Sequence)) {
    Write-Error "未知序列: $Sequence。可选: $($sequences.Keys -join ', ')"
    exit 1
}

$url = "https://cvg.cit.tum.de/rgbd/dataset/$($sequences[$Sequence])"
$archive = Join-Path $OutDir "$Sequence.tgz"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

if (-not (Test-Path $archive)) {
    Write-Host "下载 $url"
    Invoke-WebRequest -Uri $url -OutFile $archive
} else {
    Write-Host "压缩包已存在: $archive"
}

Write-Host "解压到 $OutDir"
tar -xzf $archive -C $OutDir

$folderName = [System.IO.Path]::GetFileNameWithoutExtension($sequences[$Sequence])
$folder = Join-Path $OutDir $folderName
Write-Host "完成: $folder"
