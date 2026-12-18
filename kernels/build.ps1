# Rebuild kernels/engine.fatbin from kernels/engine.cu (Windows).
#
#   powershell -ExecutionPolicy Bypass -File kernels\build.ps1
#
# Needs the CUDA toolkit (nvcc: on PATH, or under CUDA_PATH) and MSVC
# (cl.exe: on PATH, or found through vswhere). Only someone who changed a
# kernel runs this; cargo never does. The executable that carries the result
# needs neither: it hands the fatbin to the NVIDIA driver.
#
# Writes engine.fatbin and engine.fatbin.txt (what it was built from), or
# nothing at all when a step fails. `cargo test` compares the hash in the
# .txt with the source, so a kernel edited without a rebuild is caught.

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$nvcc = (Get-Command nvcc -ErrorAction SilentlyContinue).Source
if (-not $nvcc -and $env:CUDA_PATH) { $nvcc = Join-Path $env:CUDA_PATH 'bin\nvcc.exe' }
if (-not $nvcc -or -not (Test-Path $nvcc)) { throw 'nvcc not found: install the CUDA toolkit, or set CUDA_PATH' }

if (-not (Get-Command cl -ErrorAction SilentlyContinue)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path $vswhere)) { throw 'cl.exe not found: install the MSVC build tools' }
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { throw 'cl.exe not found: install the MSVC build tools' }
    # Take over the environment vcvars64.bat sets up.
    cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
    }
}

# Machine code for sm_80 (which every 8.x card runs) and PTX for compute_80,
# which the driver compiles on load for families newer than this toolkit.
$flags = @(
    '-O3', '-std=c++17',
    '-gencode', 'arch=compute_80,code=sm_80',
    '-gencode', 'arch=compute_80,code=compute_80',
    # A compiler newer than this toolkit was released with still builds these kernels.
    '-allow-unsupported-compiler', '-Xcompiler', '/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH'
)

# The source is named by a relative path, so no folder of this machine can
# get into the result; the PTX is looked through all the same.
& $nvcc -ptx engine.cu -o engine.ptx.tmp -O3 -std=c++17 -arch=sm_80 -allow-unsupported-compiler -Xcompiler '/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH' | Out-Null
if ($LASTEXITCODE -ne 0) { Remove-Item engine.ptx.tmp -ErrorAction SilentlyContinue; throw 'nvcc failed (ptx)' }
& $nvcc -fatbin engine.cu -o engine.fatbin.tmp @flags | Out-Null
if ($LASTEXITCODE -ne 0) { Remove-Item engine.ptx.tmp, engine.fatbin.tmp -ErrorAction SilentlyContinue; throw 'nvcc failed (fatbin)' }

$latin = [System.Text.Encoding]::GetEncoding(28591)
$ptx = Get-Content engine.ptx.tmp -Raw
$image = $latin.GetString([System.IO.File]::ReadAllBytes((Join-Path $PSScriptRoot 'engine.fatbin.tmp')))
Remove-Item engine.ptx.tmp
$here = (Resolve-Path ..).Path
$names = @($env:USERNAME, $env:COMPUTERNAME, $here, ($here -replace '\\', '/'), $env:USERPROFILE) | Where-Object { $_ -and $_.Length -ge 4 }
# Any drive path at all in the PTX, which is text; in the image, which is
# machine code where two such bytes can meet by chance, the names only.
foreach ($look in @(@($ptx, ($names + @(':\', ':/'))), @($image, $names))) {
    foreach ($mark in $look[1]) {
        if ($look[0].IndexOf($mark, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
            Remove-Item engine.fatbin.tmp
            throw "the compiled kernels contain `"$mark`": a path or name of this machine got in"
        }
    }
}

# The source's hash with carriage returns left out, so a checkout that
# changed the line endings still agrees.
$bytes = [System.IO.File]::ReadAllBytes((Join-Path $PSScriptRoot 'engine.cu')) | Where-Object { $_ -ne 13 }
$hash = -join ([System.Security.Cryptography.SHA256]::Create().ComputeHash([byte[]]$bytes) | ForEach-Object { $_.ToString('x2') })
$version = (& $nvcc --version | Select-String 'release').Line.Trim()

Move-Item engine.fatbin.tmp engine.fatbin -Force
$note = "source $hash`ncompiler $version`nflags $($flags -join ' ')`n"
[System.IO.File]::WriteAllText((Join-Path $PSScriptRoot 'engine.fatbin.txt'), $note, [System.Text.Encoding]::ASCII)
"engine.fatbin: $((Get-Item engine.fatbin).Length) bytes, from engine.cu $($hash.Substring(0, 12))"
