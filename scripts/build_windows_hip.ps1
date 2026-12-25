# Builds the HIP engine on Windows from a clean tree: ragon-serve.exe and ragon-run.exe with structured output,
# the host tools and the host tests.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_windows_hip.ps1 -Build <dir> [-Test -Model <dir>]
#     [-HipPath <TheRock build or install>] [-VcpkgRoot <vcpkg>] [-XgrammarPrefix <dir>]
#
# Needs: Visual Studio 2022 (or its Build Tools) with the C++ workload, for vcvars64, cmake and ninja;
# -HipPath (default HIP_PATH) = a TheRock build or install (bin\ and lib\llvm\bin\clang++.exe); -VcpkgRoot
# (default VCPKG_ROOT) = a vcpkg with the x64-windows triplet holding icu, pcre2, nlohmann-json, openssl,
# libjpeg-turbo, libpng and libwebp; -XgrammarPrefix (default RAGON_XGRAMMAR_PREFIX) = the install prefix of XGrammar, the grammar
# library's dependency (cmake/grammar.cmake): when it holds no lib\xgrammar.lib, the script builds the release pinned
# in scripts/build_xgrammar.sh there once, C++ core only, with the engine's own clang++ and C runtime (a static
# archive must match both). -Test runs ctest with vcpkg's DLLs on PATH and every test must run: the grammar and
# structured tests read the model's tokenizer.json, so -Test needs -Model <model directory> (or RAGON_TOKENIZER_JSON
# naming the file) and stops before building without one; a test that still skips fails the script. The build
# directory is created fresh; nothing outside it and the XGrammar prefix is written.
param(
  [Parameter(Mandatory = $true)][string]$Build,
  [string]$Source = '',
  [string]$HipPath = $env:HIP_PATH,
  [string]$VcpkgRoot = $env:VCPKG_ROOT,
  [string]$XgrammarPrefix = $env:RAGON_XGRAMMAR_PREFIX,
  [switch]$Test,
  [string]$Model = '',  # with -Test: the model directory whose tokenizer.json the grammar and structured tests read
  [switch]$KeepGoing  # build every target that can be built, past the first failure (ninja -k 0)
)
$ErrorActionPreference = 'Stop'
if (-not $Source) { $Source = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path) }  # the tree this script is in
if (-not $HipPath -or -not (Test-Path "$HipPath\lib\llvm\bin\clang++.exe")) {
  throw '-HipPath (or HIP_PATH) must name a TheRock build or install'
}
if (-not $VcpkgRoot -or -not (Test-Path "$VcpkgRoot\installed\x64-windows")) {
  throw '-VcpkgRoot (or VCPKG_ROOT) must name a vcpkg with the x64-windows triplet'
}
if (-not $XgrammarPrefix) { throw '-XgrammarPrefix (or RAGON_XGRAMMAR_PREFIX) must name the XGrammar install prefix' }
if ($Test) {
  if ($Model) { $env:RAGON_TOKENIZER_JSON = Join-Path $Model 'tokenizer.json' }
  if (-not $env:RAGON_TOKENIZER_JSON -or -not (Test-Path $env:RAGON_TOKENIZER_JSON)) {
    $why = if ($env:RAGON_TOKENIZER_JSON) { "not found: $env:RAGON_TOKENIZER_JSON" } else { 'none given' }
    throw "-Test needs -Model <model directory> holding tokenizer.json (or RAGON_TOKENIZER_JSON naming the file): the grammar and structured tests read it ($why)"
  }
  # ctest runs each test in its build directory, so a relative path would name another file there.
  $env:RAGON_TOKENIZER_JSON = (Resolve-Path $env:RAGON_TOKENIZER_JSON).Path
}
# Both are resolved before vcvars64, which sets VCPKG_ROOT to Visual Studio's bundled vcpkg.
$hip = (Resolve-Path $HipPath).Path
$vcpkg = ((Resolve-Path $VcpkgRoot).Path -replace '\\', '/') + '/installed/x64-windows'
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'no Visual Studio with the C++ x64 tools' }

# The MSVC environment (the Windows SDK, the C runtime's libraries, lld-link's search path), with HIP_PATH's own
# tools kept off PATH so CMake and Ninja are Visual Studio's.
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object {
  if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] }
}
$env:PATH = (($env:PATH -split ';') | Where-Object { $_ -and -not $_.StartsWith($hip, [StringComparison]::OrdinalIgnoreCase) }) -join ';'
$cmake = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
$ninja = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"

$h = $hip -replace '\\', '/'
New-Item -ItemType Directory -Force $XgrammarPrefix | Out-Null
$xg = (Resolve-Path $XgrammarPrefix).Path -replace '\\', '/'
if (-not (Test-Path "$xg/lib/xgrammar.lib")) {
  # The pin is build_xgrammar.sh's (one release for every platform), checked by commit sha before it is built.
  $pin = Get-Content (Join-Path $Source 'scripts\build_xgrammar.sh')
  $tag = ($pin | Select-String '^XGRAMMAR_TAG=(.+)$').Matches[0].Groups[1].Value
  $sha = ($pin | Select-String '^XGRAMMAR_SHA=(.+)$').Matches[0].Groups[1].Value
  $url = ($pin | Select-String '^XGRAMMAR_URL=(.+)$').Matches[0].Groups[1].Value
  $src = "$xg/src"
  if (Test-Path $src) { Remove-Item -Recurse -Force $src }
  & git clone --quiet --branch $tag --depth 1 $url $src
  if ($LASTEXITCODE) { throw "XGrammar clone failed ($LASTEXITCODE)" }
  $got = (& git -C $src rev-parse HEAD).Trim()
  if ($got -ne $sha) { throw "XGrammar $tag is $got, expected $sha; refusing to build" }
  & git -C $src submodule update --quiet --init --depth 1 3rdparty/dlpack
  if ($LASTEXITCODE) { throw "XGrammar dlpack submodule failed ($LASTEXITCODE)" }
  # XGrammar's cmake/config.cmake sets its Python bindings ON with a plain set(); a config.cmake in the build
  # directory is read first and replaces it (as build_xgrammar.sh does). Its flags carry -Werror and -flto=auto:
  # no LTO, as on Linux, so the archive is plain objects; and its warnings stay warnings, since upstream builds
  # Windows with MSVC and clang for the MSVC target finds 3 more kinds (the CRT's deprecations, GCC pragmas, a
  # missing return after its unreachable macro).
  New-Item -ItemType Directory -Force "$src/build-ragon" | Out-Null
  @('set(XGRAMMAR_BUILD_PYTHON_BINDINGS OFF)', 'set(XGRAMMAR_BUILD_CXX_TESTS OFF)', 'set(XGRAMMAR_ENABLE_CPPTRACE OFF)',
    'set(XGRAMMAR_ENABLE_COVERAGE OFF)', 'set(XGRAMMAR_ENABLE_INTERNAL_CHECK OFF)') | Set-Content "$src/build-ragon/config.cmake"
  & $cmake -S $src -B "$src/build-ragon" -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_CXX_COMPILER=$h/lib/llvm/bin/clang++.exe" "-DCMAKE_C_COMPILER=$h/lib/llvm/bin/clang.exe" `
    "-DCMAKE_INSTALL_PREFIX=$xg" "-DCMAKE_CXX_FLAGS=-fno-lto -Wno-error -D_CRT_SECURE_NO_WARNINGS"
  if ($LASTEXITCODE) { throw "XGrammar configure failed ($LASTEXITCODE)" }
  & $cmake --build "$src/build-ragon"
  if ($LASTEXITCODE) { throw "XGrammar build failed ($LASTEXITCODE)" }
  & $cmake --install "$src/build-ragon"
  if ($LASTEXITCODE) { throw "XGrammar install failed ($LASTEXITCODE)" }
  @("tag $tag", "sha $sha") | Set-Content "$xg/XGRAMMAR_VERSION"
}
if (Test-Path $Build) { Remove-Item -Recurse -Force $Build }
& $cmake -S $Source -B $Build -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" -DRAGON_BACKEND=hip -DCMAKE_BUILD_TYPE=Release `
  "-DCMAKE_CXX_COMPILER=$h/lib/llvm/bin/clang++.exe" "-DCMAKE_HIP_COMPILER=$h/lib/llvm/bin/clang++.exe" `
  "-DCMAKE_PREFIX_PATH=$vcpkg;$h" "-DCMAKE_HIP_FLAGS=--rocm-device-lib-path=$h/lib/llvm/amdgcn/bitcode" `
  "-DCMAKE_HIP_FLAGS_RELEASE=-O3 -DNDEBUG" "-DCMAKE_EXE_LINKER_FLAGS=" -DRAGON_GRAMMAR=ON "-DRAGON_XGRAMMAR_PREFIX=$xg" `
  -DCMAKE_REQUIRE_FIND_PACKAGE_OpenSSL=ON  # without it the build would leave the advisor and its tests out
if ($LASTEXITCODE) { throw "configure failed ($LASTEXITCODE)" }
if ($KeepGoing) { & $cmake --build $Build -- -k 0 } else { & $cmake --build $Build }
if ($LASTEXITCODE) { throw "build failed ($LASTEXITCODE)" }
if ($Test) {
  # vcpkg's x64-windows triplet is dynamic: the executables load ICU, PCRE2 and the image codecs from its bin.
  $env:PATH = "$vcpkg/bin;$h/bin;$env:PATH" -replace '/', '\'
  & (Join-Path (Split-Path $cmake) 'ctest.exe') --test-dir $Build --output-on-failure | Tee-Object -Variable ct
  if ($LASTEXITCODE) { throw "tests failed ($LASTEXITCODE)" }
  $skipped = @($ct | Where-Object { $_ -match '\(Skipped\)' })
  if ($skipped) { throw "tests skipped, -Test runs every test: $($skipped -join '; ')" }
}
