# Packed advisor stage checks on Windows

Run after the Windows GPU window opens for this release. Use the same reviewed engine build, v2 pack manifest and reference digest on the designated pair. Keep the product feature off outside this run. The cut is 24, with one 65,536-token session per half.

## Prepare the references on a CPU build host

Use Python 3.11+ with NumPy and the fetched front half. Supply the manifest file SHA-256 from the approved pack record. This differs from the ModelStore download identity. The reference generator verifies the manifest and assigned file hashes, then reads the three dense layers using the independent CPU model. Keep the printed reference SHA-256 with the evidence. Transfer the resulting reference directory to the front box.

```sh
python3 tests/glm53/packed_reference.py "$FRONT_HALF" "$REFERENCE" \
  --manifest-sha256 "$MANIFEST_SHA256" --tokens 1,42,1024,73
```

## Inventory on both boxes

In an authorized Windows lane slot, open PowerShell in the engine checkout. Use a fresh build directory. The standard HIP build needs the configured TheRock, vcpkg and XGrammar paths. The advisor targets also need the OpenSSL 3 and nlohmann-json development packages in the build prefix. Set the following variables per box. `$Stage` is 0 on the front and 1 on the back. `$Evidence` is a directory shared for this run or copied between the boxes.

```powershell
$Stage = 0
$Build = Join-Path $PWD 'build-packed-205'
$Half = Read-Host 'Fetched half directory'
$Pin = Read-Host 'Approved manifest file SHA-256'
$Evidence = Read-Host 'Evidence directory'
New-Item -ItemType Directory -Force $Evidence | Out-Null
& ./scripts/build_windows_hip.ps1 -Source $PWD -Build $Build
if ($LASTEXITCODE) { throw 'HIP build failed' }
$env:PATH = "$Build;$env:VCPKG_ROOT\installed\x64-windows\bin;$env:HIP_PATH\bin;$env:PATH"
foreach ($Exe in @('ragon-advisor-packed','ragon-packed-gpu-tests','ragon-packed-dense-gpu-tests')) {
    if (-not (Test-Path (Join-Path $Build "$Exe.exe"))) { throw "Missing HIP target $Exe" }
}
foreach ($Test in @('advisor_packed_ops','advisor_packed_gpu','advisor_packed_load','ragon-packed-dense-tests','ragon-packed-dense-gpu-tests','advisor_pair_switch')) {
    & ctest --test-dir $Build --no-tests=error --output-on-failure -R "^$Test$"
    if ($LASTEXITCODE) { throw "Missing or failing fixture $Test" }
}
if ((Get-FileHash (Join-Path $Half 'manifest.json') -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Pin) { throw 'Unexpected pack' }
$Config = Join-Path $Evidence 'packed-check.toml'
[IO.File]::WriteAllText($Config, "[features]`nadvisor_windows_pair = true`n")
$Launch = @('scripts/advisor_pair_launch.py','--config',$Config,'--cuts','24','--engine',(Join-Path $Build 'ragon-advisor-packed.exe'))
$StageArgs = @('--stage',"$Stage",'--manifest-sha256',$Pin)
$Receipt = & python @Launch --packed-check inventory @StageArgs
if ($LASTEXITCODE) { throw "Stage $Stage inventory refused" }
[IO.File]::WriteAllText((Join-Path $Evidence "inventory-$Stage.json"), ($Receipt -join "`n"))
```

Read both receipts before loading either half. Each must report at least 98,304 MiB dedicated. Compare the two different `machine` digests. The inventory hashes the Windows installation identity locally and refuses an unreadable identity. Inventory records memory and the supplied manifest digest; keep the separate file hash check above. The engine charges the larger of measured adapter occupancy and 256 MiB, preserves 12 GiB dedicated, a further 64 MiB driver margin, and 10 GiB each of available host memory and commit. Record the OS-visible RAM and page-file configuration alongside the receipts. Required available system and process commit is the reported planned peak rounded up to MiB plus 10,240 MiB. The host must also accommodate the four pinned windows. Record the page file on **each** box.

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory |
    Out-File (Join-Path $Evidence "ram-$Stage.txt")
Get-CimInstance Win32_PageFileUsage | Select-Object AllocatedBaseSize,CurrentUsage,PeakUsage |
    Out-File (Join-Path $Evidence "pagefile-$Stage.txt")
```

## Single-box load, projection and residual

Copy the other stage's receipt into the evidence directory before proceeding. Run within one hour of the receipts, with the other box idle. A receipt from this installation is refused even when its stage is correct. The same receipt may be reused on the designated pair through 3,600 seconds after inventory. Repeat the inventory if either reading expires. Each command rechecks local admission and releases its allocations on exit. Save exit codes and complete logs.

```powershell
$Peer = Join-Path $Evidence "inventory-$(1-$Stage).json"
$LoadArgs = @('--ckpt',$Half,'--peer-preflight',$Peer)
foreach ($Mode in @('load','projection')) {
    & python @Launch --packed-check $Mode @StageArgs @LoadArgs 2>&1 |
        Tee-Object (Join-Path $Evidence "$Mode-$Stage.log")
    if ($LASTEXITCODE) { throw "$Mode refused or failed" }
}
if ($Stage -eq 0) {
    $Reference = Read-Host 'Pinned reference directory'
    $ReferencePin = Read-Host 'Reference SHA-256 from the CPU run'
    foreach ($Mode in @('prefill','decode')) {
        & python @Launch --packed-check $Mode @StageArgs @LoadArgs --reference $Reference --reference-sha256 $ReferencePin 2>&1 |
            Tee-Object (Join-Path $Evidence "$Mode-0.log")
        if ($LASTEXITCODE) { throw "$Mode parity failed" }
    }
}
```

The load record gives the planned terms, maximum sampled adapter-wide dedicated usage and minimum sampled host, system and process commit headroom. The forced-spill trace on a 65,360 MiB dedicated carve-out recorded 21,461 to 30,389 MiB in the engine process's PDH shared counter. The DXGI LOCAL budget there was 113,383 MiB. The expectation that DXGI NON_LOCAL stays zero on this adapter is an inference. No NON_LOCAL measurement or packed-window pinning measurement is available.

On the first authorized Windows run, retain the `shared_bytes_before_pin` reading and the four `shared_bytes_after_pin` readings. The loader sums valid `GPU Process Memory(*)\Shared Usage` instances belonging to its PID. Missing or invalid process readings refuse admission. Each isolated 64 MiB pin may raise the reading by at most its own size. After the last pin, any rise above the measured baseline refuses the load, starting with the first device allocation. A missing reading is a reason to stop the run and record the refusal.

The projection check exercises two packed impulse inputs. On the front box the reference run checks the query projection and all four residual streams after layers 0, 1 and 2, once in prompt order and once with a persistent state per layer across one-token calls. Each token must have cosine similarity at least 0.9999 and relative L2 error at most 0.015 against the same-pack reference.
