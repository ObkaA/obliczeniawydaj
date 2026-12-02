# Test poprawnosci wersji MPI na jednym komputerze (kilka procesow MPI lokalnie).
# Wymaga bb.exe skompilowanego z /DUSE_MPI. Uruchomienie z folderu projektu:  .\testy\sprawdz_mpi.ps1

$konfiguracje = @(
    @{ procesy = 2; watki = 1 },
    @{ procesy = 3; watki = 2 },
    @{ procesy = 5; watki = 2 }
)

$bledy = 0
$liczba = 0
foreach ($plik in Get-ChildItem "testy\r*") {
    foreach ($k in $konfiguracje) {
        $out = mpiexec -n $k.procesy .\bb.exe $plik.FullName mpi $k.watki
        $liczba++
        if (($LASTEXITCODE -ne 0) -or -not ($out -match "zgodne")) {
            $bledy++
            Write-Host "BLAD: $($plik.Name) procesy=$($k.procesy) watki=$($k.watki)"
        }
    }
}
Write-Host "Przebiegi MPI: $liczba, bledy: $bledy"

foreach ($inst in "tai20_5_0", "tai20_10_0") {
    $out = mpiexec -n 3 .\bb.exe "dane\$inst" mpi 4
    $ok = [bool]($out -match "zgodne")
    $czas = ($out | Select-String "Czas wykonania algorytmu: ([\d.,]+)").Matches[0].Groups[1].Value
    Write-Host ("{0} (3 procesy x 4 watki): {1}, czas {2} ms" -f $inst, $(if ($ok) {"OK"} else {"BLAD"}), $czas)
}
