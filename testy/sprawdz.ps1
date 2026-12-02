# Test poprawnosci: 60 losowych malych instancji, optimum policzone pelnym przegladem permutacji
# (zapisane w pliku jako "upper bound"). Kazdy wariant musi trafic dokladnie w optimum.
# Uruchomienie z folderu projektu:  .\testy\sprawdz.ps1

$warianty = @(
    @("seq"),
    @("omp", "1"),
    @("omp", "4", "--depth", "2"),
    @("ws", "1"),
    @("ws", "4", "--depth", "1"),
    @("ws", "8", "--depth", "2"),
    @("ws", "3", "--depth", "0"),
    @("seq", "--lb", "1"),
    @("ws", "4", "--lb", "2")
)

$bledy = 0
$liczba = 0
foreach ($plik in Get-ChildItem "testy\r*") {
    foreach ($w in $warianty) {
        $out = .\bb.exe $plik.FullName @w
        $liczba++
        if (($LASTEXITCODE -ne 0) -or -not ($out -match "zgodne")) {
            $bledy++
            Write-Host "BLAD: $($plik.Name) $($w -join ' ')"
        }
    }
}
Write-Host "Przebiegi: $liczba, bledy: $bledy"

# Instancje Taillarda: liczba wezlow wersji sekwencyjnej musi byc dokladnie taka jak ponizej
$oczekiwane = @{ "tai6_4_0" = 8; "tai20_5_0" = 6849; "tai20_10_0" = 675454 }
foreach ($inst in $oczekiwane.Keys) {
    $out = .\bb.exe "dane\$inst" seq
    $wezly = ($out | Select-String "Odwiedzone wezly: (\d+)").Matches[0].Groups[1].Value
    $ok = ([int64]$wezly -eq $oczekiwane[$inst])
    Write-Host ("{0}: wezly {1} (oczekiwane {2}) -> {3}" -f $inst, $wezly, $oczekiwane[$inst], $(if ($ok) {"OK"} else {"BLAD"}))
}
