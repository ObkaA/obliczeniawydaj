#!/bin/bash
# Test poprawnosci wersji GPU (Colab / Linux). Uruchomienie z folderu projektu:  bash testy/sprawdz_gpu.sh
# Wymaga programu ./bb skompilowanego nvcc z -DUSE_CUDA.

bledy=0
liczba=0
for plik in testy/r*; do
    for opcje in "gpu --batch 1" "gpu --batch 64" "gpu --batch 4096" "gpu --batch 50 --lb 2" \
                 "hybrid 2" "hybrid 4 --batch 16 --depth 1" "hybrid 8 --batch 64"; do
        out=$(./bb "$plik" $opcje)
        rc=$?
        liczba=$((liczba + 1))
        if [ $rc -ne 0 ] || ! echo "$out" | grep -q "zgodne"; then
            bledy=$((bledy + 1))
            echo "BLAD: $plik $opcje"
        fi
    done
done
echo "Przebiegi GPU i hybrydy: $liczba, bledy: $bledy"

# przy paczce 1 przeszukiwanie musi byc identyczne jak w wersji sekwencyjnej
for inst in tai20_5_0 tai20_10_0; do
    s=$(./bb dane/$inst seq | grep -oE "Odwiedzone wezly: [0-9]+")
    g=$(./bb dane/$inst gpu --batch 1 | grep -oE "Odwiedzone wezly: [0-9]+")
    if [ "$s" == "$g" ]; then echo "$inst: paczka 1 = seq ($s) -> OK"; else echo "$inst: BLAD (seq: $s, gpu: $g)"; fi
done
