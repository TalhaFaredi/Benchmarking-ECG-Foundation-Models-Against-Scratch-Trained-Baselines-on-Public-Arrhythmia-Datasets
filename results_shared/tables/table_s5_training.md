**Training of the shared models**

| Model | Seed | Parameters | Epochs run | Selected epoch | Mean val. macro-F1 | Minutes |
|---|---|---|---|---|---|---|
| ResNet | 42 | 1,639,401 | 18 | 12 | 0.861 | 79 |
| ResNet | 43 | 1,639,401 | 18 | 12 | 0.854 | 79 |
| ResNet | 44 | 1,639,401 | 14 | 8 | 0.849 | 62 |
| ResNet + Transformer | 42 | 984,009 | 16 | 10 | 0.877 | 154 |
| ResNet + Transformer | 43 | 984,009 | 10 | 4 | 0.878 | 96 |
| ResNet + Transformer | 44 | 984,009 | 14 | 8 | 0.884 | 106 |
| CNN + BiGRU | 42 | 533,609 | 16 | 10 | 0.896 | 38 |
| CNN + BiGRU | 43 | 533,609 | 11 | 5 | 0.887 | 27 |
| CNN + BiGRU | 44 | 533,609 | 14 | 8 | 0.894 | 31 |
| ECGFounder | 42 | 30,665,817 | 17 | 11 | 0.884 | 251 |
| ECGFounder | 43 | 30,665,817 | 17 | 11 | 0.884 | 198 |
| ECGFounder | 44 | 30,665,817 | 19 | 13 | 0.883 | 231 |
| CLEF | 42 | 30,665,817 | 20 | 14 | 0.831 | 287 |
| CLEF | 43 | 30,665,817 | 20 | 14 | 0.823 | 244 |
| CLEF | 44 | 30,665,817 | 18 | 12 | 0.828 | 123 |
