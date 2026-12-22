**Models (identical readout and training protocol for all)**

| Model | Initial weights | Input rate | Parameters |
|---|---|---|---|
| ResNet | random | 250 Hz | 1,636,354 - 1,637,315 |
| ResNet + Transformer | random | 250 Hz | 980,610 - 982,147 |
| CNN + BiGRU | random | 250 Hz | 530,594 - 531,843 |
| ECGFounder | pre-trained (1-lead release) | 500 Hz | 30,656,050 - 30,658,579 |
| CLEF | pre-trained (1-lead release) | 500 Hz | 30,656,050 - 30,658,579 |

Parameter counts differ slightly between datasets (number of leads in the first layer, number of classes in the head); exact counts per dataset in `table2_models.csv`.
