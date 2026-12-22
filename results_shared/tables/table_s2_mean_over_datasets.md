**Unweighted mean over the six test sets**

| Model | Training | Accuracy | Macro-F1 | Balanced accuracy | Macro AUROC |
|---|---|---|---|---|---|
| ResNet | Separate | 0.861 | 0.757 | 0.789 | 0.937 |
| ResNet | Shared | 0.887 | 0.788 | 0.804 | 0.937 |
| ResNet + Transformer | Separate | 0.880 | 0.777 | 0.800 | 0.947 |
| ResNet + Transformer | Shared | 0.903 | 0.815 | 0.838 | 0.960 |
| CNN + BiGRU | Separate | 0.872 | 0.775 | 0.811 | 0.938 |
| CNN + BiGRU | Shared | 0.916 | 0.831 | 0.865 | 0.962 |
| ECGFounder | Separate | 0.918 | 0.824 | 0.847 | 0.963 |
| ECGFounder | Shared | 0.934 | 0.863 | 0.873 | 0.968 |
| CLEF | Separate | 0.821 | 0.684 | 0.728 | 0.871 |
| CLEF | Shared | 0.875 | 0.769 | 0.801 | 0.941 |
