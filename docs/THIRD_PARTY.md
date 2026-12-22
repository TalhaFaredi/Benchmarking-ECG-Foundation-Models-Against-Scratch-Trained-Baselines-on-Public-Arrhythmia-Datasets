# Third-party sources

The backbone source manifest [study/vendor/SOURCES.json](../study/vendor/SOURCES.json) records the original files and SHA-256 values of the adapted implementations.

| Model | Upstream project | Released checkpoint information |
|---|---|---|
| ECGFounder | [PKUDigitalHealth/ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder) | [Source revision and checksum](../pretrained/ecgfounder.json) |
| CLEF-Medium | [Nokia-Bell-Labs/ecg-foundation-model](https://github.com/Nokia-Bell-Labs/ecg-foundation-model) | [Zenodo record 17572734](https://zenodo.org/records/17572734), [source revision and checksum](../pretrained/clef.json) |

Retained upstream code notices are [ECGFounder MIT license](../study/vendor/LICENSE.ecgfounder) and [CLEF Clear BSD license](../study/vendor/LICENSE.clef). The pretrained metadata preserves the release information recorded during the experiment. Consult the originating release terms for reuse of each checkpoint. Dataset sources and their terms are linked in the [data guide](DATA.md).
