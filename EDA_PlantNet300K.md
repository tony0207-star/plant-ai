# PlantNet-300K EDA Summary

- Source zip: C:\Users\tony_\Downloads\plantnet_300K.zip
- Total images: **306,146**
- Total species(classes): **1,081**
- Split counts: train=243,916, val=31,118, test=31,112
- File extension: all `.jpg` (inside `images/`)

## Class Imbalance
- Min images/species: **4**
- Median images/species: **27**
- Mean images/species: **283.21**
- Max images/species: **9012**
- Max/Min ratio: **2253.00**
- #species with <10 images: **291**
- #species with <20 images: **474**

## Metadata Distribution
- Organ top counts:
  - flower: 176,531
  - leaf: 110,784
  - fruit: 11,277
  - habit: 4,445
  - bark: 2,076
  - other: 993
- License top counts:
  - cc-by-sa: 305,673
  - cc-by-nc: 376
  - cc-by-nc-sa: 97

## Top 5 Species by Image Count
- Daucus carota L. (1363227): 9,012
- Alliaria petiolata (M.Bieb.) Cavara & Grande (1392475): 7,922
- Hypericum perforatum L. (1356022): 7,675
- Centranthus ruber (L.) DC. (1364099): 6,670
- Cirsium vulgare (Savi) Ten. (1355937): 6,474

## Bottom 5 Species by Image Count
- Angelica heterocarpa J.Lloyd (1394549): 4
- Cenchrus clandestinus (Hochst. ex Chiov.) Morrone (1363016): 4
- Tagetes lunulata Ortega (1522377): 4
- Dubouzetia campanulata Pancher ex Brongn. & Gris (1415593): 4
- Tradescantia crassifolia Cav. (1439145): 4

## Notes for Training
- Long-tail is severe; class-balanced sampler/weighted loss is recommended.
- Consider filtering very-low-shot classes or using two-stage fine-tuning.
- Use split from metadata (`train/val/test`) to prevent leakage.