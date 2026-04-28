# PlantVillage EDA Summary

- Dataset path: C:\Users\tony_\plant ai\data\raw\archive (2)\PlantVillage\PlantVillage
- Total images: 20638
- Number of classes: 15
- Mean images/class: 1375.87
- Max class size: 3208
- Min class size: 152
- Imbalance ratio (max/min): 21.11
- Healthy images: 3221
- Diseased images: 17417

## Top 5 classes by count
- Tomato__Tomato_YellowLeaf__Curl_Virus: 3208
- Tomato_Bacterial_spot: 2127
- Tomato_Late_blight: 1909
- Tomato_Septoria_leaf_spot: 1771
- Tomato_Spider_mites_Two_spotted_spider_mite: 1676

## Bottom 5 classes by count
- Potato___healthy: 152
- Tomato__Tomato_mosaic_virus: 373
- Tomato_Leaf_Mold: 952
- Pepper__bell___Bacterial_spot: 997
- Tomato_Early_blight: 1000

## Species-level counts
- Tomato: 16011
- Pepper: 2475
- Potato: 2152

## Data quality checks
- Image read check: 20638 / 20638 success
- Resolution check: all images are 256x256
- Non-image file(s) found: svn-r6Yb5c

## Notes
- There is duplicated folder nesting: outer PlantVillage + inner PlantVillage with same class set.
- For training, use inner path only to avoid duplication leakage.
