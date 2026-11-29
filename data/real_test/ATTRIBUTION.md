# RescueNet Genuine Test Dataset — Source, Licensing & Attribution

## Dataset Citation

**RescueNet: A High-Resolution UAV Semantic Segmentation Benchmark Dataset for Natural Disaster Damage Assessment**

- **Paper:** Rahnemoonfar, M., Chowdhury, T., & Murphy, R. (2023). *RescueNet: a high resolution UAV semantic segmentation dataset for natural disaster damage assessment.* Scientific Data, **10**, 913.
  DOI: [10.1038/s41597-023-02799-4](https://doi.org/10.1038/s41597-023-02799-4)
- **Official GitHub Repository:** <https://github.com/BinaLab/RescueNet-A-High-Resolution-Post-Disaster-UAV-Dataset-for-Semantic-Segmentation>
- **Official Figshare Data Collection:** <https://springernature.figshare.com/collections/RescueNet_A_High_Resolution_UAV_Semantic_Segmentation_Benchmark_Dataset_for_Natural_Disaster_Damage_Assessment/6647354/1>

## License & Compliance

- **Dataset Imagery & Annotations:** Released by BinaLab / Springer Nature *Scientific Data* under **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (`CC BY-NC-ND 4.0`)** (<https://creativecommons.org/licenses/by-nc-nd/4.0/>).
- **Repository Code License:** MIT License (`Copyright (c) 2023 Bina Lab`) for the dataset repository utilities.
- **Compliance in AeroTriage Odisha:**
  1. All 10 selected JPEG images (`images/*.jpg`) and 10 ground-truth pixel masks (`masks/*_lab.png`) were extracted verbatim from `segmentation-testset.zip` (`https://ndownloader.figshare.com/files/40583084`) with **no modifications or derivative edits** (original SHA-256 checksums recorded in `manifest.json`).
  2. Images are used strictly for non-commercial technical validation of AeroTriage Odisha.
  3. Raw third-party dataset files (`data/real_test/images/`, `data/real_test/masks/`, `RescueNet-classification-test.csv`, and `RescueNet-Segmentation-Dataset-Note.txt`) are excluded from Git tracking via `.gitignore` so third-party `CC BY-NC-ND 4.0` dataset artifacts are not redistributed in source commits.

## Ground-Truth Label Schema vs. AeroTriage MVP Mapping

RescueNet provides two independent ground-truth sources:

1. **Image-level damage classification (`RescueNet-classification-test.csv`):**
   - `Neighborhood_ID = 0`: Superficial Damage
   - `Neighborhood_ID = 1`: Medium Damage
   - `Neighborhood_ID = 2`: Major Damage
   *(Applies to the scene as a whole, including debris/trees/floodwater, rather than separate building vs. road grades.)*
2. **Pixel-level semantic segmentation (`masks/*_lab.png`):**
   - `0: Background`
   - `1: Water` *(Excluded from AeroTriage MVP severity scoring)*
   - `2: Building_No_Damage` -> AeroTriage building domain (`none`)
   - `3: Building_Minor_Damage` -> AeroTriage building domain (`minor`)
   - `4: Building_Major_Damage` -> AeroTriage building domain (`major`)
   - `5: Building_Total_Destruction` -> AeroTriage building domain (`destroyed`)
   - `6: Vehicle` *(Excluded context class)*
   - `7: Road-Clear` -> AeroTriage road domain (`none` / passable)
   - `8: Road-Blocked` -> AeroTriage road domain (moderate–major/blocked road indicator)
   - `9: Tree` *(Excluded unless visibly blocking a road)*
   - `10: Pool` *(Excluded context class)*

## Geographic Coordinate Policy

All RescueNet imagery was captured via DJI Mavic Pro (`FC220`) over Florida following Hurricane Michael. No synthetic Odisha GPS coordinates are invented or attached to RescueNet test locations (`LocationRecord.coordinates = None`), allowing realistic validation of AeroTriage's missing-coordinate geographic mapping safeguards.
