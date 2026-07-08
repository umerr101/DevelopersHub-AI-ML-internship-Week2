# Multimodal Housing Price Prediction (Images + Tabular Data)

Predicts housing prices by combining structured/tabular data (bedrooms, bathrooms, area,
zipcode) with house images, using transfer learning (frozen pretrained CNN) + a fusion
regression head. Runs comfortably on CPU.

## 1. Setup

```bash
# Clone this project folder structure, then get the dataset:
git clone https://github.com/emanhamed/Houses-dataset.git data/Houses-dataset

# Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

Your folder should look like:

```
housing-multimodal/
├── data/
│   └── Houses-dataset/
│       └── Houses Dataset/
│           ├── HousesInfo.txt
│           ├── 1_bedroom.jpg
│           ├── 1_bathroom.jpg
│           ├── 1_kitchen.jpg
│           ├── 1_frontal.jpg
│           └── ... (535 houses x 4 images = 2140 images)
├── notebooks/
│   └── 01_explore_and_train.ipynb
├── requirements.txt
└── README.md
```

## 2. Run

```bash
jupyter notebook notebooks/01_explore_and_train.ipynb
```

Run all cells top to bottom. On first run, Keras will automatically download the pretrained
MobileNetV2 ImageNet weights (~9 MB) the first time it's needed — this requires a normal
internet connection (no special setup needed on your own machine).

## 3. What's inside the notebook

1. Load and explore the tabular data + verify all images are present (EDA)
2. Preprocess tabular features (scale numeric columns, one-hot encode zipcode)
3. Extract image features using a frozen, pretrained MobileNetV2 (transfer learning — no
   fine-tuning, so it's fast on CPU)
4. Fuse image + tabular features into one vector per house
5. Train three regression models for comparison: tabular-only, image-only, and fused
6. Evaluate all three on a held-out test set using MAE and RMSE, with plots

## Notes on results

On this dataset (535 houses), the **tabular-only** model actually performed best in our test
run, with the fused model in between and image-only weakest. This is a genuinely useful,
realistic finding worth discussing in your write-up — it's not a failure of the pipeline, it
reflects real limitations of the approach:

- The dataset is small (535 houses) for a data-hungry approach like CNN feature fusion
- Room images (bedroom/bathroom/kitchen/frontal) are informal listing-style photos, not
  standardized, and simply averaging 4 image embeddings is a fairly blunt way to combine them
- The CNN backbone is frozen (ImageNet features), so it can't learn what visually matters
  specifically for pricing this type of house

### Ideas to improve fusion performance (good discussion points for your report)
- Fine-tune the last few MobileNetV2 layers instead of freezing everything
- Learn a weighted/attention-based combination of the 4 room images instead of simple averaging
- Try log-transforming price instead of min-max scaling (common in real-estate pricing models)
- Use cross-validation instead of a single train/val/test split, given the modest dataset size
- Try a different pretrained backbone (ResNet50, EfficientNet) for comparison

## Citation

If you use this dataset, cite:
```
Ahmed, E. & Moustafa, M. (2016). House price estimation from visual and textual features.
arXiv:1609.08399
```
