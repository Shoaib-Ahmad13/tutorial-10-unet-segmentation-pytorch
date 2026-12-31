# Labelling Guide: Creating Your Own Segmentation Dataset

This guide covers Task 1, *Develop your own data through labelling*.

For segmentation, every image needs a **mask**: an image of the same size where object pixels are **white** (255) and background pixels are **black** (0).

```
data/my_dataset/
├── images/
│   ├── photo001.jpg
│   └── photo002.jpg
└── masks/
    ├── photo001.png      <- same name as the image (photo001_mask.png also works)
    └── photo002.png
```

## 1. Collect images

- **50–150 images** of one kind of object, e.g. a cup, a leaf, a hand, a car or a pet.
- Vary the background, lighting, angle and size of the object.
- Any resolution works, because the scripts resize everything to `--img-size` (default 128).

## 2. Draw the masks: choose one tool

### Option A: LabelMe (offline, recommended)
```bash
pip install labelme
labelme
```
1. **Open Dir** → your photos folder.
2. **Create Polygons** (Ctrl+N): click around the outline of the object and close the polygon.
3. Give it a label (e.g. `object`) and press **Ctrl+S**. A `.json` file is saved next to each image.
4. Convert the shapes into masks (polygons, rectangles, rotated rectangles and circles all work;
   phone photos are rotated upright and resized to 1024 px automatically):
```bash
python tools/labelme_to_masks.py --input path/to/photos_folder --output data/my_dataset
```
   Then open `data/my_dataset/preview_masks.png` and check that the red masks sit on your objects.
   Polygons give the most accurate masks; rectangles also include some background.

### Option B: Roboflow (website)
1. Create a project of type **Semantic Segmentation** (or Instance Segmentation) and upload your images.
2. Draw polygons, or use the **Smart Polygon** (SAM) tool, which outlines an object with one click.
3. **Export** → format **Semantic Segmentation Masks** → download.
4. Copy the images into `images/` and the `*_mask.png` files into `masks/`.
   Roboflow masks use 0/1 values (they look black), and the code handles that automatically.

### Option C: CVAT (website)
1. Create a task, draw polygons and choose **Export dataset** → **Segmentation mask 1.1**.
2. Use `SegmentationClass/*.png` as `masks/` (any non-black pixel counts as object).

### Option D: by hand in an image editor
Open the photo in GIMP or Photoshop, add a new layer and paint the object white on a black background. Then save just that layer as `masks/<same name>.png`.

### Labelling tips
- Follow the object's edge closely. The model can only be as accurate as your masks.
- Every image must have a mask with **exactly the same file name** (the extension can differ).
- Label all objects of your class in an image, not just one.

## 3. Check and train
```bash
# Task 1+2: train on your data and test on held-out images
python 02_task_train_own_data.py --data-dir data/my_dataset

# Task 2: change the layers
python 03_task_change_layers.py --data-dir data/my_dataset

# Task 3: different learning rates
python 04_task_learning_rates.py --data-dir data/my_dataset

# Use the trained model on a new photo
python 05_predict.py --checkpoint outputs/own_data/my_dataset/best_model.pth --image new_photo.jpg
```

**Tip:** while you are still labelling, run `python tools/make_shapes_dataset.py` to create `data/shapes` and test every script with that data.
