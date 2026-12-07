# TODO:

- [ ]

- [ ]

- ...

---

# some project structure clarification:

1. notebooks/

- is for notebooks where we will work individually each on their part, train a model etc, making use of remote gpu usgae (kaggle or such)

2. src/ 

- is where global blocks across project will be to ease using and keep unanimous for all of us working separately/parallel on notebooks.

3. src/preprocessing.py

- where classic preprocessing lives, normalizing, making backgorung black for bounding box and segmentation tasks.

4. src/dataset.py

- constant train/validation split, it must be separate and constant so no image is tarin in one model and is val for the other.

5. src/model.py

- models' definitions and architectures (Pythorch imports for example).

6. src/pipeline.py

- consider it the test script house: takes an image and outputs the required `.txt` file and visualization (mask or bounding box).

> [!NOTE]
> this is all prone to edit or change, and is open for discussion. tis but a suggested structure.
