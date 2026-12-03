# Age-Invariant Face Verification with ArcFace and ResNet50

A cross-age face verification system that determines whether two photos taken
at different ages belong to the same person.

<img width="733" height="336" alt="Application screenshot" src="https://github.com/user-attachments/assets/32ca708a-576c-433d-a956-18be6f80d742" />

## Background
Faces change as people age, so conventional face recognition systems often fail
to match photos taken at different ages. This project was developed as a Final
Project at Politeknik Elektronika Negeri Surabaya to address that problem.

## Method
1. **Preprocessing:** face detection and alignment using MTCNN
2. **Feature extraction:** ResNet50 (transfer learning) with ArcFace loss
   (s = 30, m = 0.50, 512-dimensional embeddings)
3. **Training:** AdamW, CosineAnnealingLR, gradient clipping, early stopping
4. **Verification:** cosine similarity with a threshold of 0.13 (determined
   from EER analysis)

## Dataset
CACD (Cross-Age Celebrity Dataset), a subset of 121 identities / 8,442 images.

## Results
| Metric | Value |
|---|---|
| Verification accuracy | 86.10% |
| AUC | 0.9077 |
| EER | 0.11 |

<img width="699" height="488" alt="ROC curve" src="https://github.com/user-attachments/assets/6c9b19e3-b5c0-4669-90f4-eb3d3c221ba2" />

**Comparison experiments:** VGG16 (~85.30%) and EfficientNet-B0 as a
lighter-weight alternative.

## Application Demo
A Flask web application that lets users upload two photos and view the
verification result.


https://github.com/user-attachments/assets/345b3ad0-d07a-4e27-9950-6fb204a329df


## Tech Stack
Python · PyTorch · MTCNN · Flask · HTML/CSS/JavaScript

## Limitations & Future Work
- The dataset is limited to a subset of 121 identities
- [Planned: larger dataset, lightweight model optimization, etc.]

## Author
Qonita · [qonitanita1712@gmail.com] · 
