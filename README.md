# Bone Age From Hand X-Rays (RSNA Pediatric Bone Age)

## About Dataset

The **RSNA Pediatric Bone Age** dataset provides **12,611 training X-rays** of children's left hands (plus a 200-case test set), labeled with bone age in months and biological sex (`male`: True/False) reviewed by pediatric radiologists.

Because boys and girls mature at different skeletal rates and X-rays arrive in varied rectangular sizes from different machines, preserving aspect ratio via square padding, normalizing the month target, and feeding biological sex into the prediction head are essential. Respect the research dataset license and never upload X-ray PNGs or raw CSVs to GitHub.

## Dataset Features

- **id:** Left-hand X-ray image identifier matching `<id>.png`.
- **boneage:** Radiologist-reviewed skeletal bone age in months.
- **male:** Boolean / float biological sex indicator (`1.0` = male, `0.0` = female).

## Potential Applications

- Multimodal Medical Imaging Regression (Image + Tabular Sex)
- Pediatric Growth & Endocrine Assessment Support
- Aspect-Preserving Medical Image Preprocessing
- Target Normalization & Sub-Group Error Auditing (Boys vs. Girls MAE, MSE, $R^2$)
- Interactive Radiological Prediction UI with Streamlit

## Learning Objectives

- Plot and inspect bone age distributions separately for boys and girls.
- Pad rectangular X-rays to a square before resizing so hand bones are never squashed.
- Normalize regression targets (`(boneage - MEAN) / STD`) strictly on the training split for stable optimization.
- Fuse `ResNet-50` visual features with a `Linear(1, 32)` sex branch inside a PyTorch `nn.Module`.
- Apply subtle rotations, shifts, and brightness augmentation to generalize across scanners.
- Evaluate MAE, MSE, and $R^2$ against a constant mean-age baseline and boys/girls sub-groups.

## Dataset Characteristics

- Training Images: **12,611** left-hand PNG X-rays
- Task Type: Multimodal Regression (Image + Sex -> Bone Age in Months)
- Model: `BoneAgeNet` (`ResNet-50` + Sex MLP head)
- Evaluation Metrics: MAE (months), MSE, and $R^2$
- Domain: Pediatric Radiology

This project implements aspect-preserving preprocessing, sex-conditioned deep regression, generalization auditing, and a clean Streamlit web app without hosting licensed X-rays on GitHub.

## Live App

- https://boneageassessmentxray-ccwgxpl7exh8dappjmcxvm.streamlit.app
