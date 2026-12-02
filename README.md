# Unsupervised Learning for Shearography-Based Defect Detection

This repository serves as a central collection point for data, code, and results related to our ongoing research on the **automated evaluation of shearographic measurement data**, with a particular focus on **unsupervised** and **weakly supervised learning** approaches.

We aim to explore and evaluate methods that reduce or eliminate the need for manual labeling in the context of defect detection using shearography.

## Repository Scope

The repository is structured to support a growing set of contributions in this research direction. It includes:

- A curated dataset of shearographic image data
- Representative image samples categorized by structure and defect presence
- Code used in our publications and experiments
- Scripts and models for unsupervised and weakly supervised learning tasks

New modules and datasets may be added in the future as this line of research evolves.

## Prepare the Dataset & Repository

1. Download the Shearographic Anomaly Detection Dataset (SADD) using [this DOI](https://doi.org/10.5281/zenodo.17631257): 10.5281/zenodo.17631257 (size: ~ 5GB)
2. Extract the content of the downloaded zip file into `./resources/data/dataset`, resulting in a folder structure like `./resources/data/dataset/SADD/images` etc.
3. Install Torch with GPU support using `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124` or similar depending on your CUDA version
4. [Set up your virtual environment](https://docs.python.org/3/library/venv.html) and install the required packages using `pip install -r requirements.txt` (be sure to install torch GPU support beforehand), see `./requirements.txt`
5. Source your virtual environment and run a script of your choice, e.g. `python -m scripts.unsupervised.train_eval_all` to train and evaluate the entire unsupervised pipeline

Scripts to run: 
* Unsupervised: `python -m scripts.unsupervised.train_eval_all`
* Weakly Supervised: `python -m scripts.weakly_supervised.generate_train_eval_all`
* Supervised Multiclass: `python -m scripts.supervised_multiclass.train_yolo`



## Publications and Related Research

This repository accompanies research on automated shearographic inspection, machine learning-based defect detection, and automated annotation of interferometric measurement data.

### Journal Articles

- **Shearographic Anomaly Detection Dataset (SADD)**  
  Machine Vision and Applications, 38, Article 12 (2027).  
  Published online: 26 October 2026.  
  [https://doi.org/10.1007/s00138-026-01948-0](https://doi.org/10.1007/s00138-026-01948-0)

### Conference Publications

- **Unsupervised Learning for Industrial Defect Detection: A Case Study on Shearographic Data**  
  [https://doi.org/10.1007/978-3-032-11442-6_22](https://doi.org/10.1007/978-3-032-11442-6_22)

- **Automated Annotation of Shearographic Measurements Enabling Weakly Supervised Defect Detection**  
  [https://doi.org/10.1007/978-3-032-29430-2_17](https://doi.org/10.1007/978-3-032-29430-2_17)

### Doctoral Dissertation

- **Modellgestützte Simulation und datengetriebene Interpretation zur Automatisierung speckle-interferometrischer Messverfahren**  
  RPTU Kaiserslautern-Landau, 2026.  
  [https://doi.org/10.26204/KLUEDO/13366](https://doi.org/10.26204/KLUEDO/13366)

## Research Dataset

The Shearographic Anomaly Detection Dataset (SADD) is
publicly available on Zenodo under the CC BY 4.0 license.

- [All dataset versions](https://doi.org/10.5281/zenodo.17631256)
- [Dataset version 1.1.0](https://doi.org/10.5281/zenodo.18301911)

## Related Software

- [InterShear](https://github.com/JessicaPlassmann/InterShear):
  An open-source simulation framework for generating shearographic phase maps from FEM displacement data.

## Maintainer

**Dr. Jessica Krause (formerly Jessica Plaßmann)**

- [GitHub](https://github.com/Jessica-Krause)
- [ORCID](https://orcid.org/0009-0001-2257-457X)

The original repository namespace is retained to preserve the accessibility of resources referenced in earlier scientific publications.

For questions, bug reports, or suggestions, please use the GitHub Issues section.

