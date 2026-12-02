# Unsupervised Learning for Shearography-Based Defect Detection


This repository brings together research code, experimental results, and dataset resources for the automated evaluation of shearographic measurement data.

The research focuses on machine learning-based defect detection, including unsupervised, weakly supervised, supervised, and zero-shot learning approaches, with the aim of reducing manual annotation effort and supporting automated non-destructive testing.


## Repository Scope

The repository includes:

- Resources for the Shearographic Anomaly Detection Dataset (SADD)
- Representative shearographic measurement samples
- Code and experimental configurations associated with published research
- Unsupervised anomaly detection methods
- Automated annotation and weakly supervised defect detection
- Supervised multiclass object detection
- Evaluation scripts and experimental results


## Prepare the Dataset & Repository

1. Download the Shearographic Anomaly Detection Dataset (SADD) from [Zenodo](https://doi.org/10.5281/zenodo.17631256) (approximately 5 GB). For reproduction of published experiments, select the dataset version associated with the corresponding study.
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

The Shearographic Anomaly Detection Dataset (SADD) is publicly available on Zenodo under the CC BY 4.0 license.

- [All dataset versions](https://doi.org/10.5281/zenodo.17631256)


## Reproducibility

The code revision associated with the experiments reported in the [SADD journal article](https://doi.org/10.1007/s00138-026-01948-0) is available at:

- [Commit 4ca33fa](https://github.com/JessicaPlassmann/Unsupervised-Shearography/commit/4ca33fa)

For reproduction of published experiments, please refer to the corresponding dataset version, code revision, experimental configuration, and environment setup.

The unsupervised and weakly supervised experiments reported in Use Cases 1 and 3 were conducted without a fixed random seed. Exact numerical reproduction of individual training runs is
therefore not guaranteed.

The supervised multiclass experiments reported in Use Case 2 were conducted using a fixed random seed of 42.

Subsequent repository revisions may contain documentation updates or additional research contributions.

## Related Software

- [InterShear](https://github.com/JessicaPlassmann/InterShear):
  An open-source simulation framework for generating shearographic phase maps from FEM displacement data.

## Maintainer

**Dr. Jessica Krause (formerly Jessica Plaßmann)**

- [GitHub](https://github.com/Jessica-Krause)
- [ORCID](https://orcid.org/0009-0001-2257-457X)

The original repository namespace is retained to preserve the accessibility of resources referenced in earlier scientific publications.

For questions, bug reports, or suggestions, please use the GitHub Issues section.


## License

- **Source code:** [MIT License](./LICENSE)
- **Research dataset (SADD):**
  [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

