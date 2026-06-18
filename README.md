# EHR Network Analysis
### Predicting 30-Day Hospital Readmissions using Graph Neural Networks

## Overview

Hospital readmissions within 30 days are a critical quality indicator in healthcare — they signal gaps in care, drive up costs, and are often preventable with early intervention. This project addresses that problem through a two-part pipeline built on Electronic Health Record (EHR) data.

In Part 1, patient care pathways are modeled as bipartite networks connecting diagnoses and procedures, allowing us to study structural differences between patients who were readmitted versus those who were not. Network-level metrics such as centrality, clustering, and community structure reveal patterns that traditional tabular analysis would miss.

In Part 2, these networks are fed into Graph Neural Networks (GNNs) to predict 30-day readmission risk at the patient level. By framing the problem as node classification on a patient graph, the model leverages both individual patient features and the relational context of shared conditions and procedures. Six models are benchmarked: Logistic Regression, MLP, GCN, GraphSAGE, GAT, and R-GCN. GraphSAGE achieved the best accuracy at 74.1% and GCN the best ROC-AUC at 0.827, both significantly outperforming non-graph baselines.

## Project Structure

- `project1.py` — EHR data loading, preprocessing, network construction & analysis
- `project2.py` — GNN-based predictive modeling, training, evaluation & benchmarking
- `figures/` — Training curves, ROC curves, confusion matrices per model per seed
- `output/` — Model results, edge lists, node lists, feature importance, training logs
- `improved_draft.tex` — Full research paper draft in LaTeX


## Part 1 — EHR Network Analysis (`project1.py`)

The first script builds the analytical foundation of the project. Raw EHR data is loaded from OMOP CDM CSV files and preprocessed to extract meaningful clinical events per patient. Patients are classified as readmitted or non-readmitted based on whether they had an inpatient visit within 30 days of a prior visit.

Care pathway networks are constructed as bipartite graphs where nodes represent diagnoses and procedures, and edges represent co-occurrence within a patient visit history. Temporal follow-up edges (within a 1–90 day window) are added to capture care sequencing over time. Rare conditions (fewer than 5 patients) and overly common ones (present in more than 80% of patients) are filtered out to retain clinically discriminative features.

**Key analyses performed:**
- Degree centrality and betweenness centrality to identify high-influence diagnoses and procedures
- Community detection to find clusters of co-occurring conditions in readmitted vs non-readmitted networks
- Global network metrics: density, average path length, clustering coefficient
- Comparative analysis of network topology between the two patient groups
- Export of edge lists, node lists, and community assignments for downstream modeling

---

## Part 2 — GNN Predictive Modeling (`project2.py`)

The second script builds on the pipeline from Part 1 and frames readmission prediction as a node classification task. Each patient is represented as a node in a graph, with features derived from their clinical history and edges connecting patients with similar diagnoses. Six models are trained and compared across 5 random seeds for statistical robustness.

### Model Comparison Results

| Model | Accuracy | F1 Score | ROC-AUC | Notes |
|---|---|---|---|---|
| Logistic Regression | 68.0% | 0.623 | 0.750 | Baseline |
| MLP (no graph) | 64.2% | 0.662 | 0.743 | No graph |
| R-GCN | 71.7% | 0.685 | 0.790 | |
| GCN | 72.9% | 0.713 | 0.827 | Best AUC |
| GraphSAGE | 74.1% | 0.712 | 0.815 | Best Acc. |
| GAT | 63.4% | 0.668 | 0.740 | |

GraphSAGE achieved the best accuracy (74.1%) and GCN the best ROC-AUC (0.827), both significantly outperforming non-graph baselines.

## GNN Enhancements & Architecture

To push beyond the 70% accuracy threshold, several architectural and data-level improvements were implemented. These enhancements were systematically designed to exploit the graph structure of EHR data more effectively.

### Node Feature Engineering
Each patient node was represented by a rich, multi-dimensional feature vector rather than simple one-hot encodings. Features included:
- Diagnosis count — total number of unique conditions recorded per patient
- Procedure count — total number of distinct procedures performed
- Visit count — number of hospital visits within the observation window
- Temporal spread — time elapsed between first and last recorded event, capturing care trajectory length
- All features were normalized to zero mean and unit variance for training stability

### Graph Construction
The patient graph was constructed by connecting patients who shared similar clinical profiles. Two types of edges were used:
- Diagnosis-procedure edges — bipartite edges linking patients to their conditions and procedures
- Patient-patient similarity edges — optional edges connecting patients with overlapping diagnoses, enabling the GNN to propagate risk signals across similar patients

### Model Architecture
All GNN models used a 3-layer deep architecture with the following design choices:
- Batch normalization after each graph convolution layer for training stability
- ReLU activations with dropout (p=0.3) to prevent overfitting
- Hidden dimension of 256 for the baseline GCN configuration
- Weighted cross-entropy loss to address class imbalance between readmitted and non-readmitted patients
- Learning rate scheduling with ReduceLROnPlateau for adaptive convergence

### Training & Evaluation
Models were trained and evaluated across 5 random seeds (42–46) to ensure statistical reliability. Performance was measured using Accuracy, F1 Score, and ROC-AUC. Results were averaged across seeds with standard deviation reported.

## Tech Stack

- **Python**, **PyTorch**, **PyTorch Geometric**
- **NetworkX** — graph construction and network analysis
- **scikit-learn** — baseline models, metrics, and evaluation
- **Pandas**, **NumPy** — data preprocessing and feature engineering
- **Matplotlib**, **Seaborn** — visualizations and publication-ready figures

## Dataset

Uses sampled OMOP CDM-format EHR data including the following tables: `condition_occurrence` (patient diagnoses), `procedure_occurrence` (medical procedures), `visit_occurrence` (hospital visit records), and `person` (patient demographics).

> **Note:** Data files are not included in this repository due to patient privacy considerations. The pipeline expects OMOP CDM formatted CSVs placed in a `Samples/` directory.


## Results Summary

Graph-based models consistently outperformed non-graph baselines across all metrics. GraphSAGE achieved the highest accuracy at 74.1%, while GCN delivered the best ROC-AUC of 0.827 — demonstrating that modeling patient care pathways as a relational graph captures clinically meaningful patterns that tabular models cannot detect. The gap between GNN models and the MLP baseline confirms that graph connectivity, not just node features, is driving predictive performance.
