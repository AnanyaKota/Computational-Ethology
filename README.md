<div align="center">

# 🧬 Computational Ethology: Discovering Social Roles in Animal Groups using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](LICENSE)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](notebooks/)

---

### 🔍 Project Overview

This project explores whether interaction patterns within animal groups can be used to identify distinct social roles through network analysis and unsupervised machine learning. The goal is to build a data-driven framework for studying social organization, behavioral patterns, and role stability over time.

*A research project exploring how network analysis and machine learning can be used to study social structure in animal groups.*

---

<img src="https://img.shields.io/badge/%E2%9C%A8-B.Tech%20AIML%20Research%20Project-%23764ABC?style=for-the-badge" alt="B.Tech AIML Research Project" />

</div>

---

## 📑 Table of Contents
- [🚧 Project Status](#-project-status)
- [🔬 Motivation](#-motivation)
- [🎯 Research Question & Objectives](#-research-question--objectives)
- [🏗️ Architecture Overview](#️-architecture-overview)
- [📁 Repository Structure](#-repository-structure)
- [🚀 Quick Start](#-quick-start)
- [📊 Dataset Information](#-dataset-information)
- [🔧 Tech Stack](#-tech-stack)
- [📈 Methodology Pipeline](#-methodology-pipeline)
- [📓 Notebook Guide](#-notebook-guide)
- [📚 Documentation](#-documentation)
- [🔮 Future Work](#-future-work)
- [📄 License](#-license)
- [🙏 Acknowledgments](#-acknowledgments)

---

## 🚧 Project Status

**Status:** Active Development

This repository documents an ongoing research-oriented project exploring social role discovery in animal interaction networks using machine learning and network analysis.

### Current Progress

* Repository structure completed
* Initial datasets collected and organised
* Research methodology defined
* Analysis notebooks prepared
* Documentation and project planning completed

## 📌 Current Research Focus

The current phase of this project focuses on:

* Understanding animal interaction datasets
* Constructing social networks from behavioral interactions
* Engineering network-based behavioral features
* Exploring unsupervised clustering approaches for role discovery
* Investigating how discovered roles change over time

As the project develops, findings, visualizations, and experimental results will be added to this repository.


### Currently Working On

* Network construction from interaction data
* Behavioural feature engineering
* Clustering experiments for role discovery
* Temporal role stability analysis

### Project Goal

To investigate whether meaningful social role patterns can be identified from animal interaction data without predefined labels.

---

## 🔬 Motivation

Understanding how social structures emerge in animal groups is one of the most fascinating challenges at the intersection of biology and computer science. Traditional ethological studies rely heavily on manual observation, subjective role classification, and limited temporal resolution. These approaches, while foundational, struggle to scale to large populations or capture the dynamic, emergent nature of social organization.

**Computational ethology** offers a transformative alternative. By encoding animal interactions as networks and applying unsupervised machine learning, we can discover latent social roles — leaders, connectors, peripheral individuals, mediators — that emerge naturally from interaction patterns rather than being imposed by human observers. This data-driven approach removes observer bias and enables the discovery of social structures that might be invisible to the human eye.

This project bridges the gap between network science and behavioral ecology by building a complete, reproducible pipeline that takes raw interaction data and transforms it into actionable insights about social organization. The implications extend beyond ethology: understanding how roles emerge in decentralized groups has applications in organizational behavior, swarm robotics, epidemiology, and the design of multi-agent AI systems. For a B.Tech AIML student, this project demonstrates the power of applying modern machine learning techniques to real-world scientific questions — a core skill valued in both research and industry.

## 🌱 Why This Project?

I have a strong interest in understanding animal behavior and how complex group-level patterns emerge from simple individual interactions. As an AIML student, I wanted to explore whether machine learning and network analysis could be used to study these patterns in a systematic and data-driven way.

This project combines my interests in artificial intelligence, data science, and behavioral systems. Rather than predicting predefined labels, the focus is on discovering hidden structure directly from interaction data and understanding how social organization emerges over time.

Beyond animal behavior, the underlying ideas are relevant to many complex systems, including social networks, financial transaction networks, organizational behavior, epidemiology, and multi-agent AI systems.

---

## 🎯 Research Question & Objectives

### Primary Research Question

> **"Can unsupervised machine learning algorithms, applied to network-derived features of animal interaction data, discover distinct social role patterns within animal groups?"**

### Research Objectives

| # | Objective | Category |
|---|-----------|----------|
| 1 | Construct weighted interaction networks from raw animal behavioral data | Network Science |
| 2 | Engineer a comprehensive set of network-theoretic features for each individual | Feature Engineering |
| 3 | Apply and compare multiple unsupervised clustering algorithms to identify social roles | Machine Learning |
| 4 | Characterize discovered roles through network position and behavioral profiles | Role Analysis |
| 5 | Analyze the temporal stability and dynamics of role assignments | Temporal Analysis |
| 6 | Evaluate clustering quality using internal validation metrics | Evaluation |
| 7 | Build a reproducible, modular pipeline for computational ethology research | Engineering |

---

## 🏗️ Architecture Overview

The project follows a modular, pipeline-based architecture designed for reproducibility and extensibility:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        COMPUTATIONAL ETHOLOGY PIPELINE                 │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────┐    ┌──────────────┐    ┌─────────┐    ┌───────────────┐  │
│  │   Raw    │───▶│   Data       │───▶│   EDA   │───▶│   Network     │  │
│  │   Data   │    │   Cleaning   │    │         │    │   Construction│  │
│  └──────────┘    └──────────────┘    └─────────┘    └───────┬───────┘  │
│                                                              │          │
│  ┌──────────────────────────────────────────────────────────┘          │
│  │                                                                     │
│  ▼                                                                     │
│  ┌───────────────┐    ┌──────────────┐    ┌────────────────────────┐  │
│  │   Feature     │───▶│  Dimension   │───▶│   Clustering &         │  │
│  │   Engineering │    │  Reduction   │    │   Role Discovery       │  │
│  └───────────────┘    └──────────────┘    └────────────┬───────────┘  │
│                                                         │              │
│  ┌──────────────────────────────────────────────────────┘              │
│  │                                                                     │
│  ▼                                                                     │
│  ┌────────────────┐    ┌──────────────────┐    ┌──────────────────┐   │
│  │   Temporal     │───▶│   Visualization  │───▶│   Research       │   │
│  │   Analysis     │    │   & Dashboard    │    │   Outputs        │   │
│  └────────────────┘    └──────────────────┘    └──────────────────┘   │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

**Key Architectural Principles:**
- **Modularity**: Each pipeline stage is independently executable and testable
- **Reproducibility**: Fixed random seeds, version-pinned dependencies, and documented parameters
- **Extensibility**: New clustering methods, features, or datasets can be added without refactoring
- **Separation of Concerns**: Source modules (`src/`) handle logic; notebooks handle exploration and narrative

---

## 📁 Repository Structure

```
Computational-Ethology/
│
├── 📄 README.md                          # You are here
├── 📄 requirements.txt                   # Python dependencies
├── 📄 setup.py                           # Package installation
├── 📄 LICENSE                            # MIT License
├── 📄 .gitignore                         # Git ignore rules
│
├── 📂 config/                            # Configuration
│   └── config.yaml                       # Centralized pipeline parameters
│
├── 📂 data/                              # Data directory
│   ├── raw/                              # Original, unmodified datasets
│   ├── processed/                        # Cleaned, transformed data
│   └── sample/                           # Sample datasets for quick testing
│
├── 📂 notebooks/                         # Analysis notebooks (run in order)
│   ├── 01_data_exploration.ipynb         # EDA & data quality assessment
│   ├── 02_network_analysis.ipynb         # Graph construction & analysis
│   ├── 03_feature_engineering.ipynb      # Network feature extraction
│   ├── 04_clustering_analysis.ipynb      # Unsupervised clustering
│   ├── 05_role_discovery.ipynb           # Social role characterization
│   ├── 06_temporal_analysis.ipynb        # Temporal dynamics & stability
│   └── 07_visualization_dashboard.ipynb  # Interactive visualizations
│
├── 📂 src/                               # Source code modules
│   ├── __init__.py                       # Package initializer
│   ├── data_loader.py                    # Data ingestion & validation
│   ├── network_builder.py               # Graph construction & metrics
│   ├── feature_extractor.py             # Network feature computation
│   ├── clustering.py                     # Clustering algorithms & tuning
│   ├── role_analyzer.py                  # Role assignment & profiling
│   ├── temporal_analyzer.py             # Sliding window temporal analysis
│   ├── visualization.py                  # Plotting & figure generation
│   └── utils.py                          # Shared utility functions
│
├── 📂 report/                            # Research documentation
│   ├── research_report_template.md       # Full academic paper template
│   ├── abstract.md                       # Research abstract
│   ├── methodology.md                    # Detailed methodology
│   └── future_work.md                    # Future directions
│
├── 📂 presentation/                      # Presentation materials
│   └── project_presentation_template.md  # Slide deck template
│
├── 📂 docs/                              # Learning & setup documentation
│   ├── setup_guide.md                    # Environment setup instructions
│   ├── methodology_deep_dive.md          # Methodology deep dive
│   ├── network_science_primer.md         # Network science fundamentals
│   ├── ml_pipeline_guide.md              # ML pipeline walkthrough
│   └── learning_roadmap.md              # Study roadmap for students
│
├── 📂 tests/                             # Unit & integration tests
│   └── ...                               # Test modules
│
└── 📂 figures/                           # Generated figures & plots
    └── ...                               # Output visualizations
```

---

## 🚀 Quick Start

### Prerequisites

| Requirement | Version | Purpose |
|-------------|---------|---------|
| Python | ≥ 3.9 | Runtime environment |
| pip | Latest | Package management |
| Git | Latest | Version control |
| Jupyter | Latest | Notebook execution |

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Computational-Ethology.git
cd Computational-Ethology

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify installation
python -c "import networkx, sklearn, pandas; print('✅ All dependencies installed successfully!')"
```

### Running the Analysis

Execute the notebooks **in order** for the complete pipeline:

```bash
# Launch Jupyter
jupyter notebook notebooks/

# Or use JupyterLab for a better experience
jupyter lab notebooks/
```

| Step | Notebook | Description | Estimated Time |
|------|----------|-------------|----------------|
| 1️⃣ | `01_data_exploration.ipynb` | Load data, EDA, quality checks | ~10 min |
| 2️⃣ | `02_network_analysis.ipynb` | Build interaction networks, compute graph metrics | ~15 min |
| 3️⃣ | `03_feature_engineering.ipynb` | Extract network features per individual | ~10 min |
| 4️⃣ | `04_clustering_analysis.ipynb` | Run multiple clustering algorithms | ~20 min |
| 5️⃣ | `05_role_discovery.ipynb` | Characterize and label discovered roles | ~15 min |
| 6️⃣ | `06_temporal_analysis.ipynb` | Analyze role stability over time | ~20 min |
| 7️⃣ | `07_visualization_dashboard.ipynb` | Generate all figures and dashboards | ~15 min |

> 💡 **Tip**: Each notebook can be run independently after generating the required intermediate outputs from previous steps.

---

## 📊 Dataset Information

### Sample Datasets

This project works with animal interaction and proximity data. Two sample datasets are included for development and testing:

#### Dataset 1: Animal Proximity Network
| Attribute | Details |
|-----------|---------|
| **Type** | Pairwise proximity/interaction records |
| **Format** | CSV (timestamp, individual_A, individual_B, interaction_type, duration) |
| **Description** | Records of spatial proximity or direct interactions between individuals in an animal group |
| **Use Case** | Primary dataset for network construction and role discovery |

#### Dataset 2: Temporal Interaction Sequences
| Attribute | Details |
|-----------|---------|
| **Type** | Time-stamped behavioral event sequences |
| **Format** | CSV (timestamp, actor, receiver, behavior_category) |
| **Description** | Sequential records of behavioral events with temporal ordering |
| **Use Case** | Temporal analysis and dynamic role tracking |

> ⚠️ **Note**: Sample datasets are provided for demonstration purposes. Replace with your own animal interaction data for original research. See the data loading module for supported formats.

### Data Requirements

Your custom data should include at minimum:
- **Individual identifiers** for each animal
- **Pairwise interaction records** (who interacted with whom)
- **Timestamps** (for temporal analysis)
- Optional: interaction type, duration, intensity

---

## 🔧 Tech Stack

<div align="center">

| Category | Library | Purpose |
|----------|---------|---------|
| **Core** | ![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white) | Primary programming language |
| **Data** | ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white) | Data manipulation & analysis |
| **Data** | ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white) | Numerical computing |
| **Network** | ![NetworkX](https://img.shields.io/badge/NetworkX-4C8BF5?style=flat) | Graph construction & network metrics |
| **ML** | ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white) | Clustering, PCA, evaluation metrics |
| **ML** | ![UMAP](https://img.shields.io/badge/UMAP-FF6F00?style=flat) | Non-linear dimensionality reduction |
| **Community** | ![python-louvain](https://img.shields.io/badge/python--louvain-9C27B0?style=flat) | Community detection (Louvain method) |
| **Stats** | ![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat&logo=scipy&logoColor=white) | Statistical analysis & hierarchical clustering |
| **Viz** | ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat) | Static visualizations & figures |
| **Viz** | ![Seaborn](https://img.shields.io/badge/Seaborn-3776AB?style=flat) | Statistical visualizations |
| **Notebook** | ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white) | Interactive analysis environment |
| **Config** | ![YAML](https://img.shields.io/badge/YAML-CB171E?style=flat) | Pipeline configuration |

</div>

---

## 📈 Methodology Pipeline

Our analysis follows a systematic, eight-stage pipeline:

```
 ╔══════════════════════════════════════════════════════════════════════╗
 ║                     METHODOLOGY PIPELINE                           ║
 ╠══════════════════════════════════════════════════════════════════════╣
 ║                                                                     ║
 ║  [1] Data Collection  ──▶  [2] Preprocessing  ──▶  [3] EDA         ║
 ║         │                        │                      │           ║
 ║         ▼                        ▼                      ▼           ║
 ║  Raw interaction          Missing value          Distribution       ║
 ║  records ingested         handling, type         analysis,          ║
 ║  & validated              casting, filtering     outlier detection  ║
 ║                                                                     ║
 ║  [4] Network Construction  ──▶  [5] Feature Engineering             ║
 ║         │                              │                            ║
 ║         ▼                              ▼                            ║
 ║  Weighted undirected          Centrality metrics,                   ║
 ║  graphs from pairwise         community features,                   ║
 ║  interactions                 structural properties                 ║
 ║                                                                     ║
 ║  [6] Clustering  ──▶  [7] Role Discovery  ──▶  [8] Temporal        ║
 ║         │                     │                   Analysis          ║
 ║         ▼                     ▼                      │              ║
 ║  K-Means, DBSCAN,     Role profiling &          Sliding window     ║
 ║  Hierarchical,         characterization          stability &        ║
 ║  Spectral clustering   via feature analysis      transition rates   ║
 ║                                                                     ║
 ╚══════════════════════════════════════════════════════════════════════╝
```

### Stage Details

1. **Data Collection**: Ingest raw animal interaction data from CSV files, validate schema and data integrity
2. **Preprocessing**: Handle missing values, normalize timestamps, filter noise, and standardize formats
3. **Exploratory Data Analysis**: Visualize interaction distributions, identify temporal patterns, detect outliers
4. **Network Construction**: Build weighted graphs where nodes = individuals and edges = interactions (weighted by frequency/duration)
5. **Feature Engineering**: Compute per-node features including degree centrality, betweenness centrality, closeness centrality, eigenvector centrality, clustering coefficient, PageRank, and community membership
6. **Clustering**: Apply multiple algorithms (K-Means, DBSCAN, Agglomerative, Spectral) with hyperparameter tuning; evaluate using Silhouette Score, Calinski-Harabasz Index, and Davies-Bouldin Index
7. **Role Discovery**: Characterize each cluster as a social role by analyzing the feature profiles; compare discovered roles across algorithms
8. **Temporal Analysis**: Segment data into time windows, repeat the pipeline per window, and analyze role stability, transitions, and evolution over time

---

## 📓 Notebook Guide

Each notebook is self-contained with markdown explanations, code cells, and visualizations:

### 📗 01 — Data Exploration
> *First contact with the data*

Covers data loading, schema inspection, missing value analysis, basic statistics, interaction frequency distributions, and temporal coverage visualization. Sets the foundation for all downstream analysis.

### 📗 02 — Network Analysis
> *From interactions to networks*

Constructs weighted interaction networks using NetworkX. Computes global graph metrics (density, diameter, average path length, transitivity) and visualizes network structure with various layout algorithms.

### 📗 03 — Feature Engineering
> *Quantifying social position*

Extracts a comprehensive feature vector for each individual: degree centrality, betweenness centrality, closeness centrality, eigenvector centrality, clustering coefficient, PageRank, community membership (Louvain), and custom interaction-based features. Includes feature correlation analysis.

### 📗 04 — Clustering Analysis
> *Unsupervised role discovery*

Applies K-Means, DBSCAN, Agglomerative Clustering, and Spectral Clustering to the feature space. Includes dimensionality reduction (PCA, UMAP) for visualization, elbow method analysis, and comprehensive evaluation using internal validation metrics.

### 📗 05 — Role Discovery
> *From clusters to social roles*

Characterizes each discovered cluster through feature profile analysis, radar charts, and comparative visualization. Interprets clusters as potential social roles (e.g., central connectors, peripheral individuals, brokers, group loyalists).

### 📗 06 — Temporal Analysis
> *How social roles change over time*

Implements a sliding window approach to track role assignments across time periods. Analyzes role stability (what fraction of individuals retain their role), transition probabilities between roles, and temporal patterns in social structure.

### 📗 07 — Visualization Dashboard
> *Bringing it all together*

Generates publication-quality figures and an interactive dashboard summarizing all findings: network visualizations, clustering results, role profiles, temporal dynamics, and comparative method performance.

---

## 📚 Documentation

| Document | Description | Link |
|----------|-------------|------|
| **Setup Guide** | Environment setup & troubleshooting | [`docs/setup_guide.md`](docs/setup_guide.md) |
| **Methodology Deep Dive** | Detailed algorithmic explanations | [`docs/methodology_deep_dive.md`](docs/methodology_deep_dive.md) |
| **Network Science Primer** | Fundamentals of graph theory & network analysis | [`docs/network_science_primer.md`](docs/network_science_primer.md) |
| **ML Pipeline Guide** | Machine learning workflow walkthrough | [`docs/ml_pipeline_guide.md`](docs/ml_pipeline_guide.md) |
| **Learning Roadmap** | Structured study plan for students | [`docs/learning_roadmap.md`](docs/learning_roadmap.md) |
| **Research Report** | Academic paper template | [`report/research_report_template.md`](report/research_report_template.md) |
| **Abstract** | Research abstract | [`report/abstract.md`](report/abstract.md) |
| **Methodology** | Detailed methodology with formulas | [`report/methodology.md`](report/methodology.md) |
| **Future Work** | Planned extensions & directions | [`report/future_work.md`](report/future_work.md) |
| **Presentation** | Slide deck template | [`presentation/project_presentation_template.md`](presentation/project_presentation_template.md) |

---

## 🔮 Future Work

<table>
<tr>
<td width="50%">

### Short-Term (0–3 months)
- 🔲 Expand dataset collection with real-world animal tracking data
- 🔲 Implement additional clustering algorithms (Gaussian Mixture Models, OPTICS)
- 🔲 Add statistical significance testing for role assignments
- 🔲 Create automated report generation

</td>
<td width="50%">

### Medium-Term (3–12 months)
- 🔲 Integrate Graph Neural Networks (GNN) for role prediction
- 🔲 Build real-time analysis pipeline with streaming data
- 🔲 Develop interactive web dashboard (Streamlit/Dash)
- 🔲 Cross-species generalization study

</td>
</tr>
<tr>
<td colspan="2">

### Long-Term Vision
- 🔲 Multi-modal data integration (GPS + accelerometer + audio)
- 🔲 Transfer learning across species and social systems
- 🔲 Prepare findings for a student research report or conference submission
- 🔲 Release as an open-source Python package on PyPI
- 🔲 Collaborate with field biologists for validation studies

</td>
</tr>
</table>

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2025

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software...
```

---

## 🙏 Acknowledgments

- **NetworkX** developers for the comprehensive graph analysis library
- **scikit-learn** team for the machine learning toolkit
- The **computational ethology** research community for foundational methodologies
- Open-source animal behavior datasets and their contributors
- Academic advisors and mentors for guidance on research methodology
- The Python scientific computing ecosystem (NumPy, SciPy, Pandas, Matplotlib)

### Relevant Research Inspirations

- Couzin, I.D. et al. — Collective behavior and social organization in animal groups
- Farine, D.R. & Whitehead, H. — Animal social network analysis
- Brent, L.J.N. — The role of social networks in primate ecology
- Blondel, V.D. et al. — The Louvain method for community detection

---

<div align="center">

## Author

Ananya Kota  
B.Tech Artificial Intelligence & Machine Learning  
Anurag University

---

**⭐ If you found this project useful, please consider giving it a star! ⭐**

*Built with ❤️ for the intersection of AI and Biology*

---

*Last updated: June 2026*

</div>
