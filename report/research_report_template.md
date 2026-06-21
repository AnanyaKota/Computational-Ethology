# Discovering Emergent Social Roles in Animal Groups: An Unsupervised Machine Learning Approach

---

**Authors:**
- *[Author Name]*, Department of Artificial Intelligence & Machine Learning, *[University Name]*
- *[Co-Author/Advisor Name]*, *[Department]*, *[University Name]*

**Corresponding Author:** *[author.email@university.edu]*

**Date:** *[Month Year]*

**Keywords:** Computational Ethology, Social Network Analysis, Unsupervised Machine Learning, Clustering, Animal Behavior, Social Roles, Network Science, Temporal Analysis

---

## Abstract

Understanding the emergence of social roles within animal groups remains a central challenge in behavioral ecology. Traditional approaches to classifying social roles rely on manual observation and predefined behavioral categories, which are inherently subjective and limited in scalability. In this study, we present an unsupervised machine learning framework for discovering emergent social roles from animal interaction data through the integration of network science and clustering analysis.

Our methodology constructs weighted interaction networks from pairwise behavioral data, extracts a comprehensive set of network-theoretic features — including centrality measures, clustering coefficients, and community membership — and applies multiple unsupervised clustering algorithms (K-Means, DBSCAN, Agglomerative, and Spectral Clustering) to identify distinct social roles. Dimensionality reduction via PCA and UMAP enables visualization and interpretation of the resulting role space.

*[PLACEHOLDER: Insert key quantitative findings here. Include: number of distinct roles discovered, best-performing clustering algorithm and its evaluation scores (Silhouette Score, Calinski-Harabasz Index, Davies-Bouldin Index), and summary of temporal stability results.]*

We further analyze the temporal stability of role assignments through a sliding window approach, revealing *[PLACEHOLDER: describe temporal findings — e.g., whether roles are stable, dynamic, or exhibit seasonal transitions]*. Our framework provides a reproducible, data-driven alternative to manual role classification and demonstrates the potential of unsupervised learning for hypothesis generation in computational ethology.

**Word Count:** ~250 | **Paper Type:** Research Article

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Literature Review](#2-literature-review)
3. [Dataset Description](#3-dataset-description)
4. [Methodology](#4-methodology)
5. [Results](#5-results)
6. [Discussion](#6-discussion)
7. [Conclusion](#7-conclusion)
8. [Future Work](#8-future-work)
9. [References](#references)

---

## 1. Introduction

### 1.1 Background on Computational Ethology

Ethology, the scientific study of animal behavior, has traditionally relied on direct observation and manual annotation of behavioral patterns. While this approach has yielded foundational insights into animal social organization — from dominance hierarchies in primates (de Waal, 1982) to cooperative hunting in wolves (Mech, 1999) — it faces inherent limitations in scalability, objectivity, and the ability to detect subtle, emergent patterns within complex social systems.

Computational ethology represents a paradigm shift in this field. By leveraging advances in machine learning, computer vision, and sensor technology, researchers can now quantify behavior at unprecedented scales and resolutions (Anderson & Perona, 2014). The application of computational methods transforms behavioral research from a primarily descriptive discipline into one capable of rigorous, data-driven hypothesis generation and testing.

Central to this transformation is the concept of **social network analysis** (SNA), which represents social systems as graphs where individuals are nodes and interactions are edges. Pioneered in human sociology and subsequently adapted for animal behavior studies (Croft et al., 2008; Farine & Whitehead, 2015), SNA provides a mathematical framework for characterizing an individual's position within its social group. Network-derived metrics such as centrality, clustering coefficient, and community membership offer quantitative descriptors of social roles that transcend species-specific behavioral categories.

### 1.2 Motivation

Despite advances in both network analysis and machine learning, the integration of these approaches for automated social role discovery in animal groups remains relatively unexplored. Most existing studies either (a) apply network analysis without systematic role classification, or (b) use supervised machine learning that requires predefined role labels — which are often unavailable or subjective in ethological contexts.

The motivation for this research is threefold:

1. **Objectivity**: By using unsupervised methods, we eliminate observer bias in role classification, allowing the data to reveal social structures without imposing preconceived categories.

2. **Scalability**: Our computational pipeline can process large-scale interaction datasets that would be impractical to analyze manually, enabling studies of larger groups and longer temporal scales.

3. **Reproducibility**: A modular, well-documented pipeline ensures that results can be independently verified and the methodology can be applied across species and contexts.

### 1.3 Research Gap

The current literature reveals several important gaps:

- **Lack of integration**: Network analysis and machine learning are often applied in isolation rather than as complementary components of a unified pipeline.
- **Limited temporal analysis**: Most studies analyze social roles as static properties, neglecting the dynamic nature of social organization.
- **Methodological fragmentation**: No standardized framework exists for comparing different clustering approaches in the context of ethological role discovery.
- **Evaluation challenges**: Without ground-truth labels, evaluating the quality and biological meaningfulness of discovered roles requires novel assessment strategies.

### 1.4 Contributions

This paper makes the following contributions:

1. **An integrated pipeline** combining network construction, feature engineering, dimensionality reduction, and unsupervised clustering for automated social role discovery.
2. **A systematic comparison** of multiple clustering algorithms (K-Means, DBSCAN, Agglomerative, Spectral) applied to network-derived features.
3. **A temporal analysis framework** using sliding windows to assess the stability and dynamics of role assignments over time.
4. **A comprehensive evaluation strategy** using internal validation metrics adapted for the unsupervised ethological context.
5. **A reproducible, open-source implementation** available for use and extension by the research community.

---

## 2. Literature Review

### 2.1 Animal Social Behavior Studies

The study of animal social behavior has a rich history spanning over a century. Lorenz (1935) and Tinbergen (1951) established the foundations of ethology, emphasizing the importance of observing behavior in natural contexts. Subsequent work by Wilson (1975) in sociobiology and Hinde (1976) on the structure of social relationships provided theoretical frameworks for understanding social organization.

Social roles — defined as consistent patterns of behavior and social position exhibited by individuals — have been documented across diverse taxa. Examples include sentinel behavior in meerkats (Clutton-Brock et al., 1999), leadership in fish schools (Couzin et al., 2005), and brokerage roles in primate groups (Brent, 2015). However, the identification and classification of these roles has traditionally relied on researcher-defined behavioral categories, introducing subjectivity and limiting cross-study comparability.

### 2.2 Network Analysis in Ethology

Social network analysis (SNA) was introduced to animal behavior studies in the early 2000s, building on decades of development in human social science (Wasserman & Faust, 1994). Key contributions include:

- **Croft et al. (2008)** demonstrated the application of network metrics to fish schooling behavior, showing that network position predicts individual fitness outcomes.
- **Farine & Whitehead (2015)** provided a comprehensive methodological review of animal social network analysis, establishing best practices for network construction and analysis.
- **Brent (2015)** reviewed the role of social networks in primate ecology, demonstrating how network position influences disease transmission, information flow, and reproductive success.
- **Aplin et al. (2015)** used network analysis to track the spread of novel behaviors through wild bird populations, demonstrating the power of SNA for studying cultural transmission.

Network-theoretic features commonly used in ethological studies include:
- **Degree centrality**: The number (or weighted sum) of an individual's connections
- **Betweenness centrality**: How often an individual lies on shortest paths between others
- **Closeness centrality**: How quickly an individual can reach all others in the network
- **Eigenvector centrality**: A measure of influence based on the centrality of one's connections
- **Clustering coefficient**: The density of connections among an individual's neighbors

### 2.3 Machine Learning in Behavioral Ecology

The application of machine learning to behavioral ecology has accelerated rapidly:

- **Supervised approaches**: DeepLabCut (Mathis et al., 2018) and SLEAP (Pereira et al., 2022) use deep learning for pose estimation from video data, enabling automated behavioral quantification.
- **Unsupervised behavioral classification**: Berman et al. (2014) applied dimensionality reduction (t-SNE) to behavioral feature spaces to discover behavioral categories in *Drosophila*, demonstrating the power of unsupervised methods for behavioral phenotyping.
- **Clustering for social structure**: Whitehead (2008) applied hierarchical clustering to association matrices for identifying social units in cetacean populations.
- **Deep learning for behavior**: Wiltschko et al. (2015) used autoregressive hidden Markov models (AR-HMMs) to discover sub-second behavioral motifs in mice, showing that unsupervised methods can reveal behavioral structure at temporal scales inaccessible to human observation.

### 2.4 Gap Analysis

Despite these advances, significant gaps remain:

| Gap | Description |
|-----|-------------|
| **Integration gap** | Network analysis and ML clustering are rarely combined in a single, systematic pipeline for role discovery |
| **Temporal gap** | Most studies treat social roles as static, ignoring how roles shift over time |
| **Comparison gap** | No standardized comparison of clustering methods exists for ethological social role discovery |
| **Evaluation gap** | Lack of frameworks for evaluating discovered roles without ground-truth labels |
| **Reproducibility gap** | Few studies provide fully reproducible code and data pipelines |

This study addresses all five gaps through an integrated, temporally-aware, multi-algorithm pipeline with comprehensive evaluation.

---

## 3. Dataset Description

### 3.1 Data Sources

*[PLACEHOLDER: Describe the specific datasets used. Include:]*
- *Source of the data (field study, existing database, simulated, etc.)*
- *Species studied*
- *Study location and duration*
- *Data collection methodology (direct observation, tracking devices, camera traps, etc.)*
- *Ethical approvals and permits*

### 3.2 Data Characteristics

The datasets used in this study contain pairwise interaction records between individuals in animal groups. Key characteristics include:

| Characteristic | Dataset 1 | Dataset 2 |
|---------------|-----------|-----------|
| Number of individuals | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| Number of interactions | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| Temporal span | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| Interaction types | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| Temporal resolution | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| Missing data rate | *[PLACEHOLDER]* | *[PLACEHOLDER]* |

### 3.3 Preprocessing Steps

Data preprocessing follows a systematic pipeline:

1. **Data Validation**: Schema verification, type checking, and integrity constraints
2. **Missing Value Handling**: *[Describe strategy — e.g., removal, imputation, or flagging]*
3. **Temporal Alignment**: Standardization of timestamps to a consistent format and timezone
4. **Noise Filtering**: Removal of spurious or erroneous interaction records based on *[criteria]*
5. **Normalization**: Standardization of interaction weights/durations where applicable
6. **Train-Test Splitting**: For temporal analysis, data is segmented into time windows of *[duration]*

---

## 4. Methodology

### 4.1 Network Construction

We construct weighted, undirected interaction networks where:

- **Nodes** represent individual animals: V = {v₁, v₂, ..., vₙ} where n is the number of individuals
- **Edges** represent observed interactions: E ⊆ V × V
- **Edge weights** encode interaction frequency or duration:

  w(vᵢ, vⱼ) = Σₜ I(vᵢ, vⱼ, t)

  where I(vᵢ, vⱼ, t) is an indicator function (or duration measure) for an interaction between individuals vᵢ and vⱼ at time t.

The resulting adjacency matrix **A** is symmetric, with Aᵢⱼ = w(vᵢ, vⱼ).

**Graph-level metrics** computed for network characterization:

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| Density | ρ = 2|E| / (n(n-1)) | Fraction of possible edges present |
| Average Path Length | L = (1/n(n-1)) Σᵢ≠ⱼ d(vᵢ, vⱼ) | Mean shortest path between all pairs |
| Transitivity | T = 3 × (# triangles) / (# connected triples) | Tendency of nodes to cluster |
| Diameter | D = max{d(vᵢ, vⱼ)} | Longest shortest path |

### 4.2 Feature Engineering

For each individual (node), we compute a feature vector **x** ∈ ℝᵈ composed of the following network-theoretic features:

**Centrality Measures:**

1. **Degree Centrality**: C_D(v) = deg(v) / (n - 1)
   - Measures direct connectivity

2. **Weighted Degree (Strength)**: s(v) = Σⱼ Aᵥⱼ
   - Total interaction weight

3. **Betweenness Centrality**: C_B(v) = Σₛ≠ᵥ≠ₜ (σₛₜ(v) / σₛₜ)
   - Where σₛₜ is the total number of shortest paths from s to t, and σₛₜ(v) is the number passing through v

4. **Closeness Centrality**: C_C(v) = (n - 1) / Σᵤ d(v, u)
   - Inverse average distance to all other nodes

5. **Eigenvector Centrality**: C_E(v) = (1/λ) Σⱼ Aᵥⱼ C_E(vⱼ)
   - Recursive measure of influence based on neighbor centrality

6. **PageRank**: PR(v) = (1 - α)/n + α Σᵤ∈N(v) PR(u)/deg(u)
   - Damped influence metric (α = 0.85)

**Structural Features:**

7. **Clustering Coefficient**: CC(v) = 2|{eⱼₖ : vⱼ, vₖ ∈ N(v), eⱼₖ ∈ E}| / (deg(v)(deg(v) - 1))
   - Local clustering tendency

8. **Community Membership**: Detected via the Louvain algorithm (Blondel et al., 2008)
   - Encoded as a categorical feature

9. **Local Efficiency**: E_loc(v) — efficiency of the subgraph induced by v's neighbors

### 4.3 Dimensionality Reduction

To enable visualization and mitigate the curse of dimensionality:

1. **Principal Component Analysis (PCA)**: Linear projection to the top k components capturing ≥95% of variance
   - Standardize features (zero mean, unit variance) before PCA
   - Analyze explained variance ratio to determine optimal k

2. **UMAP (Uniform Manifold Approximation and Projection)**: Non-linear embedding into 2D
   - Hyperparameters: n_neighbors=15, min_dist=0.1, metric='euclidean'
   - Preserves local and global structure for visualization

### 4.4 Clustering Algorithms

We apply and compare four unsupervised clustering algorithms:

| Algorithm | Key Parameters | Strengths |
|-----------|---------------|-----------|
| **K-Means** | k (number of clusters) | Simple, scalable, well-understood |
| **DBSCAN** | ε (neighborhood radius), MinPts | Discovers arbitrary shapes, identifies noise |
| **Agglomerative** | k, linkage method | Hierarchical structure, dendrogram visualization |
| **Spectral** | k, affinity function | Captures non-convex cluster shapes |

**K-Means optimization**: The optimal k is determined using the elbow method and silhouette analysis.

**DBSCAN parameter selection**: ε is estimated from the k-distance plot; MinPts is set based on feature dimensionality (commonly 2 × d).

### 4.5 Temporal Analysis

To assess the temporal dynamics of social roles, we implement a **sliding window** approach:

1. **Segmentation**: Divide the temporal span into overlapping windows of width W with step size S
2. **Per-window pipeline**: For each window, repeat: network construction → feature extraction → clustering
3. **Role tracking**: Align clusters across windows using the Hungarian algorithm (Kuhn, 1955) for optimal matching
4. **Stability metrics**:
   - **Role Retention Rate**: RR = |{v : role(v, t) = role(v, t+1)}| / n
   - **Transition Matrix**: P(i→j) = |{v : role(v, t)=i ∧ role(v, t+1)=j}| / |{v : role(v, t)=i}|
   - **Normalized Mutual Information (NMI)**: Between consecutive window clusterings

### 4.6 Evaluation Framework

In the absence of ground-truth labels, we employ internal clustering validation metrics:

| Metric | Formula | Range | Optimal |
|--------|---------|-------|---------|
| **Silhouette Score** | s(i) = (b(i) - a(i)) / max(a(i), b(i)) | [-1, 1] | Higher is better |
| **Calinski-Harabasz Index** | CH = [tr(B_k)/(k-1)] / [tr(W_k)/(n-k)] | [0, ∞) | Higher is better |
| **Davies-Bouldin Index** | DB = (1/k) Σᵢ max_{j≠i} (σᵢ + σⱼ)/d(cᵢ, cⱼ) | [0, ∞) | Lower is better |

Where:
- a(i) = mean intra-cluster distance for sample i
- b(i) = mean nearest-cluster distance for sample i
- B_k = between-cluster scatter matrix
- W_k = within-cluster scatter matrix
- σᵢ = average distance of samples in cluster i to centroid cᵢ

---

## 5. Results

> ⚠️ **PLACEHOLDER SECTION — TO BE FILLED AFTER RUNNING EXPERIMENTS**
>
> This section will contain the actual experimental results. All values below are template placeholders.

### 5.1 Network Analysis Results

*[PLACEHOLDER: Describe the properties of the constructed interaction networks]*

**Expected content:**
- Graph-level statistics table (nodes, edges, density, average path length, transitivity, diameter)
- Degree distribution analysis (type of distribution — e.g., power-law, exponential)
- Network visualization figures
- Community structure analysis results

| Metric | Dataset 1 | Dataset 2 |
|--------|-----------|-----------|
| Nodes | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| Edges | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| Density | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| Avg. Path Length | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| Transitivity | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| Diameter | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| Communities Detected | *[PLACEHOLDER]* | *[PLACEHOLDER]* |

*[PLACEHOLDER: Insert network visualization figure]*

### 5.2 Clustering Results

*[PLACEHOLDER: Present the clustering results for each algorithm]*

**Expected content:**
- Optimal cluster count determination (elbow plots, silhouette analysis)
- Evaluation metrics comparison table across algorithms
- Cluster size distributions
- PCA/UMAP scatter plots colored by cluster assignment

**Evaluation Metrics Comparison:**

| Algorithm | k | Silhouette | Calinski-Harabasz | Davies-Bouldin |
|-----------|---|------------|-------------------|----------------|
| K-Means | *[PLACEHOLDER]* | *[PLACEHOLDER]* | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| DBSCAN | *[auto]* | *[PLACEHOLDER]* | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| Agglomerative | *[PLACEHOLDER]* | *[PLACEHOLDER]* | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| Spectral | *[PLACEHOLDER]* | *[PLACEHOLDER]* | *[PLACEHOLDER]* | *[PLACEHOLDER]* |

*[PLACEHOLDER: Insert clustering visualization figures — UMAP/PCA plots]*

### 5.3 Social Role Characterization

*[PLACEHOLDER: Describe the discovered social roles and their feature profiles]*

**Expected content:**
- Feature profile summaries for each discovered role (radar/spider charts)
- Descriptive labels assigned to each role based on feature patterns
- Example roles might include: Central Connectors, Bridge Builders, Peripheral Members, Community Anchors
- Statistical comparison of feature distributions across roles

**Discovered Roles:**

| Role | Cluster | Key Characteristics | N (%) |
|------|---------|--------------------:|-------|
| *[PLACEHOLDER]* | *[PLACEHOLDER]* | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| *[PLACEHOLDER]* | *[PLACEHOLDER]* | *[PLACEHOLDER]* | *[PLACEHOLDER]* |
| *[PLACEHOLDER]* | *[PLACEHOLDER]* | *[PLACEHOLDER]* | *[PLACEHOLDER]* |

*[PLACEHOLDER: Insert radar chart / feature profile visualization]*

### 5.4 Temporal Stability Analysis

*[PLACEHOLDER: Present the temporal dynamics of role assignments]*

**Expected content:**
- Role retention rates across time windows
- Transition probability matrices (heatmap visualization)
- NMI values between consecutive windows
- Identification of temporally stable vs. dynamic roles
- Visualization of role trajectories over time for selected individuals

*[PLACEHOLDER: Insert temporal analysis figures — retention rate plot, transition matrix heatmap]*

### 5.5 Comparative Analysis

*[PLACEHOLDER: Compare results across algorithms and datasets]*

**Expected content:**
- Cross-algorithm agreement analysis (e.g., adjusted Rand index between clusterings)
- Relative strengths and weaknesses of each algorithm for this application
- Cross-dataset comparison (if applicable)

---

## 6. Discussion

### 6.1 Interpretation Framework

*[PLACEHOLDER: Interpret the discovered roles in the context of existing ethological knowledge]*

The interpretation of computationally discovered roles should be approached with careful consideration of:

1. **Convergent validity**: Do the discovered roles align with previously documented behavioral categories?
2. **Feature-based interpretation**: What network properties distinguish each role, and what do they imply behaviorally?
3. **Ecological relevance**: Do the role distributions and dynamics make sense given the species' ecology?
4. **Methodological sensitivity**: How robust are the roles to changes in algorithm or parameters?

### 6.2 Biological Implications

*[PLACEHOLDER: Discuss the biological implications of the findings]*

Potential areas of discussion include:
- How the discovered roles relate to known social behavior in the study species
- Whether the role structure suggests functional specialization, dominance hierarchies, or other organizational principles
- Implications for fitness, survival, or reproductive success based on role assignment
- Comparison with theoretical predictions from behavioral ecology

### 6.3 Methodological Contributions

This study makes several methodological contributions to computational ethology:

1. **Integrated pipeline**: By combining network construction, feature engineering, and unsupervised clustering in a single framework, we provide a template for systematic role discovery.
2. **Multi-algorithm comparison**: The parallel application of four clustering methods with standardized evaluation enables informed algorithm selection.
3. **Temporal framework**: The sliding window approach for tracking role dynamics addresses a significant gap in the literature.
4. **Reproducibility**: Full code availability and detailed documentation ensure that our methods can be replicated and extended.

### 6.4 Limitations

We acknowledge the following limitations:

1. **Unsupervised evaluation**: Without ground-truth role labels, evaluation relies on internal metrics that measure cluster quality but not biological meaningfulness.
2. **Network construction assumptions**: The choice to represent interactions as undirected, weighted edges may not capture the full complexity of directional or context-dependent social behaviors.
3. **Temporal resolution**: The sliding window approach involves a trade-off between temporal resolution and statistical reliability within each window.
4. **Species generalizability**: Results from specific datasets may not generalize across species with different social organizations.
5. **Feature selection**: The set of network features, while comprehensive, may not capture all behaviorally relevant aspects of social position.
6. **Sample size**: The findings should be validated with larger datasets and additional species to confirm generalizability.

---

## 7. Conclusion

*[PLACEHOLDER: Write the conclusion after experiments are completed]*

This study presents an unsupervised machine learning framework for discovering emergent social roles in animal groups through the integration of network science and clustering analysis. Our approach:

- Constructs weighted interaction networks from pairwise behavioral data
- Extracts comprehensive network-theoretic features characterizing each individual's social position
- Applies and compares multiple clustering algorithms to identify distinct social roles
- Analyzes the temporal dynamics of role assignments using a sliding window framework

*[PLACEHOLDER: Summarize key findings]*

The framework demonstrates that *[PLACEHOLDER: state whether the approach successfully identified meaningful social roles]* and provides a reproducible, extensible methodology for future studies in computational ethology. By removing the need for predefined role categories, our approach enables truly data-driven discovery of social organization.

---

## 8. Future Work

Building on this foundation, several directions for future research emerge:

### Short-Term Extensions
- Incorporation of additional network features (e.g., motif participation, k-core membership)
- Application of Gaussian Mixture Models and OPTICS clustering algorithms
- Statistical significance testing through permutation-based null models
- Cross-validation of temporal results with different window sizes

### Medium-Term Goals
- Integration of Graph Neural Networks (GNNs) for learning role representations directly from graph structure
- Development of real-time role tracking pipelines for streaming interaction data
- Multi-modal data integration combining network features with spatial and behavioral data
- Application to multiple species for cross-species comparison

### Long-Term Vision
- Publication of a comprehensive software package for computational ethology role analysis
- Collaboration with field biologists for ground-truth validation studies
- Development of predictive models for role transitions
- Integration with conservation biology for understanding social structure impacts on population viability

---

## References

1. Anderson, D. J., & Perona, P. (2014). Toward a science of computational ethology. *Neuron*, 84(1), 18–31. https://doi.org/10.1016/j.neuron.2014.09.005

2. Aplin, L. M., Farine, D. R., Morand-Ferron, J., Cockburn, A., Thornton, A., & Sheldon, B. C. (2015). Experimentally induced innovations lead to persistent culture via conformity in wild birds. *Nature*, 518(7540), 538–541. https://doi.org/10.1038/nature13998

3. Berman, G. J., Choi, D. M., Bialek, W., & Shaevitz, J. W. (2014). Mapping the stereotyped behaviour of freely moving fruit flies. *Journal of the Royal Society Interface*, 11(99), 20140672. https://doi.org/10.1098/rsif.2014.0672

4. Blondel, V. D., Guillaume, J.-L., Lambiotte, R., & Lefebvre, E. (2008). Fast unfolding of communities in large networks. *Journal of Statistical Mechanics: Theory and Experiment*, 2008(10), P10008. https://doi.org/10.1088/1742-5468/2008/10/P10008

5. Brent, L. J. N. (2015). Friends of friends: Are indirect connections in social networks important to animal behaviour? *Animal Behaviour*, 103, 211–222. https://doi.org/10.1016/j.anbehav.2015.01.020

6. Clutton-Brock, T. H., O'Riain, M. J., Brotherton, P. N. M., Gaynor, D., Kansky, R., Griffin, A. S., & Manser, M. (1999). Selfish sentinels in cooperative mammals. *Science*, 284(5420), 1640–1644. https://doi.org/10.1126/science.284.5420.1640

7. Couzin, I. D., Krause, J., Franks, N. R., & Levin, S. A. (2005). Effective leadership and decision-making in animal groups on the move. *Nature*, 433(7025), 513–516. https://doi.org/10.1038/nature03236

8. Croft, D. P., James, R., & Krause, J. (2008). *Exploring Animal Social Networks*. Princeton University Press.

9. de Waal, F. B. M. (1982). *Chimpanzee Politics: Power and Sex among Apes*. Jonathan Cape.

10. Farine, D. R., & Whitehead, H. (2015). Constructing, conducting and interpreting animal social network analysis. *Journal of Animal Ecology*, 84(5), 1144–1163. https://doi.org/10.1111/1365-2656.12418

11. Hinde, R. A. (1976). Interactions, relationships and social structure. *Man*, 11(1), 1–17. https://doi.org/10.2307/2800384

12. Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly*, 2(1‐2), 83–97. https://doi.org/10.1002/nav.3800020109

13. Lorenz, K. (1935). Der Kumpan in der Umwelt des Vogels. *Journal für Ornithologie*, 83, 137–213.

14. Mathis, A., Mamidanna, P., Cury, K. M., Abe, T., Murthy, V. N., Mathis, M. W., & Bethge, M. (2018). DeepLabCut: Markerless pose estimation of user-defined body parts with deep learning. *Nature Neuroscience*, 21(9), 1281–1289. https://doi.org/10.1038/s41593-018-0209-y

15. Mech, L. D. (1999). Alpha status, dominance, and division of labor in wolf packs. *Canadian Journal of Zoology*, 77(8), 1196–1203. https://doi.org/10.1139/z99-099

16. Pereira, T. D., Tabris, N., Matber, A., et al. (2022). SLEAP: A deep learning system for multi-animal pose tracking. *Nature Methods*, 19(4), 486–495. https://doi.org/10.1038/s41592-022-01426-1

17. Tinbergen, N. (1951). *The Study of Instinct*. Oxford University Press.

18. Wasserman, S., & Faust, K. (1994). *Social Network Analysis: Methods and Applications*. Cambridge University Press.

19. Whitehead, H. (2008). *Analyzing Animal Societies: Quantitative Methods for Vertebrate Social Analysis*. University of Chicago Press.

20. Wilson, E. O. (1975). *Sociobiology: The New Synthesis*. Harvard University Press.

21. Wiltschko, A. B., Johnson, M. J., Iurilli, G., Peterson, R. E., Katon, J. M., Pashkovski, S. L., Abraira, V. E., Adams, R. P., & Datta, S. R. (2015). Mapping sub-second structure in mouse behavior. *Neuron*, 88(6), 1121–1135. https://doi.org/10.1016/j.neuron.2015.11.031

---

*[END OF RESEARCH REPORT TEMPLATE]*

> **Note to researcher**: This template provides the structure and methodology for the research paper. Fill in the PLACEHOLDER sections with actual experimental results after running the complete analysis pipeline. Ensure all figures are generated from the visualization notebook and referenced appropriately.
