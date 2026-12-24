# Research papers

All relationships were identified retrospectively on 24 December 2026. Method labels indicate implementation overlap, without implying prior consultation. DOI identity was checked against Crossref. HTTP codes describe the publisher response after redirection. PDF links include preprints where indicated.

## Core literature

### R01 · A mathematical model for predicting fire spread in wildland fuels

Richard C. Rothermel (1972). *U.S. Department of Agriculture, Forest Service, Intermountain Forest and Range Experiment Station*. [doi:10.2737/int-rp-115](https://doi.org/10.2737/int-rp-115) · [Publisher PDF](https://research.fs.usda.gov/download/treesearch/32533.pdf)

**Fire behaviour** · Conceptually related research. A fuel-bed energy balance relates spread rate to environmental forcing. FIRELINE uses wind, grade and fuel in a probabilistic step. It does not solve the Rothermel equations.

Verified DOI and metadata · Publisher HTTP 403.

### R02 · PROPAGATOR: An Operational Cellular-Automata Based Wildfire Simulator

Andrea Trucchia, Mirko D’Andrea, Francesco Baghino, Paolo Fiorucci, Luca Ferraris, Dario Negro, Andrea Gollini, Massimiliano Severino (2020). *Fire*. [doi:10.3390/fire3030026](https://doi.org/10.3390/fire3030026) · [Publisher PDF](https://mdpi-res.com/d_attachment/fire/fire-03-00026/article_deploy/fire-03-00026.pdf) · [Local CC BY 4.0 copy](papers/Trucchia-2020-PROPAGATOR.pdf)

**Cellular spread** · Conceptually related research. PROPAGATOR uses stochastic neighbour transitions to map possible fire growth. FIRELINE also samples spread on a grid. Neither its parameters nor its validation transfer to this simulator.

Verified DOI and metadata · Publisher HTTP 403.

### R03 · Next Day Wildfire Spread: A Machine Learning Dataset to Predict Wildfire Spreading From Remote-Sensing Data

Fantine Huot, R. Lily Hu, Nita Goyal, Tharun Sankar, Matthias Ihme, Yi-Fan Chen (2022). *IEEE Transactions on Geoscience and Remote Sensing*. [doi:10.1109/tgrs.2022.3192974](https://doi.org/10.1109/tgrs.2022.3192974) · [Preprint PDF](https://arxiv.org/pdf/2112.02447)

**Historical data** · Retrospectively identified supporting literature. Daily remote-sensing patches pair prior fire and environmental channels with future masks. This supports next-day segmentation as a task. Exact provenance of the V8 split remains unverified.

Verified DOI and metadata · Publisher HTTP 202.

### R04 · U-Net: Convolutional Networks for Biomedical Image Segmentation

Olaf Ronneberger, Philipp Fischer, Thomas Brox (2015). *Lecture Notes in Computer Science*. [doi:10.1007/978-3-319-24574-4_28](https://doi.org/10.1007/978-3-319-24574-4_28) · [Preprint PDF](https://arxiv.org/pdf/1505.04597)

**V5 encoder and decoder** · Adapted methodology. U-Net combines fine spatial features with deep context through skip connections. FirelineUNetV5 uses this pattern. Biomedical results do not establish wildfire performance.

Verified DOI and metadata · Publisher HTTP 200.

### R13 · The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets

Takaya Saito, Marc Rehmsmeier (2015). *PLOS ONE*. [doi:10.1371/journal.pone.0118432](https://doi.org/10.1371/journal.pone.0118432) · [Publisher PDF](https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0118432&type=printable) · [Local CC BY 4.0 copy](papers/Saito-2015-Precision-Recall.pdf)

**Evaluation** · Retrospectively identified supporting literature. Precision–recall analysis exposes false alarms under class imbalance. FIRELINE reports AP alongside ROC AUC. AP depends on prevalence and cannot be compared across unrelated splits.

Verified DOI and metadata · Publisher HTTP 200.

### R15 · A note on two problems in connexion with graphs

E. W. Dijkstra (1959). *Numerische Mathematik*. [doi:10.1007/bf01386390](https://doi.org/10.1007/bf01386390)

**Command routes** · Directly implemented methodology. Nonnegative edge costs permit shortest-path expansion. reachable_targets computes routes from eligible crews. Grid distance omits terrain-dependent travel speed.

Verified DOI and metadata · Publisher HTTP 200.

### R06 · The Hungarian method for the assignment problem

H. W. Kuhn (1955). *Naval Research Logistics Quarterly*. [doi:10.1002/nav.3800020109](https://doi.org/10.1002/nav.3800020109)

**Dispatch** · Conceptually related research. Kuhn constructs minimum-cost assignments by matching. Joint dispatch shares the objective. SciPy uses modified Jonker–Volgenant and solves a single decision epoch.

Verified DOI and metadata · Publisher HTTP 403.

## Supporting literature

### R05 · A Formal Basis for the Heuristic Determination of Minimum Cost Paths

Peter Hart, Nils Nilsson, Bertram Raphael (1968). *IEEE Transactions on Systems Science and Cybernetics*. [doi:10.1109/tssc.1968.300136](https://doi.org/10.1109/tssc.1968.300136)

**Legacy routing** · Directly implemented methodology. A* orders paths by accumulated and estimated cost. Its optimality depends on heuristic conditions. plan_astar_route implements this search in a separate routing path.

Verified DOI and metadata · Publisher HTTP 202.

### R07 · Deep Residual Learning for Image Recognition

Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (2016). *2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*. [doi:10.1109/cvpr.2016.90](https://doi.org/10.1109/cvpr.2016.90) · [Preprint PDF](https://arxiv.org/pdf/1512.03385)

**V7 blocks** · Adapted methodology. Residual mappings provide shortcut paths for learning deeper representations. ResidualConvBlock uses shortcuts. Classification results cannot quantify their contribution here.

Verified DOI and metadata · Publisher HTTP 202.

### R08 · Road Extraction by Deep Residual U-Net

Zhengxin Zhang, Qingjie Liu, Yunhong Wang (2018). *IEEE Geoscience and Remote Sensing Letters*. [doi:10.1109/lgrs.2018.2802944](https://doi.org/10.1109/lgrs.2018.2802944) · [Preprint PDF](https://arxiv.org/pdf/1711.10684)

**V7 segmentation** · Conceptually related research. Residual U-Net combines residual feature extraction with dense decoding for roads. The architectural resemblance does not establish code reuse or performance on fire masks.

Verified DOI and metadata · Publisher HTTP 202.

### R09 · Random Forests

Leo Breiman (2001). *Machine Learning*. [doi:10.1023/a:1010933404324](https://doi.org/10.1023/a:1010933404324)

**Ignition and spread** · Directly implemented methodology. Random forests aggregate randomized trees to limit variance. FIRELINE uses an ignition forest and tested a propagation forest. Shared synthetic terrain limits generalization.

Verified DOI and metadata · Publisher HTTP 200.

### R10 · The Regression Analysis of Binary Sequences

D. R. Cox (1958). *Journal of the Royal Statistical Society Series B: Statistical Methodology*. [doi:10.1111/j.2517-6161.1958.tb00292.x](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x)

**Operational classifier** · Directly implemented methodology. Binary regression relates covariates to log odds. The selected classifier fits one-step transitions. Additive log odds can miss interacting environmental effects.

Verified DOI and metadata · Publisher HTTP 403.

### R11 · Greedy function approximation: A gradient boosting machine.

Jerome H. Friedman (2001). *The Annals of Statistics*. [doi:10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)

**Adaptive classifier** · Adapted methodology. Sequential trees fit a loss gradient. Histogram boosting uses that principle with binned inputs. Native missing-value handling is an implementation detail of scikit-learn.

Verified DOI and metadata · Publisher HTTP 200.

### R12 · Transforming classifier scores into accurate multiclass probability estimates

Bianca Zadrozny, Charles Elkan (2002). *Proceedings of the eighth ACM SIGKDD international conference on Knowledge discovery and data mining*. [doi:10.1145/775047.775151](https://doi.org/10.1145/775047.775151)

**V8 calibration** · Directly implemented methodology. Monotone score mapping permits empirical probability correction. FIRELINE applies isotonic calibration to ensemble scores. Tied scores can change average precision.

Verified DOI and metadata · Publisher HTTP 403.

### R14 · A two-dimensional interpolation function for irregularly-spaced data

Donald Shepard (1968). *Proceedings of the 1968 23rd ACM national conference on*. [doi:10.1145/800186.810616](https://doi.org/10.1145/800186.810616)

**Weather** · Adapted methodology. Distance-weighted interpolation reconstructs fields from irregular points. FIRELINE uses inverse-square weights with a distance floor. Sparse stations can miss local extremes.

Verified DOI and metadata · Publisher HTTP 403.

### R16 · An attacker‐defender model for analyzing the vulnerability of initial attack in wildfire suppression

Eghbal Rashidi, Hugh Medal, Aaron Hoskins (2018). *Naval Research Logistics (NRL)*. [doi:10.1002/nav.21792](https://doi.org/10.1002/nav.21792)

**Containment context** · Conceptually related research. An attacker–defender formulation examines initial-attack vulnerability under stress. FIRELINE instead compares fixed dispatch policies. Its scenarios provide no adversarial robustness guarantee.

Verified DOI and metadata · Publisher HTTP 403.

### R17 · An introduction to multisensor data fusion

D.L. Hall, J. Llinas (1997). *Proceedings of the IEEE*. [doi:10.1109/5.554205](https://doi.org/10.1109/5.554205)

**Thermal observations** · Conceptually related research. Multisensor fusion organizes complementary observations into state estimates. FIRELINE filters by time and supports weighted aggregation. The live latest-reading rule cannot quantify correlated sensor errors.

Verified DOI and metadata · Publisher HTTP 202.
