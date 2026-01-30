DeepTaxon

DeepTaxon is a hierarchical deep-learning taxonomy classification pipeline designed 
for high-throughput analysis of 16S RNA and metagenomic sequencing data. 
It trains a multi-output neural network that jointly predicts taxonomic labels 
across all ranks (kingdom through species) 
and performs per-read inference directly on raw FASTA, FASTQ, or manifest-based inputs.
In addition to taxonomic classification, 
DeepTaxon performs antimicrobial resistance (AMR) annotation, 
enabling predicted taxa to be linked to external AMR reference tables 
to identify per-sample resistant species 
for downstream research interpretation.

Workflow Overview
The DeepTaxon pipeline is organized as a set of 
modular, configuration-driven scripts 
that support reproducible training, inference, 
statistical summarization, and AMR integration.

Core Pipeline Scripts
load.py

Exports reference sequences and taxonomy from QIIME2 artifacts 
and creates a single training dataset.

<p align="center">
<img src="figures/qiime_taxonomy_pipeline.png" alt="Load.py workflow" width="780">
</p>

preprocess.py

Converts nucleotide sequences into fixed-length k-mer feature vectors, 
builds label encoders for each taxonomic rank, and constructs 
hierarchical parent–child constraints used during constrained decoding.

train.py

Trains a hierarchical, multi-output neural network 
that shares learned features across levels, and evaluates 
performace at each level 
using evaluation metrics including accuracy and macro-F1 scores.

predict.py

Performs high-throughput, streaming inference on FASTA, FASTQ, or manifest inputs, 
producing per-read taxonomy annotation with confidence scores.

stat.py

Performs statistical summarization including rank-wise label 
frequency tables and confidence histograms.

AMR Integration and Analysis

amr.py

Predicts species for samples 
and joins them to one or more external 
AMR reference tables. It flags AMR-linked predictions.

amr_stat.py

Converts merged taxonomy–AMR outputs into per-sample AMR burden summaries, 
AMR gene and drug-class presence matrices, abundance-weighted contribution tables, 
and diversity metrics for downstream analysis.

Results Aggregation and Visualization
collect_results.py

Generates publication-ready figures and a manuscript-ready results summary 
by consolidating taxonomy predictions, 
rank-wise statistics, and AMR annotations.

Auxiliary Utilities
predict_one.py

Provides rapid, single-sequence (or small FASTA batch) 
inference using the trained DeepTaxon model, 
reporting both unconstrained per-rank predictions 
and hierarchy-constrained lineage decoding.

End-to-End Pipeline Flow
Input

QIIME2 .qza artifacts containing reference sequences and taxonomic annotations.

Reference Preparation

Export and normalize reference data to construct a clean, hierarchical training dataset (load.py).

Feature Engineering

Transform sequences into k-mer vectors and build hierarchical encoders and constraints (preprocess.py).

Model Training

Train a shared-representation, multi-head neural network across all taxonomic ranks (train.py).

Inference

Generate per-read taxonomy predictions with confidence scores and optional hierarchy-aware decoding (predict.py).

Statistical Summarization

Produce rank-wise frequency tables and confidence diagnostics for quality control (stat.py).

AMR Annotation and Analysis

Link species-level predictions to AMR reference data and compute per-sample resistance summaries (amr.py, amr_stat.py).

Reporting and Visualization

Generate figures and manuscript-ready summaries for publication and downstream interpretation (collect_results.py).

<p align="center">
<img src="figures/end_to_end_pipeline_flow.png" alt="Load.py workflow" width="780">
</p>


Methods:
A) Reference Preparation (load.py)
DeepTaxon begins with a rigorous data ingestion and taxonomy normalization stage designed to produce 
a high-confidence, hierarchically consistent training corpus from different reference databases. 
This stage is implemented in load.py and operates directly on QIIME2 artifacts.

Reference Data Export and Harmonization
Reference sequence and taxonomy artifacts (.qza) are exported using the QIIME2 tooling interface, 
yielding raw nucleotide sequences (FASTA) and corresponding taxonomy tables. 
Sequence identifiers are used to perform a strict one-to-one merge between 
sequences and taxonomy annotations,
ensuring that only entries with valid sequence–taxonomy mappings are retained.
All nucleotide sequences are normalized to uppercase DNA alphabets (U→T), 
enabling consistent downstream k-mer generation.

Canonicalization of Taxonomic Labels
To eliminate superficial inconsistencies across reference databases, 
DeepTaxon applies a canonicalization step to all taxonomic strings prior to filtering:
Rank prefixes are normalized to lowercase (e.g., K__, k__, D__ → k__)
Domain-level labels (d__) are cosmetically mapped to k__ to preserve a uniform seven-rank hierarchy
Taxon names are lower-cased and whitespace-normalized to collapse case-variant or formatting-variant entries
Taxonomic strings are preserved as semicolon-delimited hierarchical paths
This normalization ensures that biologically identical taxa 
are not fragmented into distinct labels due to formatting artifacts

Early Exclusion of Non-Target and Contaminant Taxa
DeepTaxon explicitly removes entire taxonomic lineages that are outside the 
intended bacterial scope or represent technical artifacts. 
Entries are flagged for exclusion if any rank contains:
Eukaryotic lineages (e.g., Eukaryota)
Organelle-derived sequences (chloroplast, mitochondria)
Unassigned or placeholder taxonomy labels
This early exclusion step prevents contamination of the 
training signal and avoids implicit bias toward non-target biological domains.

Detection and Removal of Unresolved Species Labels
Species-level annotations undergo a dedicated resolution check designed to 
eliminate ambiguous or placeholder taxa that frequently appear in reference databases. 
Species labels are marked as unresolved and excluded if they contain:
Generic placeholders (e.g., sp, sp2, spXXXX)
Explicit unresolved tokens (e.g., uncultured, unclassified, metagenome)
Proteobacterial placeholder descriptors (e.g., alpha proteobacterium)
Empty or syntactically incomplete species fields
This filtering step is intentionally conservative and ensures 
that species-level learning is grounded in biologically interpretable labels rather than database artifacts.

Hierarchical Completeness and Rank Integrity
Taxonomic entries are evaluated for hierarchical completeness across the full rank set
(kingdom → phylum → class → order → family → genus → species).
Rather than immediately dropping incomplete records, 
DeepTaxon retains rank-specific usability flags, allowing the same dataset to support:
Species-level training (strict completeness required)
Genus-level or higher-rank analyses (partial completeness allowed)
This design supports flexible downstream modeling while preserving 
transparency about label quality at each rank.

Minimum Support Thresholds for Species-Level Learning
To prevent overfitting to sparsely represented taxa, 
DeepTaxon enforces a configurable minimum observation threshold per species. 
Only species with at least N reference sequences (default: 10) are retained for species-level training.
This thresholding is applied after unresolved species filtering, 
ensuring that counts reflect only biologically valid labels.
Dataset Augmentation (Optional)

To improve model robustness to sequencing noise and strand orientation, 
load.py supports optional sequence augmentation:
Random base mutation at a configurable per-base rate
Reverse-complement generation to enforce strand invariance
Augmented sequences retain their original taxonomy while being explicitly tagged, 
enabling controlled experimentation with augmentation strategies.

Unified Training Dataset Output
After cleaning, filtering, and optional augmentation, 
all reference datasets are concatenated into a single, unified CSV containing:
Nucleotide sequence
Canonicalized hierarchical taxonomy labels
Rank-specific usability flags
Dataset provenance metadata

This combined dataset serves as the sole input to downstream preprocessing, 
model training, and evaluation stages.

Figure 1 — Dataset flow diagram (QIIME2 → cleaned combined CSV)
What to show:


B) Feature Engineering (preprocess.py)
Following dataset assembly in load.py, 
DeepTaxon performs deterministic preprocessing to convert raw nucleotide sequences 
and hierarchical taxonomy strings into model-ready numerical tensors 
and explicit taxonomic constraint structures. 

Sequence Standardization and Length Normalization
Input sequences are standardized prior to feature extraction to 
ensure consistent representation across datasets and sequencing sources. Each sequence is:
Converted to uppercase nucleotides
Sanitized such that any non-ACGT character is replaced with N
Truncated to a fixed maximum length (seq_len)
Right-padded with N to guarantee constant length across all samples
This fixed-length normalization enables 
efficient vectorization and stable model input dimensionality, independent of upstream read-length variation.

Taxonomy Parsing and Rank Alignment
Taxonomic labels are represented as semicolon-delimited hierarchical paths 
and are split into the canonical seven ranks:
Kingdom → Phylum → Class → Order → Family → Genus → Species
Each rank is retained as a separate column for downstream multi-output learning. 
This explicit rank alignment allows DeepTaxon to jointly 
learn taxonomic levels while preserving the hierarchical structure needed for constrained prediction.

Training-Set Quality Enforcement via Export Flags
To maintain label integrity during supervised learning—especially 
at genus and species ranks—preprocess.py preferentially 
applies the rank usability flags computed during export (usable_species, usable_genus). 
This ensures the model is trained only on taxa that satisfy stringent curation criteria 
(e.g., removal of unresolved taxa, removal of contaminant lineages, minimum-per-species support thresholds).
If these flags are absent (e.g., legacy datasets), the script falls back to a conservative, local filtering rule that approximates the export logic and re-enforces minimum-per-taxon support for the configured target level.
This design makes preprocessing both reproducible (flag-driven) and backward compatible (fallback-driven).

K-mer Feature Representation
DeepTaxon represents nucleotide sequences using a fixed k-mer vocabulary over the DNA alphabet {A, C, G, T}. 
For a chosen k, the pipeline constructs the complete vocabulary of size:
4k4^k4k
Each sequence is transformed into a dense, fixed-length k-mer count vector 
where each index corresponds to a specific k-mer and the value is its observed count in the sequence.
This representation yields:
A simple, deterministic feature map
Efficient batchability across large datasets
A direct mechanism to scale model input size via k
The output matrix X is saved as train/validation/test partitions for downstream training.

Stratified Train/Validation/Test Splitting
To preserve class distributions for the chosen training target level 
(typically species or genus), the dataset is split into train/validation/test 
subsets using stratified sampling on the configured target column. 
This ensures that rare taxa are not disproportionately excluded 
from evaluation splits and that reported metrics reflect representative label distributions.

Multi-Rank Label Encoding
For each taxonomic rank, DeepTaxon fits a dedicated LabelEncoder,
mapping string labels to integer class IDs. Encoders are persisted to disk and the encoded labels are saved independently per split and rank:
y_train_<rank>.npy
y_val_<rank>.npy
y_test_<rank>.npy
label_encoder_<rank>.pkl
This enables a single model to learn multi-output hierarchical prediction 
while keeping rank-specific class spaces explicit and auditable.
A machine-readable configuration file (taxonomy_config.json) is also generated, capturing:
k and sequence length parameters
vector dimensionality
the ordered list of taxonomic ranks
number of classes per rank

Explicit Hierarchy Constraints for Consistent Decoding
A key contribution of this preprocessing step is 
the construction of parent→child constraint maps derived from the training corpus. 
Using integer-encoded taxon IDs, the script builds adjacency relationships for each rank transition, e.g.:
Kingdom → Phylum
Phylum → Class
…
Genus → Species
The resulting children_maps.json defines, for each parent ID, 
the allowed child IDs observed in the dataset. 
This artifact supports hierarchy-constrained decoding, 
enabling inference logic to prevent biologically 
invalid predictions (e.g., a species being emitted under the wrong genus) 
by restricting candidate classes at each rank based on upstream predicted parents.
Preprocess outputs (what this script writes)
X_train.npy, X_val.npy, X_test.npy
y_*_<rank>.npy for each rank
label_encoder_<rank>.pkl for each rank
vocab_index.json
taxonomy_config.json
children_maps.json
 
Publishable figures for preprocess.py
Figure 5 — k-mer feature construction
What to show:

A clean visual that explains:
sequence → sliding window k-mers → counts → numeric vector
Example using k=4:

“ACGTACGT…” → {ACGT:2, CGTA:1, …} → vector length 4^k
Why it’s publishable:

It explains your model input representation clearly.
Caption idea:

“Conversion of fixed-length sequences into k-mer count vectors used as model inputs.”
Figure 6 — Data splitting strategy
What to show:

Pie chart or bar chart showing % split (train/val/test) and confirm stratification.
Even better: show class overlap across splits (counts per split).
Caption idea:

“Stratified train/validation/test split preserving target-level label distribution.”
Figure 7 — Taxonomic hierarchy graph
What to plot:

Figure 8 — Class imbalance across ranks
What to plot:

Bar chart of “number of classes” per rank:

Kingdom (few) → Species (many)
This will visually show why species-level prediction is harder.
Caption idea:
“Number of unique classes per taxonomic rank after preprocessing.”

C) Model Training  (train.py)
DeepTaxon trains a single neural network to jointly 
predict taxonomic labels across multiple ranks using a shared representation 
with rank-specific output heads. 
This is implemented in train.py and consumes the preprocessed k-mer feature matrices 
(X_train/val/test) and rank-wise encoded labels produced by preprocess.py.

Multi-Output Architecture
The model receives a fixed-dimensional k-mer count vector as input 
and learns a shared hidden representation through fully connected layers with normalization and regularization:
Dense (1024, ReLU) → BatchNorm → Dropout (0.4)
Dense (512, ReLU) → BatchNorm → Dropout (0.3)
From this shared representation, DeepTaxon branches into multiple softmax output heads, 
one per taxonomic rank (Kingdom through Species). 
Each head is a multiclass classifier trained 
to predict the rank-specific label space using a standard softmax cross-entropy objective.
This design enables the network to learn reusable features 
that generalize across ranks, while still optimizing rank-specific discrimination.

Training Objective and Optimization
Training is performed using the Adam optimizer with categorical cross-entropy loss 
applied independently to each rank head. 
The overall training loss is the aggregate of per-head losses, 
yielding simultaneous supervision across all taxonomic levels.
To reduce overfitting and preserve generalization across large reference corpora, 
dropout and batch normalization are applied in the shared representation layers.

Model Selection and Checkpointing
The training process uses validation loss for model selection. 
The best-performing checkpoint (lowest validation loss) 
is persisted as a complete Keras model artifact, allowing consistent reuse for downstream inference.

Rank-Wise Evaluation and Metrics Export
After training, the best checkpoint is evaluated on an independent held-out test set. 
For each taxonomic rank, DeepTaxon computes:
Accuracy
Macro-averaged F1 score
Full per-class precision/recall/F1 summary (classification report)

All evaluation outputs are serialized to a structured JSON file (eval.json) 
to enable reproducible reporting, cross-run comparison, and downstream aggregation.
Note: Hierarchical constraints (parent→child admissibility maps) 
are generated during preprocessing and are primarily intended 
for hierarchy-consistent decoding during inference
model training itself is supervised independently per rank via multi-head cross-entropy.
 
 
Figure 9 — Model architecture diagram
What to show:

A clear architecture schematic:

k-mer vector input → shared dense layers → 7 output heads (one per rank)
Caption idea:

“Multi-output neural network architecture for simultaneous prediction across taxonomic ranks.”
Figure 10 — Training curves
What to plot:

Training vs validation:
loss curve
(optional) average accuracy across heads OR per-rank accuracy curves
Caption idea:

“Training performance curves showing convergence and model checkpoint selection by validation loss.”
Figure 11 — Performance by taxonomic rank
What to plot:

Bar chart of:

Accuracy and Macro-F1 across ranks

(Kingdom should be high; Species lower.)
Why it’s publishable:

This is one of the most important summary results.
Caption idea:

“Model accuracy and macro-F1 across taxonomic ranks on the held-out test set.”
Figure 12 — Confusion matrix at Genus/Species (top N classes)
What to plot:

Confusion matrix for the top 20 most frequent species (or genus) classes.
Why it’s publishable:

Shows real failure modes and overlaps between closely related taxa.
Caption idea:

“Confusion matrix for the most frequent classes at the genus/species level, 
highlighting common misclassification patterns.”

D) Inference (predict.py)
DeepTaxon supports high-throughput taxonomic inference directly from raw sequencing inputs (FASTQ, FASTA, or QIIME2-style manifests) using a batched, streaming prediction engine implemented in predict.py. This module is designed to scale to large read collections while producing per-read multi-rank taxonomy calls with interpretable confidence values.
Input Modes and Streaming Execution
predict.py supports three input modalities:
FASTQ (optionally gzipped): per-read inference with read identifiers preserved
FASTA (optionally gzipped): per-read inference, with optional mapping of sequence IDs to sample IDs via a tabular mapping file
Manifest (QIIME2-style): sample-aware inference where each row provides sample identifiers and absolute file paths (optionally filtering to forward reads)
Reads are processed in fixed-size batches, enabling constant-memory streaming over arbitrarily large datasets. Each batch is vectorized on-the-fly into the same k-mer feature space used during model training, ensuring strict feature compatibility between training and inference.
Deterministic Feature Reproduction at Inference Time
Inference-time vectorization reproduces preprocessing exactly:
Sequences are uppercased (U→T)
Non-ACGT characters are converted to N
Reads are truncated/padded to the fixed seq_len
k-mer count vectors are computed using the frozen vocabulary (vocab_index.json)
This prevents feature drift and guarantees that deployment-time predictions remain consistent with training-time representations.
Multi-Rank Prediction Outputs
The trained multi-output neural network is loaded once and applied to each batch to produce, for every read:
A predicted label at each rank (Kingdom → Species)
A per-rank confidence score derived from the softmax probability assigned to the chosen label
Predictions are written incrementally to CSV with schema:
sample-id, read-id
one column per rank label
one confidence column per rank label (<rank>_conf)
This per-read format enables downstream aggregation into abundance summaries, rank-wise distributions, and sample-level profiling.
Hierarchy-Constrained Decoding
A distinguishing feature of DeepTaxon inference is optional hierarchy-constrained decoding, enabled when children_maps.json is available from preprocessing.
Constraint Map Source
children_maps.json encodes observed parent→child relationships in the curated training corpus using integer class IDs. For adjacent ranks, it defines valid transitions such as:
Kingdom ID → allowed Phylum IDs
Phylum ID → allowed Class IDs
…
Genus ID → allowed Species IDs
Decoding Strategy
DeepTaxon produces two parallel outputs:
Unconstrained decoding: independent per-rank argmax (standard multi-head classification)
Constrained decoding: sequential decoding that restricts each rank’s candidate labels to those permitted by the predicted parent rank
For constrained decoding, the algorithm:
Selects the argmax at the first rank
At each subsequent rank, restricts candidate classes to the allowed child IDs under the previously selected parent
Selects the best class within the allowed set
This approach prevents biologically invalid lineages (e.g., a species predicted under a genus that was not observed as its parent in the training taxonomy), improving interpretability and enforcing taxonomic coherence.
Confidence Interpretation
For each constrained selection, DeepTaxon retains the raw softmax probability for the chosen class as the primary confidence value, preserving comparability with unconstrained predictions.
Additionally, the decoding logic computes a conditional probability among the allowed child classes (i.e., probability mass normalized over allowed children), which can be used for more hierarchy-aware confidence interpretation when desired.
Fail-Safe Behavior
If constrained decoding cannot proceed due to missing admissible children for a given parent prediction, DeepTaxon stops the constrained lineage to avoid emitting invalid transitions. For output completeness, remaining ranks are filled using unconstrained argmax predictions (ensuring fixed-column outputs for downstream tools).
 

fast, scalable prediction on large FASTQ inputs, while keeping results interpretable and lineage-consistent.
📌 Publishable figures for predict.py
Figure 13 — Inference pipeline diagram
What to show:

FASTQ/FASTA → batching → k-mer vectors → model predict → hierarchy decode → CSV output
Caption idea:

“Streaming per-read inference workflow with optional hierarchy-constrained decoding.”
Figure 14 — Confidence distribution per taxonomic rank
What to plot:

Histogram/density plot of confidence scores across ranks

Compare:
Kingdom confidence distribution
Species confidence distribution
Caption idea:

“Distribution of prediction confidence by taxonomic rank during inference.”
Figure 15 — Hierarchy constraint impact
What to plot:

Compare constrained vs unconstrained:
% invalid lineages prevented
performance difference (if ground truth exists)
or lineage-consistency score
Caption idea:

“Effect of hierarchy constraints on lineage consistency during decoding.”
Outputs (What gets generated)
After load.py
Combined CSV containing:
sequence
taxonomy string
rank columns
QC flags
source label
optional augmented sequences
After preprocess.py
X_train.npy, X_val.npy, X_test.npy
y_train_*.npy, y_val_*.npy, y_test_*.npy
label_encoder_*.pkl
vocab_index.json
taxonomy_config.json
children_maps.json
After train.py
trained model checkpoint saved to configured path
eval.json containing rank-level metrics + per-class classification reports
After predict.py
streaming predictions CSV:
sample-id, read-id
predicted label per rank
confidence per rank

E) Statistical Summarization (stat.py)
DeepTaxon includes a dedicated statistics module (stat.py) that converts per-read prediction outputs into rank-wise abundance summaries and confidence-quality diagnostics suitable for reporting, monitoring, and downstream visualization. This component is intentionally model-agnostic: it operates directly on the prediction CSVs produced by predict.py (either unconstrained or hierarchy-constrained outputs).
Input Assumptions and Auto-Detection of Taxonomic Levels
stat.py expects a tabular prediction file containing:
One label column per taxonomic rank (e.g., kingdom, phylum, …, species)
Optional paired confidence columns (e.g., species_conf)
Rather than requiring a fixed schema, the script automatically detects which ranks are present and computes statistics only for available columns, enabling compatibility across partial-rank outputs and experimental configurations.
Missingness and Label Integrity
For each detected rank, DeepTaxon computes basic integrity metrics:
Total number of reads analyzed
Number and percent of blank/empty labels
Number and percent of non-blank labels
Number of unique predicted labels (excluding blanks)
Blankness is determined robustly across common representations ("", nan, none, null, and true missing values), ensuring that reporting remains stable across upstream CSV generation differences.
Rank-Wise Label Abundance Tables
For each taxonomic rank, stat.py generates full label frequency tables:
Count of reads assigned to each label
Percent of total reads per label (relative to all reads, not just non-blank)
Additionally, the script writes a Top-K table (configurable; default 50) to support quick inspection of dominant taxa and facilitate plotting without loading full distributions.
Outputs produced per rank include:
<prefix>.<rank>.label_frequencies.csv
<prefix>.<rank>.topK.csv
Confidence Distribution Characterization
When confidence columns are present, stat.py performs rank-specific confidence profiling, computing:
Count of valid confidence values and number missing
Mean, standard deviation, min, max
Percentiles (P10, P25, P50, P75, P90)
To support operational monitoring and threshold calibration, the script also generates a fixed-bin confidence histogram over [0, 1] (0.05 bin width). This allows rapid identification of:
Overconfident or underconfident model behavior
Distribution shifts across datasets
Candidate confidence thresholds for filtering or “high-confidence only” reporting
Outputs produced per rank (if confidence is present) include:
<prefix>.<rank>.confidence_histogram.csv
Summary Export
All rank-wise metrics are consolidated into a single summary table:
<prefix>.summary.csv
This table provides a compact view of label diversity, missingness, and confidence characteristics across ranks, supporting both automated QA pipelines and human-readable reporting.
  
F) AMR Annotation (amr.py)
DeepTaxon includes an antimicrobial resistance (AMR) annotation module (amr.py) that integrates organism-level AMR context into per-read or per-sample taxonomic outputs. Rather than inferring resistance directly from marker sequences, this module performs a knowledge-driven join between DeepTaxon’s predicted taxa and one or more external AMR reference tables.
Taxon Normalization and Species Keying
To enable robust matching across heterogeneous sources, both prediction outputs and AMR tables undergo normalization to a shared species key:
DeepTaxon species labels such as s__Escherichia_coli are converted to escherichia coli
AMR taxon strings are normalized to lower case, underscores removed, and truncated to the canonical binomial form (genus + species)
This normalization reduces mismatches due to formatting variation and provides a stable join key (species_norm) for downstream integration.
Aggregation Across Multiple AMR Sources
amr.py supports ingesting multiple AMR CSVs and consolidates them into a single species-indexed AMR map. For each species, the script aggregates unique values across configurable “risk columns” such as:
Drug class
AMR gene
Antibiotics
Resistance mechanism
Aggregated values are stored as semicolon-delimited sets, yielding a compact, human-readable annotation that preserves breadth across sources.
AMR-Linked Flagging Logic
After joining DeepTaxon predictions with the species-indexed AMR map, the pipeline assigns an AMR linkage flag:
If any AMR risk information exists for the species → AMR_any = True
Optionally, the final amr_flagged status can incorporate a prediction confidence threshold if a score column is provided (e.g., only flag AMR links for high-confidence species calls)
This produces an integrated output table containing the original predictions plus AMR annotations and an explicit amr_flagged indicator. The module can optionally output only flagged rows for streamlined reporting.

G) AMR Analysis  (amr_stat.py)
To support interpretability and downstream reporting, DeepTaxon includes amr_stat.py, which computes per-sample AMR summaries, presence matrices, and diversity-like metrics from the merged taxonomy+AMR output generated by amr.py.
Flexible Input and Robust Flag Handling
The statistics module is config-driven and requires only:
Sample identifier column
Species column
A boolean AMR flag column (default amr_flagged)
If a flag column is missing, the script can infer AMR linkage from the presence of any non-empty AMR-risk annotations, ensuring robustness across input variants.
Abundance-Aware or Count-Based Summaries
If an abundance column is provided, amr_stat.py uses it as a weight to compute abundance-aware metrics. Otherwise, it defaults to equal weight per row, enabling operation on per-read outputs without explicit abundance estimates.
Core Per-Sample Metrics
For each sample, the pipeline computes:
Total distinct taxa detected (taxa_detected)
Distinct AMR-linked taxa (amr_linked_taxa)
Total AMR hits (row-level count; may exceed taxa)
Number of unique AMR genes observed
Number of unique drug classes observed
Fraction of total abundance attributable to AMR-linked taxa (amr_abundance_fraction)
Shannon diversity index over AMR genes (abundance-weighted), providing a compact measure of AMR gene diversity within a sample
Presence and Weighted Contribution Matrices
To support cohort-level comparisons and visualization, the script produces wide-format matrices:
Binary presence matrix: sample × AMR gene
Binary presence matrix: sample × drug class
Abundance-weighted matrix: sample × drug class
These tables are suited for heatmaps, clustering, downstream statistical models, and surveillance dashboards.
Detailed AMR Taxa Tables
Finally, amr_stat.py exports a detailed table of AMR-flagged taxa per sample with associated risk annotations (genes, drug classes, mechanisms), enabling drill-down reporting and auditability.

H) Reporting and Visualization (collect_results.py / make_figures.py)
DeepTaxon includes a results-collection and visualization module (implemented here as make_figures.py, referred to in the workflow as collect_results.py) that converts pipeline outputs into publication-ready figures and a single consolidated results summary for reporting and manuscript integration. The script is designed to be robust to partial inputs: when statistics files are unavailable, it recomputes key distributions directly from prediction tables.
Inputs and Robust Fallback Behavior
The script accepts three optional inputs:
Predictions CSV (per-read taxonomy calls and confidence columns)
Stats prefix produced by stat.py (rank-wise frequency tables + confidence histograms + summary CSV)
AMR-joined CSV produced by amr.py (taxonomy calls enriched with AMR annotations and AMR flags)
If statistics files are missing, the script falls back to computing top-label distributions and confidence histograms directly from the predictions table, ensuring that figures remain reproducible even when intermediate stats artifacts are not present.
Figure Generation: Confidence and Taxonomic Composition
For each taxonomic rank (kingdom → species), the module generates:
Confidence histograms (0–1 binned in fixed increments), either loaded from stat.py outputs or computed on-demand
Top-K label bar charts summarizing dominant taxa at each rank
Figures are rendered using matplotlib with one chart per figure and saved as PNGs to a dedicated output directory. This enables consistent inclusion in manuscripts, slide decks, and dashboards.
AMR Sensitivity Analyses and Interpretability Figures
When AMR-annotated outputs are provided, the script produces AMR-centric visualizations that support threshold selection and interpretability:
AMR positivity vs. confidence threshold:
read-level positivity (% reads flagged as AMR-linked at confidence ≥ t)
sample-level positivity (% samples with ≥1 AMR-linked read at confidence ≥ t)
Drug class summaries:
top drug classes among AMR-linked calls
species × drug-class heatmap (restricted to top categories for readability)
These analyses help quantify how stricter confidence thresholds trade sensitivity for precision-like filtering in downstream AMR reporting.
Sample-Level Summary Table
The script optionally generates a per-sample summary CSV that combines:
AMR yield statistics (flagged read counts and percent flagged)
drug classes present per sample
basic diversity metrics from predicted species composition (e.g., Shannon index)
a “top species” string for rapid interpretability
This output is useful for cohort comparisons and downstream clinical/research summaries.
Manuscript-Ready Results Summary
To support direct manuscript writing, the script compiles a single structured results summary in:
results_summary.json (machine-readable)
results_summary.txt (human-readable)
The summary includes key headline numbers such as:
total reads and samples processed (when available)
species-level confidence distribution stats (mean, median, P90, min/max)
“offload” table: percent of reads above confidence thresholds (useful for describing automated vs manual review regimes)
AMR yield tables across thresholds (reads and samples)
top predicted species and top AMR drug classes
optionally, model evaluation metrics from eval.json produced by training
This makes it easy to lift results directly into a white paper without manually recomputing or reformatting statistics.
 
List of Figures
Figure 1.
DeepTaxon end-to-end workflow.

Schematic overview of the DeepTaxon pipeline from QIIME2 reference ingestion and model training through per-read taxonomy inference, AMR annotation, statistical summarization, and publication-ready reporting.
Taxonomy Prediction Quality and Composition
Figure 2.
Per-rank confidence distributions for taxonomic predictions.

Histograms of softmax confidence scores for kingdom, phylum, class, order, family, genus, and species predictions, illustrating prediction certainty across taxonomic ranks.
Figure 3.
Top predicted taxa at each taxonomic rank.

Bar charts showing the most frequently predicted labels (top-K) at each rank, summarizing dominant taxonomic composition across all reads.
AMR Sensitivity and Yield Analysis
Figure 4.
AMR positivity versus species-level confidence threshold (read-level).

Percentage of reads flagged as AMR-linked as a function of increasing species-level confidence thresholds, illustrating sensitivity–stringency tradeoffs.
Figure 5.
AMR positivity versus species-level confidence threshold (sample-level).

Percentage of samples containing at least one AMR-linked read as a function of species-level confidence thresholds.
AMR Composition and Interpretability
Figure 6.
Species × drug-class AMR heatmap.

Heatmap of AMR-linked read counts for the most frequently detected species and drug classes, filtered by a minimum species-confidence threshold.
Figure 7.
Top AMR drug classes across all samples.

Bar chart summarizing the most common drug classes associated with AMR-linked predictions above the specified confidence threshold.
Sample-Level AMR Burden and Diversity
Figure 8.
Distribution of per-sample AMR positivity.

Histogram of the percentage of reads flagged as AMR-linked within each sample, illustrating between-sample variability.
Figure 9.
Per-sample AMR drug-class presence matrix.

Binary heatmap indicating the presence or absence of major AMR drug classes across the top samples.
Taxonomic Composition Across Samples
Figure 10.
Per-sample species composition.

Stacked bar chart showing the relative abundance of dominant species across the top samples by read count.
Supplementary Figures (Optional)
Figure S1.
Species-level confidence offload curves.

Percentage of reads retained for automated reporting at varying species-confidence thresholds.
Figure S2.
Rank-wise taxonomy completeness and missingness.

Proportion of blank or unresolved labels at each taxonomic rank, highlighting depth-dependent resolution limits.
