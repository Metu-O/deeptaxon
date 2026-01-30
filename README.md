# DeepTaxon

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

## Workflow Overview

The DeepTaxon pipeline is organized as a set of 
modular, configuration-driven scripts 
that support reproducible training, inference, 
statistical summarization, and AMR integration.

## Core Pipeline Scripts

1. load.py

    Exports reference sequences and taxonomy from QIIME2 artifacts 
    and creates a single training dataset.

2. preprocess.py

    Converts nucleotide sequences into fixed-length k-mer feature vectors, 
    builds label encoders for each taxonomic rank, and constructs 
    hierarchical parent–child constraints used during constrained decoding.

3. train.py

    Trains a hierarchical, multi-output neural network 
    that shares learned features across levels, and evaluates 
    performace at each level 
    using evaluation metrics including accuracy and macro-F1 scores.

4. predict.py

    Performs high-throughput, streaming inference on FASTA, FASTQ, or manifest inputs, 
    producing per-read taxonomy annotation with confidence scores.

5. stat.py

    Performs statistical summarization including rank-wise label 
    frequency tables and confidence histograms.

### AMR Integration and Analysis

6. amr.py

    Predicts species for samples 
    and joins them to one or more external 
    AMR reference tables. It flags AMR-linked predictions.

7. amr_stat.py

    Converts merged taxonomy–AMR outputs into per-sample AMR burden summaries, 
    AMR gene and drug-class presence matrices, abundance-weighted contribution tables, 
    and diversity metrics for downstream analysis.

### Results Aggregation and Visualization

8. collect_results.py

    Generates publication-ready figures and a manuscript-ready results summary 
    by consolidating taxonomy predictions, 
    rank-wise statistics, and AMR annotations.

### Auxiliary Utilities

9. predict_one.py

    Provides rapid, single-sequence (or small FASTA batch) 
    inference using the trained DeepTaxon model, 
    reporting both unconstrained per-rank predictions 
    and hierarchy-constrained lineage decoding.

## End-to-End Pipeline Flow

### Input

QIIME2 .qza artifacts containing reference sequences and taxonomic annotations.

### Reference Preparation

Export and normalize reference data to construct a clean, hierarchical training dataset (load.py).

### Feature Engineering

Transform sequences into k-mer vectors and build hierarchical encoders and constraints (preprocess.py).

### Model Training

Train a shared-representation, multi-head neural network across all taxonomic ranks (train.py).

### Inference

Generate per-read taxonomy predictions with confidence scores and optional hierarchy-aware decoding (predict.py).

### Statistical Summarization

Produce rank-wise frequency tables and confidence diagnostics for quality control (stat.py).

### AMR Annotation and Analysis

Link species-level predictions to AMR reference data and compute per-sample resistance summaries (amr.py, amr_stat.py).

### Reporting and Visualization

Generate figures and manuscript-ready summaries for publication and downstream interpretation (collect_results.py).

<p align="center">
<img src="figures/end_to_end_pipeline_flow.png" alt="Load.py workflow" width="780">
</p>
<div align="center">Figure X — Schematic overview of the DeepTaxon pipeline from QIIME2 reference ingestion and model training through per-read taxonomy inference, AMR annotation, statistical summarization, and publication-ready reporting.</div>

## Methods:

## 1. Reference Preparation (load.py)

DeepTaxon starts by loading and cleaning reference data from multiple sources
(e.g. SILVA and greengenes). 

<p align="center">
<img src="figures/qiime_taxonomy_pipeline.png" alt="Load.py workflow" width="780">
</p>
<div align="center">Figure X — Dataset flow diagram (QIIME2 → cleaned combined CSV)</div>

### Reference Data Export and Harmonization

Reference Sequences and taxonomy data are matched using shared IDS and only entries
with valida matchers are kept. All sequences are standardized to use upper case DNA letters 
to ensure consistent feature generation downstream. 

### Canonicalization of Taxonomic Labels

To avoid small formatting differences causing duplicate or inconsistent labels, 
DeepTaxon standardizes all taxonomic names before filtering. For example,  K__, k__, D__, d__→ K__.

### Early Exclusion of Non-Target and Contaminant Taxa

DeepTaxon removes non-bacterial (e.g., Eukaryota) and contaminant
sequences (e.g. chloroplast, mitochondria) early in the pipeline to keep training
data focused on the intended biological scope and prevent noise from influencing the model. 

### Detection and Removal of Unresolved Species Labels

Labels that use placeholders (e.g., sp, sp2, spXXXX, ncultured, unclassified, metagenome) 
are excluded to ensure the models learns from clearly defined species
instead of ambigous database entries.  

### Hierarchical Completeness and Rank Integrity

Each entry is checked for completeness across all ranks
(kingdom → phylum → class → order → family → genus → species).
Instead of excluding reads with missing levels, DeepTaxon tracks which ranks are 
usable for each entry. This allows the same dataset to support:
Species-level training (strict completeness required)
Genus-level or higher-rank analyses (partial completeness allowed)

### Minimum Support Thresholds for Species-Level Learning

DeepTaxon applies a minimum sample threshold at speciecs level. 
Only species with at least N reference sequences (default: 10) are used for species-level training.

### Dataset Augmentation (Optional)

To improve model robustness to sequencing noise and strand orientation, 
load.py supports optional sequence augmentation:

- Random base mutation (simulating sequencing noise)

    Example (ACTGACCTGA → ACTGtCCTGA). 
    The mutation rate is configurable (e.g., 1 base per 100).

- Reverse-complement generation (handling strand orientation)

    Example (ACTG → CAGT)
    Both versions represent the same DNA, just read in opposite directions.

- Explicit tagging of augmented sequences
Augmented sequences keep the same taxonomy label as the original but are clearly marked so their origin is known.

    Example:
    sequence_id: 12345 
    taxonomy:    k__bacteria; p__firmicutes; ... 
    variant:     original | mutated | reverse_complement 
    This makes it possible to evaluate whether augmentation improves model performance and to compare different augmentation strategies.

- Unified Training Dataset Output

    After cleaning, filtering, and optional augmentation, 
    all reference datasets are combined into a single, unified CSV containing:

    Nucleotide sequence
    Standardized hierarchical taxonomy labels
    Rank-specific usability flags
    Dataset provenance metadata

    This combined dataset serves as the only input to downstream preprocessing, 
    model training, and evaluation.


## 2. Feature Engineering (preprocess.py)

After dataset assembly in load.py, 
DeepTaxon converts raw nucleotide sequences 
and taxonomy labels into numbers (0s and 1s) that the model can understand. 

### Sequence Standardization and Length Normalization
Each sequence is:
- Converted to uppercase nucleotides
- Sanitized such that any non-ACGT character is replaced with N
- Truncated to a fixed maximum length (seq_len)
- Right-padded with N to guarantee constant length across all samples


### Taxonomy Parsing and Rank Alignment

Taxonomic labels are stored as semicolon-delimited ranks:
Kingdom → Phylum → Class → Order → Family → Genus → Species
Each rank is retained as a separate column for downstream multi-output learning. 

Original label:
K__bacteria; P__firmicutes; C__bacilli; O__bacillales; F__bacillaceae; G__bacillus; S   __subtilis

Becomes:
Kingdom: bacteria
Phylum:  firmicutes
Class:   bacilli
Order:   bacillales
Family:  bacillaceae
Genus:   bacillus
Species: subtilis

### Training-Set Quality Enforcement via Export Flags

During data loading, DeepTaxon already marked which entries are safe to use at each rank
(for example: usable_species, usable_genus).
In preprocess.py, those flags are actively enforced:
Species training uses only entries marked usable_species
Genus training uses only entries marked usable_genus

### K-mer Feature Representation

DeepTaxon turns DNA sequences into numbers by counting short DNA patterns, called k-mers.

Example (k = 3):
Sequence: ACTGAC 3-mers:   ACT, CTG, TGA, GAC

Each sequence is converted into a fixed-length vector where:
Each position corresponds to one specific k-mer
The value is how many times that k-mer appears in the sequence

Example :
k-mers:   ACT  CTG  TGA  GAC 
Counts:    1    1    1    1 
So:
ACTGAC → [1, 1, 1, 1, ...]

The final k-mer matrix is split into training, validation, and test sets. 


### Stratified Train/Validation/Test Splitting

To preserve class distributions for the chosen training target level 
(typically species or genus), the dataset is split into train/validation/test 
subsets using stratified sampling on the configured target column. 
This ensures that rare taxa are not disproportionately excluded 
from evaluation splits and that reported metrics reflect representative label distributions.

A stratified split might give:
70 → training
15 → validation
15 → test 
A rare species with 10 samples might become:
7 → training
2 → validation
1 → test 
So every split still “sees” that species.


### Multi-Rank Label Encoding

DeepTaxon also converts every taxonomic label into a number:

Example :
bacillus      → 0 
escherichia   → 1 
staphylococcus → 2 

This is done independently for every rank and saved in y_<dataset_split>_<rank>.npy. 
Each file contains only numbers, not strings.

The label-to-number mappings are saved to label_encoder_<rank>.pkl to ensure
Predictions can be decoded back into names and 
Training and inference always use the same label IDs

A machine-readable config file (taxonomy_config.json) is also generated to record
k-mer size, sequence length, number of classes at each rank

### Data for Constrained Training

Parent–child constraint maps are constructed from training data and used during inference to prevent biologically invalid taxonomic predictions.

From the training data, DeepTaxon might learn:
Genus: bacillus→ Species allowed: subtilis, cereus, licheniformis 

All of these parent → child relationships are stored in:
children_maps.json

At inference time:
The model predicts a higher rank (e.g., genus)
That prediction restricts which species are allowed next
Invalid species are automatically excluded
So the model cannot output something like:

Genus: Bacillus 
Species: Escherichia coli    

What to plot here:

Class imbalance across ranks
Bar chart of “number of classes” per rank:
Kingdom (few) → Species (many)
This will visually show why species-level prediction is harder.
Caption idea:
“Number of unique classes per taxonomic rank after preprocessing.”

## 3. Model Training  (train.py)

DeepTaxon trains a single neural network to 
predict taxonomic labels across multiple ranks at once. 
It uses the files the preprocessed k-mer feature matrices 
(X_train/val/test) and rank-wise encoded labels produced by preprocess.py.

### Multi-Output Architecture

One "brain" learns general patterns from k-mers. From this shared representation, DeepTaxon branches into multiple softmax output heads,  one per taxonomic rank (Kingdom through Species). This design enables the network to learn reusable features that generalize across ranks, while still optimizing rank-specific discrimination.

Figure 9 — Model architecture diagram
What to show:

A clear architecture schematic:

k-mer vector input → shared dense layers → 7 output heads (one per rank)
Caption idea:

“Multi-output neural network architecture for simultaneous prediction across taxonomic ranks.”


### Training Objective and Optimization

Training uses standard cross-entropy loss per rank with the Adam optimizer, while dropout and batch normalization reduce overfitting and improve generalization.

### Model Selection and Checkpointing

The model checkpoint with the lowest validation loss is saved and reused for downstream inference and evaluation.


Figure 10 — Training curves
What to plot:

Training vs validation:
loss curve
(optional) average accuracy across heads OR per-rank accuracy curves
Caption idea:

“Training performance curves showing convergence and model checkpoint selection by validation loss.”

### Rank-Wise Evaluation and Metrics Export

The final model is evaluated per taxonomic rank on a held-out test set, and accuracy and F1-based metrics are exported in a structured JSON format for reproducible reporting.

Figure 11 — Performance by taxonomic rank
What to plot:

Bar chart of:

Accuracy and Macro-F1 across ranks

(Kingdom should be high; Species lower.)

“Model accuracy and macro-F1 across taxonomic ranks on the held-out test set.”
Figure 12 — Confusion matrix at Genus/Species (top N classes)
What to plot:

Confusion matrix for the top 20 most frequent species (or genus) classes.
Why it’s publishable:

Shows real failure modes and overlaps between closely related taxa.
Caption idea:

“Confusion matrix for the most frequent classes at the genus/species level, 
highlighting common misclassification patterns.”

## 4. Inference (predict.py)

The prediction step:
- accepts common input formats (FASTQ, FASTA, or QIIME2-style manifests)
- processes reads in batches so large datasets can be handled efficiently
- produces taxonomic predictions for each read across multiple ranks

<p align="center">
<img src="figures/Inference_Pipeline.png" alt="predict.py workflow" width="780">
</p>
<div align="center">Figure X — Inference flow diagram</div>

### Deterministic Feature Reproduction at Inference Time

During prediction, DeepTaxon processes sequences in the 
same way it did during training. 
- Sequences are uppercased 
- Non-ACGT characters are converted to N
- Reads are truncated/padded to the fixed seq_len
- k-mer count vectors are computed using the frozen vocabulary (vocab_index.json)

### Multi-Rank Prediction Outputs
For each read, DeepTaxon predicts:
- One taxonomy label at each rank (Kingdom → Species)
- One  confidence score per rank derived from the softmax probability assigned to the chosen label

Predictions are written incrementally to CSV with schema:
sample-id, read-id
one column per rank label
one confidence column per rank label (<rank>_conf)

<p align="center">
<img src="figures/conf_hist_kingdom.png" alt="kingdom histogram" width="300">
</p>
<p align="center">
<img src="figures/conf_hist_phylum.png" alt="phylum histogram" width="300">
</p>
<p align="center">
<img src="figures/conf_hist_class.png" alt="class histogram" width="300">
</p>
<p align="center">
<img src="figures/conf_hist_order.png" alt="order histogram" width="300">
</p>
<p align="center">
<img src="figures/conf_hist_family.png" alt="family histogram" width="300">
</p>
<p align="center">
<img src="figures/conf_hist_genus.png" alt="genus histogram" width="300">
</p>
<p align="center">
<img src="figures/conf_hist_species.png" alt="species histogram" width="300">
</p>
<div align="center">Figure X — Histograms of softmax confidence scores for kingdom, phylum, class, order, family, genus, and species predictions, illustrating prediction certainty across taxonomic ranks</div>


### Hierarchy-Constrained Decoding

DeepTaxon can optionally force predictions to follow real biological rules. 
Instead of predicting each rank completely independently, it can make sure:
- a species belongs to the predicted genus
- a genus belongs to the predicted family
- and so on

### Ouput
DeepTaxon produces two parallel outputs:
1. Unconstrained decoding (default ML behavior)
- Each rank is predicted independently
- The model simply picks the most likely label at each rank
- This is fast, but can produce biologically invalid combinations.
2. Constrained decoding (DeepTaxon’s special option)
- Predict the top rank (e.g., Kingdom)
- Move to the next rank (e.g., Phylum)
- Only allow phyla that belong to the predicted kingdom
- Pick the best option from that allowed set
-Repeat down the hierarchy until species

### Confidence Interpretation
DeepTaxon reports interpretable confidence scores for each prediction, with optional hierarchy-aware normalization when constrained decoding is used.

- Confidence in unconstrained predictions
The confidence is simply the probability the model assigned to the chosen label

Example:
Genus: Bacillus Confidence: 0.78 
This means the model thinks Bacillus is the most likely genus, with 78% confidence.

- Confidence in constrained predictions
When hierarchy constraints are applied:
DeepTaxon still keeps the original model probability
This allows direct comparison with unconstrained results
So you’re never “losing” information.
Optional hierarchy-aware confidence (advanced but intuitive)
DeepTaxon can also compute a second, optional confidence:
Confidence relative to only the biologically allowed options.

Example:
10 possible species total
Only 3 are allowed under the predicted genus
The model chooses one of those 3
This conditional confidence answers:
“How confident is the model among the species that actually make sense here?”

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

## 5. Statistical Summarization (stat.py)

After predict.py generates a CSV of per-read predictions, stat.py:
- counts what the model predicted (like “how many reads were Firmicutes?”)
- summarizes results by rank (kingdom, phylum, genus, species, etc.)
- checks confidence patterns (like “are most predictions low-confidence?”)

### Input Assumptions and Auto-Detection of Taxonomic Levels

stat.py expects a table containing:
- One label column per taxonomic rank (e.g., kingdom, phylum, …, species)
- Optional paired confidence columns (e.g., species_conf)

The script detects which ranks are present and computes statistics for available columns. 

### Missingness and Label Integrity

For each detected rank, DeepTaxon computes basic integrity metrics:
- Total number of reads analyzed
- Number and percent of blank/empty labels
- Number and percent of non-blank labels
- Number of unique predicted labels (excluding blanks)


### Rank-Wise Label Abundance Tables
For each taxonomic rank, stat.py generates full label frequency tables:
- Count of reads assigned to each label
- Percent of total reads per label (relative to all reads, not just non-blank)
- Additionally, the script writes a Top-K table (configurable; default 50) to view dominant taxa.

Outputs produced per rank include:
<prefix>.<rank>.label_frequencies.csv
<prefix>.<rank>.topK.csv

<p align="center">
<img src="figures/top2_kingdom_labels.png" alt="top2 kingdom" width="300">
</p>
<p align="center">
<img src="figures/top20_phylum_labels.png" alt="top20 phylum" width="300">
</p>
<p align="center">
<img src="figures/top20_class_labels.png" alt="top20 class" width="300">
</p>
<p align="center">
<img src="figures/top20_order_labels.png" alt="top20 order" width="300">
</p>
<p align="center">
<img src="figures/top20_family_labels.png" alt="top20 family" width="300">
</p>
<p align="center">
<img src="figures/top20_genus_labels.png" alt="top20 genus" width="300">
</p>
<p align="center">
<img src="figures/top20_species_labels.png" alt="top20 species" width="300">
</p>
<div align="center">Figure X — Bar charts showing the most frequently predicted labels (top-K) at each rank, summarizing dominant taxonomic composition across all reads.</div>

### Confidence Distribution 
DeepTaxon summarizes how confident the model is at each taxonomic rank.
For each rank, the pipeline reports:
- basic statistics (mean, standard deviation, minimum, maximum)
- key percentiles (10th, 25th, median, 75th, 90th)
- A fixed-bin confidence histogram (0.0–1.0, step size 0.05) is generated to show how predictions are distributed from low to high confidence.

### Summary Export
All rank-wise metrics are consolidated into a single summary table:
These summaries make it easy to:
- spot overconfident or underconfident model behavior
- detect confidence shifts between datasets or runs
- choose reasonable confidence thresholds for “high-confidence only” filtering
All rank-wise statistics are also combined into a single summary table (<prefix>.summary.csv).

## 6. AMR Annotation (amr.py)

DeepTaxon AMR detection:
- Takes DeepTaxon’s taxonomic predictions (per-read or per-sample)
- Looks up those organisms in external AMR reference tables
- Attaches any known resistance-related information to the results

### Taxon Normalization and Species Keying

Different data sources often write the same species name in slightly different ways.
This step standardizes those names so they can be matched reliably.

s__Escherichia_coli
Escherichia_coli
Escherichia coli
escherichia coli

So DeepTaxon normalizes everything (including the AMR reference tables) into one consistent format.

Example:
s__Escherichia_coli → escherichia coli

### Aggregation Across Multiple AMR Sources

AMR annotations from multiple reference sources are consolidated into a single species-level profile by aggregating unique resistance attributes across databases.

AMR data often comes from multiple databases, and each one may list:
different drugs
different resistance genes
different mechanisms
Rather than choosing just one source, DeepTaxon combines them.

Values are combined into semicolon-separated lists

Example: 
Species: escherichia coli 
Drug classes: beta-lactam; fluoroquinolone 
AMR genes: blaCTX-M; blaTEM 

### AMR-Linked Flagging Logic
Once taxonomy predictions are matched to AMR reference data, DeepTaxon decides which predictions should be marked as AMR-relevant.

This flag is stored as: AMR_any = True / False 

Optional confidence-aware flagging are used to only flag AMR links when the species prediction confidence is high enough.

Example:
Species: escherichia coli
Confidence: 0.92 → AMR_any = True

Species: escherichia coli
Confidence: 0.40 → AMR_any = False (if threshold = 0.8)

### Output 
The output table includes:
- the original taxonomic predictions
- normalized species names
- aggregated AMR annotations (if any)
- a clear boolean flag indicating AMR relevance
- Optionally, the module can output only the flagged rows, which is useful for reports.

## 7. AMR Analysis (amr_stat.py)

The AMR analysis step takes the output from amr.py (which already has taxonomy + AMR annotations combined) and turns it into sample-level AMR summaries that are easy to report and visualize.
It answers:
“Which samples contain AMR-linked organisms?”
“What AMR genes or drug classes show up in each sample?”
“How strong is the AMR signal in a sample (counts or abundance)?”

### Flexible Input and Robust Flag Handling

The statistics module is config-driven and requires:
- Sample identifier column
- Species column
- A boolean AMR flag column (default amr_flagged)


### Abundance-Aware or Count-Based Summaries

If an abundance column is provided, amr_stat.py uses it as a weight to compute abundance-aware metrics. Otherwise, it defaults to equal weight per row, enabling operation on per-read outputs without explicit abundance estimates.

### Core Per-Sample Metrics
For each sample, the pipeline computes:
- Total distinct taxa detected (taxa_detected)
- Distinct AMR-linked taxa (amr_linked_taxa)
- Total AMR hits (row-level count; may exceed taxa)
- Number of unique AMR genes observed
- Number of unique drug classes observed
- Fraction of total abundance attributable to AMR-linked taxa (amr_abundance_fraction)
- Shannon diversity index over AMR genes (abundance-weighted), providing a compact measure of AMR gene diversity within a sample

### Presence and Weighted Contribution Matrices
To support cohort-level comparisons and visualization, the script produces wide-format matrices:
Binary presence matrix: sample × AMR gene
Binary presence matrix: sample × drug class
Abundance-weighted matrix: sample × drug class
These tables are suited for heatmaps, clustering, downstream statistical models, and surveillance dashboards.

### Detailed AMR Taxa Tables
Finally, amr_stat.py exports a detailed table of AMR-flagged taxa per sample with associated risk annotations (genes, drug classes, mechanisms)

<p align="center">
<img src="figures/amr_yield_vs_threshold_reads.png" alt="top20 species" width="300">
</p>
<div align="center">Figure X — Percentage of reads flagged as AMR-linked as a function of increasing species-level confidence thresholds, illustrating sensitivity–stringency tradeoffs.</div>

<p align="center">
<img src="figures/amr_yield_vs_threshold_samples.png" alt="top20 species" width="300">
</p>
<div align="center">Figure X — Percentage of samples containing at least one AMR-linked read as a function of species-level confidence thresholds.</div>

<p align="center">
<img src="figures/amr_heatmap_species_x_drugclass_confge095.png" alt="top20 species" width="300">
</p>
<div align="center">Figure X — Heatmap of AMR-linked read counts for the most frequently detected species and drug classes, filtered by a minimum species-confidence threshold.</div>


## 8. Reporting and Visualization (collect_results.py / make_figures.py)

This module turns DeepTaxon’s raw outputs into publication-ready figures and a single consolidated results summary. It pulls together predictions, statistics, and AMR annotations (when available), and is designed to be robust

### Figures Generated and Their Data Sources
#### 1. Confidence Histograms (per taxonomic rank)

Shows how confident the model is at each taxonomic rank by plotting the distribution of prediction confidence scores from 0 to 1.
Source:
stat.py confidence histogram CSVs, or
recomputed directly from prediction CSV if stats files are missing

#### 2. Top-K Taxonomic Composition Bar Charts (per rank)

Displays the most abundant predicted taxa at each rank, highlighting dominant organisms in the dataset.
Source:
<prefix>.<rank>.topK.csv from stat.py, or
recomputed from prediction CSV as a fallback

#### 3. AMR Positivity vs. Confidence Threshold Curves

Illustrates how the fraction of AMR-linked reads or samples changes as the minimum prediction confidence threshold is increased.
Source:
AMR-annotated prediction table from amr.py

#### 4. AMR Drug Class Summary Plots

Summarizes which antimicrobial drug classes are most frequently associated with predicted AMR-linked organisms.
Source:
AMR-annotated outputs from amr.py

#### 5. Species × Drug-Class Heatmap (AMR)

Visualizes relationships between frequently detected species and associated AMR drug classes to support interpretability and pattern discovery.
Source:
AMR-annotated outputs from amr.py (restricted to top species and drug classes)

#### 6. Per-Sample Summary Table (CSV)
Provides a compact per-sample overview including AMR yield, drug classes present, basic diversity metrics, and top predicted species.
Source:
Combined predictions, AMR annotations, and optional diversity metrics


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

## Discussion



## References