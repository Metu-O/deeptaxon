
import os
import subprocess
import pandas as pd

# === Paths ===
manifest_path = "/data/metu/FeatureSelectionTensorFlow/ProcessedData/metu/FeatureSelectionTensorFlow/Data/Raw_reads/manifest.tsv"
silva_classifier = "/data/metu/FeatureSelectionTensorFlow/ProcessedData/metu/FeatureSelectionTensorFlow/Data/silva-138-99-nb-classifier.qza"
output_dir = "/data/metu/FeatureSelectionTensorFlow/ProcessedData/metu/FeatureSelectionTensorFlow/Data/cleaned_output"
os.makedirs(output_dir, exist_ok=True)

exclude_taxa = [
    "f__Mitochondria", "g__Mitochondria",
    "o__Chloroplast", "f__Chloroplast", "g__Chloroplast",
    "d__Eukaryota",
    "Unassigned"
]

# === Step 1: Import FASTQ (single-end) ===
subprocess.run([
    "qiime", "tools", "import",
    "--type", "SampleData[SequencesWithQuality]",
    "--input-path", manifest_path,
    "--output-path", f"{output_dir}/demux.qza",
    "--input-format", "SingleEndFastqManifestPhred33V2"
], check=True)

# === Step 2: Dereplicate (safe: retains sample mapping for demuxed input) ===
subprocess.run([
    "qiime", "vsearch", "dereplicate-sequences",
    "--i-sequences", f"{output_dir}/demux.qza",
    "--o-dereplicated-sequences", f"{output_dir}/rep-seqs.qza",
    "--o-dereplicated-table", f"{output_dir}/table.qza"
], check=True)


# === Step 3: Taxonomy classification ===
subprocess.run([
    "qiime", "feature-classifier", "classify-sklearn",
    "--i-classifier", silva_classifier,
    "--i-reads", f"{output_dir}/rep-seqs.qza",
    "--o-classification", f"{output_dir}/taxonomy.qza"
], check=True)

# === Step 4: Export taxonomy and count exclusions ===
subprocess.run([
    "qiime", "tools", "export",
    "--input-path", f"{output_dir}/taxonomy.qza",
    "--output-path", f"{output_dir}/taxonomy"
], check=True)

# === Count how many features match each exclusion term ===
taxonomy_path = os.path.join(output_dir, "taxonomy", "taxonomy.tsv")
df = pd.read_csv(taxonomy_path, sep='\t')

print("\n🧪 Summary of Taxonomic Assignments to be Excluded:")
excluded_counts = {}
for keyword in exclude_taxa:
    count = df['Taxon'].str.contains(keyword, case=False, na=False).sum()
    excluded_counts[keyword.lower()] = count

for key, val in excluded_counts.items():
    print(f"  {key.ljust(15)} → {val} features")

# === Step 5: Filter out non-microbial reads ===
subprocess.run([
    "qiime", "taxa", "filter-table",
    "--i-table", f"{output_dir}/table.qza",
    "--i-taxonomy", f"{output_dir}/taxonomy.qza",
    "--p-exclude", ",".join(set(exclude_taxa)),
    "--o-filtered-table", f"{output_dir}/table-filtered.qza"
], check=True)

subprocess.run([
    "qiime", "taxa", "filter-seqs",
    "--i-sequences", f"{output_dir}/rep-seqs.qza",
    "--i-taxonomy", f"{output_dir}/taxonomy.qza",
    "--p-exclude", ",".join(set(exclude_taxa)),
    "--o-filtered-sequences", f"{output_dir}/rep-seqs-filtered.qza"
], check=True)

# === Step 6: Export filtered sequences ===
subprocess.run([
    "qiime", "tools", "export",
    "--input-path", f"{output_dir}/rep-seqs-filtered.qza",
    "--output-path", f"{output_dir}/exported_filtered"
], check=True)

print("\n✅ Filtering complete. Filtered sequences saved to exported_filtered.")

# === Step 7: Export filtered feature table to get sequence-to-sample mapping ===
subprocess.run([
  "qiime", "tools", "export",
  "--input-path", f"{output_dir}/table-filtered.qza",
  "--output-path", f"{output_dir}/exported_table"
], check=True)

# Convert BIOM table to TSV
biom_path = f"{output_dir}/exported_table/feature-table.biom"
tsv_path = f"{output_dir}/exported_table/feature-table.tsv"
subprocess.run([
  "biom", "convert",
  "-i", biom_path,
  "-o", tsv_path,
  "--to-tsv"
], check=True)

# === Step 8: Parse TSV into mapping DataFrame ===
map_df = pd.read_csv(tsv_path, sep='\t', skiprows=1)
map_df = map_df.set_index('#OTU ID')

# Melt the table so each row is a (sequence_id, sample_id, count)
melted = map_df.reset_index().melt(id_vars="#OTU ID", var_name="sample_id", value_name="count")
melted = melted[melted["count"] > 0] # remove 0s

# Save mapping file: sequence_id to sample_id
mapping_output = os.path.join(output_dir, "mapping.tsv")
melted[["#OTU ID", "sample_id"]].to_csv(mapping_output, sep='\t', index=False)

print(f"\n✅ Sample mapping file saved to: {mapping_output}")
