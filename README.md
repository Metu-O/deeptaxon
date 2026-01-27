Sure, here's the revamped content for the README.md file:

DeepTaxon

DeepTaxon is a hierarchical deep learning taxonomy classifier for training a hierarchical multi-output neural network (Kingdom → Phylum → Class → ... → Species) and running inferences on raw sequence/FASTQ/FASTA inputs.

The workflow consists of four main scripts:
1. load.py - exports and cleans reference data, converts sequences to fixed-length k-mer vectors, builds label encoders, and creates a hierarchical constraint JSON file.
2. preprocess.py - loads the combined dataset from load.py, standardizes the sequences, extracts taxonomy labels, vectorizes the sequences using k-mers, splits the data into training, validation, and testing sets, and creates a vocabulary index and configuration metadata.
3. train.py - trains a shared MLP backbone with one output head per taxonomic rank, evaluates the model's performance on the test set, and saves the best model checkpoint based on validation loss.
4. predict.py - loads the trained model from train.py, converts raw sequencing reads into k-mer vectors in batches, predicts taxonomy labels for each read, decodes predictions using either hierarchy-constrained decoding or argmax decoding (as a fallback), and writes the output to a CSV file incrementally.

The README provides an overview of the pipeline: input sequences are processed by load.py and preprocess.py to produce training data that is fed into train.py to train the model, which can then be used for inference on new sequences with predict.py.

In total, the outputs of this workflow include trained models (model checkpoint), evaluation metrics from train.py, a hierarchical constraint JSON file, and input files for processing and predictions in predict.py.

Here are some placeholders for figures that could be included:

1. Figure 1 - Dataset flow diagram showing how QIIME2 reference artifacts are processed by load.py to create the combined CSV dataset used by preprocess.py, train.py, and predict.py.
2. Figure 2 - Dataset statistics broken down by rank for the combined CSV dataset from load.py, illustrating the quality of the data used in training and inference.
3. Figure 3 - Bar chart showing class imbalance per taxonomic rank across all sequences, emphasizing the need for a hierarchical approach to taxonomy prediction.
4. Figure 4 - Histogram of confidence scores per taxonomic rank during inference with predict.py, demonstrating how using hierarchy constraints can improve lineage consistency while maintaining good performance.
5. Figure 5 - Performance comparison between constrained and unconstrained decoding on the validation set of train.py, showing that using hierarchy-constrained decoding significantly improves model performance.
6. Figure 6 - Confusion matrix illustrating the precision and recall for each rank at the species level, highlighting the challenges in predicting closely related taxa with deep learning models.
7. Figure 7 - Distribution of confidence scores per taxonomic rank during inference with predict.py, demonstrating that although some classes have lower confidence scores, they are still predicted correctly in many cases.
8. Figure 8 - Venn diagram illustrating the intersection of different species sets predicted by DeepTaxon on a subset of data, emphasizing the challenge of accurately predicting taxonomy at the species level.
9. Figure 9 - Bar chart comparing the number of invalid predictions (i.e., misclassifications) made using hierarchy-constrained and unconstrained decoding with predict.py, showing that using hierarchy constraints significantly reduces the number of incorrect predictions.
10. Figure 10 - Heatmap illustrating the lineage consistency of DeepTaxon's hierarchical multi-output neural network on a validation set of train.py, demonstrating its ability to produce consistent taxonomic assignments even for closely related taxa.

Finally, here is a list of outputs that will be generated after running each script:
1. X_train.npy, X_val.npy, and X_test.npy (preprocess.py) - preprocessed input sequences in binary format for training, validation, and testing.
2. y_train.npy, y_val.npy, and y_test.npy (preprocess.py) - corresponding labels encoded as one-hot vectors for training, validation, and testing.
3. model.ckpt-*-state_dict.pth (train.py) - the trained model's state dict with the best performance on the validation set.
4. eval.json (train.py) - evaluation metrics during training (including macro F1 scores for each rank).
5. predict.csv (predict.py) - streaming predictions for new input sequences, including predicted ranks and confidence scores.

By providing an overview of the workflow and its outputs in a clear and concise manner, this README will make it easier for others to understand how DeepTaxon works and use it as a starting point for their own research.

