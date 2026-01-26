import os, json, argparse, joblib
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, f1_score
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import accuracy_score

def load_config(path: str) -> dict:
  with open(path) as f:
    return json.load(f)

def main():
  parser = argparse.ArgumentParser(description="Train hierarchical classifier.")
  parser.add_argument("--config", default="configs.json", help="Path to configs.json")
  args = parser.parse_args()

  cfg = load_config(args.config)
  pre_cfg = cfg["preprocess"]
  train_cfg = cfg["train"]

  data_dir = pre_cfg["preprocessed_dir"]
  model_output_path = train_cfg["model_output_path"]
  epochs = int(train_cfg.get("epochs", 50))
  batch_size = int(train_cfg.get("batch_size", 128))

  with open(os.path.join(data_dir, "taxonomy_config.json")) as f:
    config = json.load(f)
  tax_levels = config["taxonomic_levels"]

  X_train = np.load(os.path.join(data_dir, "X_train.npy"))
  X_val = np.load(os.path.join(data_dir, "X_val.npy"))
  X_test = np.load(os.path.join(data_dir, "X_test.npy"))

  # Load and one-hot encode Y
  Y_train, Y_val, Y_test, encoders = {}, {}, {}, {}
  for lvl in tax_levels:
    le = joblib.load(os.path.join(data_dir, f"label_encoder_{lvl.lower()}.pkl"))
    encoders[lvl] = le
    y_tr = np.load(os.path.join(data_dir, f"y_train_{lvl.lower()}.npy"))
    y_va = np.load(os.path.join(data_dir, f"y_val_{lvl.lower()}.npy"))
    y_te = np.load(os.path.join(data_dir, f"y_test_{lvl.lower()}.npy"))
    Y_train[lvl] = to_categorical(y_tr, len(le.classes_))
    Y_val[lvl] = to_categorical(y_va, len(le.classes_))
    Y_test[lvl] = y_te # raw integers for evaluation

  # Build model
  inp = Input(shape=(X_train.shape[1],))
  x = Dense(1024, activation='relu')(inp)
  x = BatchNormalization()(x)
  x = Dropout(0.4)(x)
  x = Dense(512, activation='relu')(x)
  x = BatchNormalization()(x)
  x = Dropout(0.3)(x)

  outputs = []
  for lvl in tax_levels:
    out = Dense(len(encoders[lvl].classes_), activation='softmax', name=lvl)(x)
    outputs.append(out)

  model = Model(inputs=inp, outputs=outputs)
  model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

  os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
  checkpoint = ModelCheckpoint(
    filepath=model_output_path,
    monitor="val_loss",
    save_best_only=True,
    save_weights_only=False,
    verbose=1
  )

  model.fit(
    X_train,
    [Y_train[lvl] for lvl in tax_levels],
    validation_data=(X_val, [Y_val[lvl] for lvl in tax_levels]),
    epochs=epochs,
    batch_size=batch_size,
    callbacks=[checkpoint]
  )

  print("\nFinal Evaluation on Test Set")
  results = {
    "model_path": model_output_path,
    "vector_len": int(X_train.shape[1]),
    "levels": {}
  }
  
  model = load_model(model_output_path)
  Y_pred = model.predict(X_test)

  for i, lvl in enumerate(tax_levels):
    y_true = Y_test[lvl]
    y_pred = np.argmax(Y_pred[i], axis=1)
    results["levels"][lvl] = {
      "accuracy": float(accuracy_score(y_true, y_pred)),
      "macro_f1": float(f1_score(y_true, y_pred, average='macro')),
      # per-class precision/recall/F1 (keeps names human-readable)
      "classification_report": classification_report(
        y_true, y_pred,
        labels=np.unique(y_true),
        target_names=encoders[lvl].inverse_transform(np.unique(y_true)),
        output_dict=True
      )
    }

  eval_json_out = os.path.join(data_dir, "eval.json")
  with open(eval_json_out, "w") as f:
    json.dump(results, f, indent=2)
  print(f"[OK] Wrote eval metrics to {eval_json_out}")

if __name__ == "__main__":
  main()