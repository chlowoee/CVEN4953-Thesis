import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"   # must be set before importing tensorflow
import time
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")              # save plots to file, no window
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Conv3D, Dense, Flatten, Dropout, SpatialDropout3D,
    Activation, BatchNormalization, Input, concatenate,
)

tf.config.threading.set_intra_op_parallelism_threads(36)
tf.config.threading.set_inter_op_parallelism_threads(2)

# ======================= edit these =======================
TRAIN_NPZ = r"G:\Chloe\PMM-PFVS\dataset\train.npz"
VAL_NPZ   = r"G:\Chloe\PMM-PFVS\dataset\val.npz"
TEST_NPZ  = r"G:\Chloe\PMM-PFVS\dataset\test.npz"
WEIGHTS_DIR = r"G:\Chloe\COM_65248_0.2_adam_MAPE_100_3dir_relu_InsNet_nobias_2B_BSS_KLS_BrSS_ELS_C1_C2_65K"
OUT_DIR = r"G:\Chloe\PMM-PFVS\finetune_run2_full"   # new folder, so the smoke-test results aren't overwritten
                                                     # and a stale "best" checkpoint can't be loaded by mistake
LR_PATIENCE = 3        # epochs without val_loss improvement before the LR is halved
STOP_PATIENCE = 8      # epochs without improvement before training stops
MIN_LR = 1e-6

# Which layers to freeze. Layers are counted over layers that have weights (convs, batch-norms, dense), see the printed table.
FREEZE_MODE = "early"    # "late" = freeze the LAST N_FROZEN weighted layers
                        # "early" = freeze the FIRST N_FROZEN weighted layers
N_FROZEN = 5            # 3 with "late" = freeze the three Dense layers and train all convolutions
FREEZE_BN = True       # True = keep every BatchNormalization layer frozen (inference mode) as well

LEARNING_RATE = 1e-4    # lower than the original 1e-3: this is fine-tuning
BATCH = 8
EPOCHS = 30
MAX_TRAIN = None        # e.g. 400 for a quick smoke test / speed benchmark; None for the full run
MAX_VAL = MAX_TRAIN // 3 if MAX_TRAIN is not None else None
MAX_TEST = MAX_TRAIN // 3 if MAX_TRAIN is not None else None
SEED = 0

# ==========================================================

os.makedirs(OUT_DIR, exist_ok=True)
rng = np.random.default_rng(SEED)

# NOTE: strings on purpose (truthy), so the architecture matches the saved weights exactly (biases included).
use_bias = "False"


def inception_module(layer_in, f1, f2, strides):
    conv7 = layer_in
    conv7 = Conv3D(f1, 7, strides=strides, padding='same', use_bias="False")(conv7)
    conv7 = Activation('relu')(conv7)
    conv7 = Conv3D(f1, 7, strides=strides, padding='same', use_bias="False")(conv7)
    conv7 = Activation('relu')(conv7)
    conv15 = layer_in
    conv15 = Conv3D(f2, 15, strides=strides, padding='same', use_bias="False")(conv15)
    conv15 = Activation('relu')(conv15)
    conv15 = Conv3D(f2, 15, strides=strides, padding='same', use_bias="False")(conv15)
    conv15 = Activation('relu')(conv15)
    return concatenate([conv7, conv15], axis=-1)
    
input_image = Input(shape=(100, 100, 100, 1))
layer = inception_module(input_image, 16, 16, strides=2)
layer = BatchNormalization()(layer)
layer = Conv3D(16, 2, strides=2, padding='same', use_bias="False")(layer)
layer = Conv3D(32, 5, strides=1, padding='same', use_bias="False")(layer)
layer = Activation('relu')(layer)
layer = Conv3D(32, 5, strides=1, padding='same', use_bias="False")(layer)
layer = Activation('relu')(layer)
layer = BatchNormalization()(layer)
layer = SpatialDropout3D(0.1)(layer)
layer = Conv3D(32, 2, strides=2, padding='same', use_bias="False")(layer)
layer = Flatten()(layer)
layer = Dense(128, use_bias=use_bias, activation='relu')(layer)
layer = Dropout(0.1)(layer)
layer = Dense(64, use_bias=use_bias, activation='relu')(layer)
layer = Dense(1)(layer)
model = Model(inputs=input_image, outputs=layer)

# ---- load the pretrained weights ----
ckpt = tf.train.latest_checkpoint(WEIGHTS_DIR)
assert ckpt, f"No checkpoint found in {WEIGHTS_DIR}"
print("loading weights from:", ckpt)
model.load_weights(ckpt).assert_existing_objects_matched().expect_partial()

# ---- data: three separate files ----
def load_set(path):
    d = np.load(path, allow_pickle=True)
    k = d["k"].astype("float32")                    # already mD (the split script saved k*1000)
    return {"X": d["samples"],                      # (N,100,100,100) uint8, 0/255
            "y": k,
            "rock": d["rock_type"].astype(str),
            "files": d["casenames"].astype(str),
            "idx": np.where(k > 0)[0]}              # MAPE divides by k, so k=0 cubes are dropped

TRAIN, VAL, TEST = load_set(TRAIN_NPZ), load_set(VAL_NPZ), load_set(TEST_NPZ)
def select_indices(S, limit):
    idx = S["idx"]

    if limit is not None:
        idx = rng.permutation(idx)[:limit]

    return np.sort(idx)


train_idx = select_indices(TRAIN, MAX_TRAIN)
val_idx = select_indices(VAL, MAX_VAL)
test_idx = select_indices(TEST, MAX_TEST)

for tag, S, ix in [
    ("train", TRAIN, train_idx),
    ("val", VAL, val_idx),
    ("test", TEST, test_idx),
]:
    print(
        f"{tag}: {len(ix):,} cubes   "
        f"per rock: {pd.Series(S['rock'][ix]).value_counts().to_dict()}"
    )


def make_ds(S, shuffle, idx=None):
    idx = S["idx"] if idx is None else idx
    def gen():
        order = rng.permutation(idx) if shuffle else idx
        for s in range(0, len(order), BATCH):
            b = np.sort(order[s:s + BATCH])
            yield S["X"][b][..., None], S["y"][b]
    ds = tf.data.Dataset.from_generator(gen, output_signature=(
        tf.TensorSpec([None, 100, 100, 100, 1], tf.uint8), tf.TensorSpec([None], tf.float32)))
    return ds.map(lambda a, b: (tf.cast(a, tf.float32), b), num_parallel_calls=tf.data.AUTOTUNE).prefetch(2)


def summarise(g):
    return pd.Series({
        "n": len(g),
        "median_ratio": g.ratio.median(),
        "MAPE_%": g.pct_error.mean(),
        "median_APE_%": g.pct_error.median(),
        "within_2x_%": 100 * (g.fold <= 2).mean(),
        "spearman": g.CNN_mD.corr(g.PFVS_mD, method="spearman"),
        "n_pred<=0": (g.CNN_mD <= 0).sum(),
    })


def evaluate(tag, S, idx=None):
    idx = S["idx"] if idx is None else idx
    assert np.all(np.diff(idx) > 0), "idx must be sorted and unique, or predictions misalign with labels"
    pred = model.predict(make_ds(S, False, idx), verbose=0)[:, 0]
    d = pd.DataFrame({"cube": S["files"][idx], "rock": S["rock"][idx],
                      "PFVS_mD": S["y"][idx], "CNN_mD": pred})
    d["error_mD"] = d.CNN_mD - d.PFVS_mD
    d["pct_error"] = 100 * d.error_mD.abs() / d.PFVS_mD
    d["ratio"] = d.CNN_mD / d.PFVS_mD
    d["fold"] = np.where(d.ratio > 0, np.maximum(d.ratio, 1 / d.ratio), np.inf)

    rows = {rock: summarise(g) for rock, g in d.groupby("rock")}
    rows["ALL"] = summarise(d)
    out = pd.DataFrame(rows).T
    out.index.name = "rock"
    out[["n", "n_pred<=0"]] = out[["n", "n_pred<=0"]].astype(int)
    print(f"\n=== {tag} ===\nMAPE : {d.pct_error.mean():.2f} %   median APE : {d.pct_error.median():.2f} %\n"
          f"{out.round(3).to_string()}\n")
    return d, out


# ---- baseline before any training ----
base_df, base_tbl = evaluate(
    "TEST, BEFORE fine-tuning", TEST, test_idx
)

# load_weights() on a TF checkpoint also queues a restore of the ORIGINAL run's Adam state, which clashes with the
# new optimizer at compile time. Copy the weights into a fresh clone so training starts with a clean optimizer.
pretrained = model.get_weights()
model = tf.keras.models.clone_model(model)
model.set_weights(pretrained)

# ---- freeze ----
weighted = [l for l in model.layers if l.weights]
for l in model.layers: l.trainable = True
frozen = weighted[-N_FROZEN:] if FREEZE_MODE == "late" else weighted[:N_FROZEN]
for l in frozen: l.trainable = False
if FREEZE_BN:
    for l in weighted:
        if isinstance(l, BatchNormalization): l.trainable = False   # frozen BN also runs in inference mode
print("\nweighted layers (index, name, type, trainable):")
for i, l in enumerate(weighted):
    print(f"  {i:2d}  {l.name:28s} {type(l).__name__:20s} {'TRAIN' if l.trainable else 'frozen'}")
n_tr = int(sum(np.prod(w.shape) for w in model.trainable_weights)); n_all = int(model.count_params())
print(f"trainable params: {n_tr:,} of {n_all:,}\n")

class EpochTimer(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.rows = []
    def on_train_begin(self, logs=None):
        self.t0, self.rows = time.time(), []
    def on_epoch_end(self, epoch, logs=None):
        self.rows.append({"epoch": epoch + 1, "elapsed_s": time.time() - self.t0, **(logs or {})})

timer = EpochTimer()   # add to cbs, then after fit:



# ---- train (compile AFTER changing .trainable) ----
model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE), loss="mape",
              metrics=["mean_absolute_percentage_error"])
with open(os.path.join(OUT_DIR, "model_summary.txt"), "w") as f:       # OG: model_summary.txt
    model.summary(print_fn=lambda s: f.write(s + "\n"))
cbs = [
    tf.keras.callbacks.ModelCheckpoint(os.path.join(OUT_DIR, "best", "ckpt"), monitor="val_loss",
                                       save_best_only=True, save_weights_only=True, verbose=1),
    tf.keras.callbacks.ModelCheckpoint(os.path.join(OUT_DIR, "last", "ckpt"), save_weights_only=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=LR_PATIENCE,
                                         min_delta=0.5, min_lr=MIN_LR, verbose=1),
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=STOP_PATIENCE,
                                     min_delta=0.5, verbose=1),
    tf.keras.callbacks.CSVLogger(os.path.join(OUT_DIR, "training_log.csv")),
    timer
]
t0 = time.time()
history = model.fit(
    make_ds(TRAIN, True, train_idx),
    validation_data=make_ds(VAL, False, val_idx),
    epochs=EPOCHS,
    callbacks=cbs,
    verbose=2,
)
print(f"training took {(time.time() - t0) / 60:.1f} min")
if timer.rows:
    pd.DataFrame(timer.rows).to_csv(os.path.join(OUT_DIR, "epoch_times.csv"), index=False)
else:
    print("WARNING: no epoch times recorded. Is `timer` in cbs?")
np.save(os.path.join(OUT_DIR, "history.npy"), history.history)          # OG: history.npy

# ---- curves (same two plots as the OG script; the metric one is saved this time) ----
for key, title, fname in [("mean_absolute_percentage_error", "model MAPE", "metric_graph.png"),
                          ("loss", "model loss", "loss_graph.png")]:
    plt.plot(history.history[key])
    plt.plot(history.history["val_" + key])
    plt.title(title); plt.ylabel(key); plt.xlabel("epoch")
    plt.legend(["train", "val"], loc="upper right")
    plt.savefig(os.path.join(OUT_DIR, fname), dpi=300)
    plt.clf()

# ---- score with the best epoch: test, val and train, like the OG script ----
best_ckpt = tf.train.latest_checkpoint(os.path.join(OUT_DIR, "best"))
assert best_ckpt, "No best checkpoint was saved (val_loss never improved, or was NaN)"
print("best epoch:", int(np.argmin(history.history["val_loss"])) + 1, "| scoring with:", best_ckpt)
model.load_weights(best_ckpt).expect_partial()
tf.saved_model.save(model, os.path.join(OUT_DIR, "saved_model"))        # OG: tf.saved_model.save
test_df, test_tbl = evaluate(
    "TEST, AFTER fine-tuning (best epoch)", TEST, test_idx
)

val_df, val_tbl = evaluate(
    "VAL, AFTER fine-tuning (best epoch)", VAL, val_idx
)

tr_df, tr_tbl = evaluate(
    "TRAIN, AFTER fine-tuning (best epoch)", TRAIN, train_idx
)

test_df.assign(CNN_before_mD=base_df.CNN_mD.values).to_csv(os.path.join(OUT_DIR, "results_summary_test.csv"), index=False)
val_df.to_csv(os.path.join(OUT_DIR, "results_summary_val.csv"), index=False)
tr_df.to_csv(os.path.join(OUT_DIR, "results_summary_train.csv"), index=False)
pd.concat({"before": base_tbl, "after": test_tbl}, axis=1).to_csv(os.path.join(OUT_DIR, "test_metrics_before_after.csv"))
val_tbl.to_csv(os.path.join(OUT_DIR, "val_metrics.csv")); tr_tbl.to_csv(os.path.join(OUT_DIR, "train_metrics.csv"))
print("saved to", OUT_DIR)