# ============================================================
# 🤖 TEXT CLASSIFICATION PRACTICE
# Based on Chapter 4 - Using a Task-Specific Representation Model
# ============================================================
# 
# SETUP - Run these commands in your terminal first:
#
#   pip install transformers torch datasets scikit-learn tqdm
#
# If you have an NVIDIA GPU:
#   pip install torch --index-url https://download.pytorch.org/whl/cu118
#
# ============================================================

import numpy as np
from tqdm import tqdm
from transformers import pipeline
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")


# ============================================================
# PART 1: LOAD THE MODEL 🤖
# ============================================================
# This is a RoBERTa model fine-tuned on tweets for sentiment analysis.
# It will be downloaded automatically the first time (~500MB).

print("=" * 60)
print("🤖 Loading model... (first run may take a few minutes)")
print("=" * 60)

model_path = "cardiffnlp/twitter-roberta-base-sentiment-latest"

pipe = pipeline(
    model=model_path,
    tokenizer=model_path,
    return_all_scores=True,
    device=-1  # Use CPU. Change to "cuda:0" if you have a GPU.
)

print("✅ Model loaded successfully!\n")


# ============================================================
# PART 2: TRY IT ON YOUR OWN SENTENCES 💬
# ============================================================
# Feel free to change these sentences and experiment!

my_sentences = [
    "This movie was absolutely amazing! I loved every second of it.",
    "Terrible film. Waste of my time and money.",
    "It was okay, nothing special but not bad either.",
    "One of the best films I have ever seen in my life!",
    "I walked out halfway through. Boring and pointless.",
    "The acting was great but the story was weak.",
]

print("=" * 60)
print("📝 PART 2: Testing on custom sentences")
print("=" * 60)

for sentence in my_sentences:
    output = pipe(sentence)[0]

    # The model returns 3 scores: negative, neutral, positive
    negative_score = output[0]["score"]
    neutral_score  = output[1]["score"]
    positive_score = output[2]["score"]

    # Pick the highest score
    scores = [negative_score, positive_score]
    prediction = np.argmax(scores)
    label = "😊 POSITIVE" if prediction == 1 else "😢 NEGATIVE"
    confidence = max(scores) * 100

    print(f"\nSentence : {sentence}")
    print(f"Result   : {label}  (confidence: {confidence:.1f}%)")
    print(f"Scores   → Negative: {negative_score:.2f} | "
          f"Neutral: {neutral_score:.2f} | Positive: {positive_score:.2f}")


# ============================================================
# PART 3: TEST ON A SMALL MOVIE REVIEW DATASET 🎬
# ============================================================
# We'll use a small built-in sample so you don't need to download
# the full dataset. To use the real dataset, see the comment below.

print("\n" + "=" * 60)
print("🎬 PART 3: Evaluating on sample movie reviews")
print("=" * 60)

# Small sample dataset: (review_text, true_label)
# Label: 0 = Negative, 1 = Positive
sample_reviews = [
    ("This film was a masterpiece. Loved the acting and story.", 1),
    ("Absolutely dreadful. The worst movie I've seen all year.", 0),
    ("A beautiful, touching story. Would watch again!", 1),
    ("Dull and boring. I almost fell asleep.", 0),
    ("Fantastic performances by all the cast members!", 1),
    ("The plot made no sense. Very disappointing.", 0),
    ("Incredible visuals and an emotional rollercoaster!", 1),
    ("Poor script, terrible acting. Do not recommend.", 0),
    ("A heartwarming movie that left me smiling.", 1),
    ("Painfully slow and utterly forgettable.", 0),
]

texts      = [r[0] for r in sample_reviews]
true_labels = [r[1] for r in sample_reviews]

# Run predictions
pred_labels = []
print("\nRunning predictions...\n")
for text, true in zip(texts, true_labels):
    output = pipe(text)[0]
    neg_score = output[0]["score"]
    pos_score = output[2]["score"]
    pred = int(np.argmax([neg_score, pos_score]))
    pred_labels.append(pred)

    true_str = "😊 POS" if true == 1 else "😢 NEG"
    pred_str = "😊 POS" if pred == 1 else "😢 NEG"
    match    = "✅" if true == pred else "❌"
    print(f"{match} True: {true_str} | Pred: {pred_str} | {text[:55]}...")


# ============================================================
# PART 4: THE REPORT CARD 📊
# ============================================================

print("\n" + "=" * 60)
print("📊 PART 4: Classification Report (Report Card)")
print("=" * 60)

report = classification_report(
    true_labels,
    pred_labels,
    target_names=["Negative Review", "Positive Review"]
)
print(report)


# ============================================================
# PART 5: CONFUSION MATRIX 🔲
# ============================================================

print("=" * 60)
print("🔲 PART 5: Confusion Matrix")
print("=" * 60)

cm = confusion_matrix(true_labels, pred_labels)
TP = cm[1][1]  # Positive, predicted Positive
TN = cm[0][0]  # Negative, predicted Negative
FP = cm[0][1]  # Negative, predicted Positive (mistake!)
FN = cm[1][0]  # Positive, predicted Negative (mistake!)

print(f"""
                  Actually Negative | Actually Positive
                  ─────────────────────────────────────
Predicted Negative  TN = {TN:<5}         FN = {FN}
Predicted Positive  FP = {FP:<5}         TP = {TP}

✅ Correct predictions  : TN + TP = {TN + TP}
❌ Incorrect predictions: FP + FN = {FP + FN}
""")


# ============================================================
# PART 6: TRY THE REAL DATASET (Optional) 📦
# ============================================================
# Uncomment the block below to use the full IMDB dataset.
# Requires: pip install datasets
# Warning: This will take several minutes to run on CPU!

"""
from datasets import load_dataset

print("Loading IMDB dataset...")
data = load_dataset("rotten_tomatoes")

y_true = data["test"]["label"]
y_pred = []

for output in tqdm(pipe(data["test"]["text"]), total=len(data["test"])):
    neg = output[0]["score"]
    pos = output[2]["score"]
    y_pred.append(int(np.argmax([neg, pos])))

print(classification_report(
    y_true, y_pred,
    target_names=["Negative Review", "Positive Review"]
))
"""

print("=" * 60)
print("🎉 Done! Try changing the sentences in PART 2 and re-run!")
print("=" * 60)