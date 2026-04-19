"""
Phishing Email Detection Model
================================
Uses Scikit-learn to classify emails as 'Phishing' or 'Safe'
Features: TF-IDF text features + URL/keyword-based features
"""

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay
)
from scipy.sparse import hstack, csr_matrix


# ─────────────────────────────────────────────
# 1. DATASET
# ─────────────────────────────────────────────

emails_data = [
    # PHISHING emails (label = 1)
    ("Your account has been suspended! Click here immediately to verify your identity: http://login-secure-bank.xyz/verify", 1),
    ("URGENT: Your PayPal account will be closed. Confirm your details now at http://paypal-secure.net/update", 1),
    ("Congratulations! You've won $1,000,000. Claim your prize at http://winner-claim.ru/prize", 1),
    ("Dear customer, suspicious activity detected. Update your password: http://amazon-alerts.tk/reset", 1),
    ("Your Netflix subscription expired. Reactivate now: http://netflix-billing.xyz/renew", 1),
    ("IRS Tax Refund: You are owed $3,200. Verify SSN at http://irs-refund-portal.com/claim", 1),
    ("ACTION REQUIRED: Your Apple ID is locked. Verify at http://apple-id-support.ml/unlock", 1),
    ("Click here to confirm your bank account or it will be deactivated: http://bank-secure-login.cc", 1),
    ("You have a pending delivery. Confirm address and pay fee: http://dhl-package-track.ru/confirm", 1),
    ("Dear user, login attempt from unknown device. Click to secure: http://secure-login-alert.xyz", 1),
    ("Your crypto wallet has been compromised. Act now: http://crypto-wallet-help.tk/secure", 1),
    ("FINAL NOTICE: Verify your email to avoid suspension: http://mail-verify-portal.ml/confirm", 1),
    ("Win an iPhone 15! Limited time offer. Register here: http://free-iphone-giveaway.ru/claim", 1),
    ("Your government benefit payment is ready. Claim at http://gov-benefit-portal.xyz/apply", 1),
    ("Security breach detected on your account. Reset immediately: http://account-reset-now.tk", 1),
    ("Urgent: Unusual sign-in detected. Verify identity: http://signin-verify.ml/auth", 1),
    ("Your loan has been approved! Confirm details: http://loan-approval-fast.xyz/confirm", 1),
    ("Free gift card! Click to redeem: http://giftcard-rewards.ru/get-free", 1),
    ("Account locked due to suspicious login. Unlock here: http://unlock-account-now.cc/auth", 1),
    ("Microsoft detected malware on your PC. Call support: http://microsoft-help-center.tk", 1),

    # SAFE / LEGITIMATE emails (label = 0)
    ("Hi John, please find attached the meeting notes from yesterday's project sync. Let me know if you have questions.", 0),
    ("Your order #45231 has been shipped! Expected delivery: Friday, April 25. Track at amazon.com/orders", 0),
    ("Weekly newsletter: Top 5 productivity tips for remote workers. Unsubscribe anytime.", 0),
    ("Reminder: Team standup at 10 AM tomorrow. Zoom link: zoom.us/j/123456789", 0),
    ("Your monthly bank statement is ready. Log in at chase.com to view your statement.", 0),
    ("Hi, just following up on the proposal I sent last week. Are you available for a call?", 0),
    ("Your flight booking is confirmed. Check-in opens 24 hours before departure at delta.com", 0),
    ("Thanks for your purchase! Your receipt for $29.99 is attached. Visit support.apple.com for help.", 0),
    ("Happy Birthday! Here's a 10% discount on your next order at our store.", 0),
    ("Project deadline reminder: Please submit your report by end of day Thursday.", 0),
    ("Your subscription to Spotify has been renewed for $9.99. Manage at spotify.com/account", 0),
    ("New comment on your GitHub pull request: Please review the suggested changes.", 0),
    ("Course completion certificate: Congratulations on finishing Python for Data Science!", 0),
    ("Board meeting agenda for Q2 review is now available. Please review before Tuesday.", 0),
    ("Your annual health checkup is due. Schedule at our patient portal: healthportal.org", 0),
    ("Hi team, the office will be closed on Monday for a public holiday. Enjoy the long weekend!", 0),
    ("Your AWS bill for March is ready: $42.18. View details at console.aws.amazon.com", 0),
    ("Invitation: Company all-hands meeting on April 30th at 3 PM. Agenda attached.", 0),
    ("Your LinkedIn connection request was accepted. Message them at linkedin.com/messaging", 0),
    ("New research paper published in your area of interest. Read at nature.com/articles", 0),
]

df = pd.DataFrame(emails_data, columns=["text", "label"])
print(f"Dataset: {len(df)} emails | Phishing: {df.label.sum()} | Safe: {(df.label == 0).sum()}\n")


# ─────────────────────────────────────────────
# 2. FEATURE EXTRACTION
# ─────────────────────────────────────────────

PHISHING_KEYWORDS = [
    "urgent", "verify", "suspended", "account", "click here", "confirm",
    "password", "update", "limited", "winner", "prize", "claim", "free",
    "locked", "immediate", "unusual", "suspicious", "breach", "compromised",
    "act now", "final notice", "action required", "reactivate", "secure"
]

def extract_features(text):
    """Extract URL and keyword-based features from email text."""
    text_lower = text.lower()
    
    # URL features
    urls = re.findall(r'http[s]?://\S+', text_lower)
    num_urls = len(urls)
    
    suspicious_tlds = ['.xyz', '.ru', '.tk', '.ml', '.cc', '.pw', '.top', '.gq']
    has_suspicious_url = int(any(
        any(tld in url for tld in suspicious_tlds)
        for url in urls
    ))
    
    # Keyword features
    num_keywords = sum(1 for kw in PHISHING_KEYWORDS if kw in text_lower)
    
    # Urgency signals
    has_urgency = int(bool(re.search(r'\b(urgent|immediately|act now|final notice|action required)\b', text_lower)))
    
    # Excessive punctuation / caps
    exclamation_count = text.count('!')
    has_all_caps_word = int(bool(re.search(r'\b[A-Z]{4,}\b', text)))
    
    return [num_urls, has_suspicious_url, num_keywords, has_urgency, exclamation_count, has_all_caps_word]

feature_names_manual = [
    "num_urls", "suspicious_url", "keyword_count",
    "has_urgency", "exclamation_count", "has_caps_word"
]

manual_features = np.array([extract_features(t) for t in df["text"]])

# TF-IDF text features
tfidf = TfidfVectorizer(max_features=500, stop_words='english', ngram_range=(1, 2))
tfidf_features = tfidf.fit_transform(df["text"])

# Combine features
X = hstack([tfidf_features, csr_matrix(manual_features)])
y = df["label"].values

print("Feature matrix shape:", X.shape)


# ─────────────────────────────────────────────
# 3. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}\n")


# ─────────────────────────────────────────────
# 4. TRAIN MODELS
# ─────────────────────────────────────────────

models = {
    "Random Forest":      RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    results[name] = {"model": model, "preds": preds, "accuracy": acc}
    print(f"{'─'*40}")
    print(f"Model: {name}")
    print(f"Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, preds, target_names=["Safe", "Phishing"]))

# Pick best model
best_name = max(results, key=lambda k: results[k]["accuracy"])
best_model = results[best_name]["model"]
best_preds = results[best_name]["preds"]
print(f"\n✅ Best Model: {best_name} ({results[best_name]['accuracy']*100:.2f}% accuracy)")


# ─────────────────────────────────────────────
# 5. CONFUSION MATRIX PLOT
# ─────────────────────────────────────────────

cm = confusion_matrix(y_test, best_preds)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Phishing Email Detection Model — Results", fontsize=15, fontweight='bold', y=1.02)

# Confusion Matrix Heatmap
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=["Safe", "Phishing"],
    yticklabels=["Safe", "Phishing"],
    ax=axes[0], linewidths=0.5, linecolor='gray'
)
axes[0].set_title(f"Confusion Matrix\n({best_name})", fontsize=12)
axes[0].set_xlabel("Predicted Label")
axes[0].set_ylabel("True Label")

# Accuracy Comparison Bar Chart
model_names = list(results.keys())
accuracies = [results[k]["accuracy"] * 100 for k in model_names]
colors = ['#4CAF50' if n == best_name else '#90CAF9' for n in model_names]

bars = axes[1].bar(model_names, accuracies, color=colors, edgecolor='black', width=0.4)
axes[1].set_ylim(0, 110)
axes[1].set_title("Model Accuracy Comparison", fontsize=12)
axes[1].set_ylabel("Accuracy (%)")
for bar, acc in zip(bars, accuracies):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                 f"{acc:.1f}%", ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig("phishing_detection_results.png", dpi=150, bbox_inches='tight')
print("\n📊 Plot saved as: phishing_detection_results.png")
plt.show()


# ─────────────────────────────────────────────
# 6. PREDICT NEW EMAILS
# ─────────────────────────────────────────────

def predict_email(email_text):
    """Classify a new email as Phishing or Safe."""
    tfidf_feat = tfidf.transform([email_text])
    manual_feat = csr_matrix([extract_features(email_text)])
    combined = hstack([tfidf_feat, manual_feat])
    prediction = best_model.predict(combined)[0]
    probability = best_model.predict_proba(combined)[0]
    label = "🚨 PHISHING" if prediction == 1 else "✅ SAFE"
    confidence = probability[prediction] * 100
    print(f"\nEmail: {email_text[:80]}...")
    print(f"Result: {label}  |  Confidence: {confidence:.1f}%")
    return label

print("\n" + "═"*50)
print("LIVE PREDICTION DEMO")
print("═"*50)

test_emails = [
    "Your bank account has been locked! Verify immediately at http://bank-secure.xyz/confirm",
    "Hi Sarah, the project report is due next Monday. Please review the attached draft.",
    "URGENT: Click here to claim your free prize: http://win-prize-now.ru/claim",
    "Your Amazon order has shipped. Track your package at amazon.com/orders",
]

for email in test_emails:
    predict_email(email)

print("\n✅ Done! Model ready for submission.")
