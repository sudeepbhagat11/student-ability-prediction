

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve
)
from sklearn.model_selection import train_test_split

from policy import Policy


# EARLY STOPPING CLASS
class EarlyStopping:
    def __init__(self, patience=20, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_acc = None
        self.early_stop = False
        self.best_model_state = None
        
    def __call__(self, val_acc, model):
        if self.best_acc is None:
            self.best_acc = val_acc
            self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        elif val_acc > self.best_acc + self.min_delta:
            self.best_acc = val_acc
            self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.best_model_state


# Data Import
def data_import(data_path="data/data_realistic.xlsx"):
    df = pd.read_excel(data_path)
    df = df.fillna(0)

    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
    if 20 in df.columns:
        df = df.drop(columns=[20])

    median_slope = np.median(df["slope"].tolist())
    df["labels"] = ((df["percentile"] > 25) &
                    (df["slope"] > median_slope)).astype(int)

    labels = df["labels"].to_numpy().astype(int)

    df = df.drop(columns=["labels", "slope", "percentile"])
    X = df.to_numpy(dtype=np.float32)
    return X, labels


# 2) Environment Helper
def get_scores_for_tests(batch_np, test_indices):
    idx = test_indices.long().cpu().numpy()
    scores = batch_np[np.arange(batch_np.shape[0]), idx]
    return torch.tensor(scores, dtype=torch.long)


# 3) Find Optimal Threshold
def find_optimal_threshold(model, X_val, y_val, steps=6, score_bins=6):
    """Find optimal classification threshold using F1 score"""
    
    model.eval()
    M = X_val.shape[0]
    hx = torch.zeros(M, model.hidden_size)
    cx = torch.zeros(M, model.hidden_size)
    hidden = (hx, cx)
    
    last_test = None
    last_score = None
    
    with torch.no_grad():
        for step in range(steps):
            logits, _, hidden, clf_logits = model(last_test, last_score, hidden)
            probs = torch.softmax(logits, dim=1)
            next_q = torch.multinomial(probs, 1).squeeze(1)
            
            scores = get_scores_for_tests(X_val, next_q)
            score_idx = torch.clamp(scores, 0, score_bins - 1)
            
            last_test = next_q
            last_score = score_idx
        
        # Get probabilities for class 1
        y_proba = torch.softmax(clf_logits, dim=1)[:, 1].cpu().numpy()
    
    # Find optimal threshold using F1 score
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
    
    print(f"📊 Optimal threshold: {optimal_threshold:.4f} (default is 0.5)")
    return optimal_threshold


# 4) Training Function

def train(
    X, y, X_val, y_val,
    n_tests=18,
    hidden_size=96,
    score_bins=6,
    batch_size=128,
    question_steps=6,
    epochs=200,
    lr=1e-3,
    gamma=0.99,
    eps_start=1.0,
    eps_end=0.1,
    eps_decay_epochs=120,
    save_path="policy_realistic.pt",
    plot_prefix="realistic_run"
):

    device = torch.device("cpu")

    model = Policy(
        n_tests=n_tests,
        n_scores=score_bins,
        hidden_size=hidden_size,
        n_classes=2,
        dropout=0.3  
    ).to(device)

    # ===== CLASS WEIGHTS (handles imbalance) =====
    class_counts = np.bincount(y)
    class_weights = torch.tensor([1.0, len(y) / (2 * class_counts[1])], dtype=torch.float32)
    print(f"✅ Using class weights: {class_weights.numpy()}")
    
    # ===== L2 REGULARIZATION (weight_decay) =====
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    ce_loss = nn.CrossEntropyLoss(weight=class_weights)

    X_np = X
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)

    num_samples = X.shape[0]
    iterations = max(1, num_samples // batch_size)

    # ====== HISTORY ======
    loss_history = []
    acc_history = []
    reward_history = []
    val_acc_history = []

    selection_counts = np.zeros(n_tests, dtype=int)
    
    # ===== EARLY STOPPING =====
    early_stopping = EarlyStopping(patience=20, min_delta=0.001)

    for ep in range(1, epochs + 1):

        model.train()  # Set to training mode
        perm = np.random.permutation(num_samples)
        total_loss = 0
        total_acc = 0

        # Epsilon decay
        eps = max(eps_end, eps_start - (eps_start - eps_end) * (ep / eps_decay_epochs))

        for it in range(iterations):

            batch_idx = perm[it * batch_size : (it + 1) * batch_size]
            if len(batch_idx) == 0:
                continue

            batch = X_t[batch_idx]
            labels = y_t[batch_idx]
            B = batch.shape[0]

            hx = torch.zeros(B, hidden_size)
            cx = torch.zeros(B, hidden_size)
            hidden = (hx, cx)

            log_probs, values, rewards = [], [], []
            asked = torch.zeros(B, n_tests)

            last_test = None
            last_score = None

            for step in range(question_steps):

                logits, value, hidden, clf_logits = model(last_test, last_score, hidden)
                probs = torch.softmax(logits, dim=1)

                next_q = torch.multinomial(probs, 1).squeeze(1)

                # ---- EPSILON GREEDY ----
                random_actions = torch.randint(0, n_tests, (B,))
                mask = (torch.rand(B) < eps)
                next_q[mask] = random_actions[mask]
                # -------------------------

                for qid in next_q.cpu().numpy():
                    selection_counts[qid] += 1

                scores = get_scores_for_tests(batch.cpu().numpy(), next_q)
                score_idx = torch.clamp(scores, 0, score_bins - 1)

                repeat_mask = (asked[torch.arange(B), next_q] > 0)
                reward = (~repeat_mask).float() - 0.5 * repeat_mask.float()
                reward = reward.unsqueeze(1)

                asked[torch.arange(B), next_q] += 1

                logp = torch.log(torch.clamp(
                    probs[torch.arange(B), next_q], 1e-8, 1.0
                )).unsqueeze(1)

                log_probs.append(logp)
                values.append(value)
                rewards.append(reward)

                last_test = next_q
                last_score = score_idx

            # Final classifier reward
            final_clf_logits = clf_logits
            clf_loss_val = ce_loss(final_clf_logits, labels)
            preds = torch.argmax(final_clf_logits, dim=1)
            clf_reward = (preds == labels).float().unsqueeze(1)
            rewards.append(clf_reward)

            # Discounted returns
            returns = []
            R = torch.zeros(B, 1)
            for r in reversed(rewards):
                R = r + gamma * R
                returns.insert(0, R)
            returns = torch.cat(returns, dim=1)

            log_probs_t = torch.cat(log_probs, dim=1)
            values_t = torch.cat(values, dim=1).squeeze(-1)

            advantages = returns[:, :-1] - values_t.detach()

            actor_loss = -(log_probs_t * advantages).mean()
            critic_loss = (returns[:, :-1] - values_t).pow(2).mean()

            loss = actor_loss + 0.5 * critic_loss + clf_loss_val

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * B
            total_acc += (preds == labels).float().sum().item()

        avg_loss = total_loss / num_samples
        avg_acc = total_acc / num_samples

        loss_history.append(avg_loss)
        acc_history.append(avg_acc)

        # ==== REWARD PER EPOCH ====
        try:
            epoch_reward = torch.cat(rewards).mean().item()
        except:
            epoch_reward = 0
        reward_history.append(epoch_reward)

        # ==== VALIDATION ACCURACY (FULL VALIDATION SET) ====
        if ep % 10 == 0 or ep == epochs:
            model.eval()
            _, preds_val = recommend(model, X_val, steps=question_steps)
            val_acc = (preds_val == y_val).mean()
            val_acc_history.append(val_acc)
            
            # ===== EARLY STOPPING CHECK =====
            best_state = early_stopping(val_acc, model)
            if early_stopping.early_stop:
                print(f"\n⚠️  Early stopping triggered at epoch {ep}")
                print(f"🏆 Best validation accuracy: {early_stopping.best_acc:.4f}")
                model.load_state_dict(best_state)
                break

        if ep % 10 == 0 or ep == 1:
            print(f"Epoch {ep}/{epochs}  loss={avg_loss:.4f}  acc={avg_acc:.4f}  eps={eps:.3f}")

    # Load best model if early stopping occurred
    if early_stopping.best_model_state is not None:
        model.load_state_dict(early_stopping.best_model_state)
        print(f"\n✅ Loaded best model with validation accuracy: {early_stopping.best_acc:.4f}")

    torch.save(model.state_dict(), save_path)
    print(f"\n✅ Training complete. Saved: {save_path}")

    # ========== PLOTS ==========

    # 1. Loss
    plt.figure()
    plt.plot(loss_history)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig(f"{plot_prefix}_loss.png")
    plt.close()

    # 2. Training Accuracy
    plt.figure()
    plt.plot(acc_history)
    plt.title("Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.savefig(f"{plot_prefix}_acc.png")
    plt.close()

    # 3. Reward curve
    plt.figure()
    plt.plot(reward_history)
    plt.title("Reward Per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Reward")
    plt.grid(True)
    plt.savefig(f"{plot_prefix}_rewards.png")
    plt.close()

    # 4. Validation accuracy curve
    plt.figure()
    plt.plot(val_acc_history, marker='o')
    plt.title("Validation Accuracy (every 10 epochs)")
    plt.xlabel("Eval Step")
    plt.ylabel("Val Accuracy")
    plt.grid(True)
    plt.savefig(f"{plot_prefix}_val_acc.png")
    plt.close()

    # 5. Question selection frequency
    plt.figure(figsize=(10, 4))
    sns.barplot(x=np.arange(n_tests), y=selection_counts)
    plt.title("Question Selection Frequency")
    plt.xlabel("Question ID")
    plt.ylabel("Count")
    plt.savefig(f"{plot_prefix}_selection_counts.png")
    plt.close()

    print("📊 Saved plots:",
          f"{plot_prefix}_loss.png",
          f"{plot_prefix}_acc.png",
          f"{plot_prefix}_rewards.png",
          f"{plot_prefix}_val_acc.png",
          f"{plot_prefix}_selection_counts.png")

    return model


# 5) Recommendation Function (WITH THRESHOLD)
def recommend(model, X_samples, steps=6, score_bins=6, threshold=0.5):
    model.eval()

    M = X_samples.shape[0]
    hx = torch.zeros(M, model.hidden_size)
    cx = torch.zeros(M, model.hidden_size)
    hidden = (hx, cx)

    last_test = None
    last_score = None
    seqs = [[] for _ in range(M)]

    with torch.no_grad():
        for step in range(steps):
            logits, _, hidden, clf_logits = model(last_test, last_score, hidden)
            probs = torch.softmax(logits, dim=1)
            next_q = torch.multinomial(probs, 1).squeeze(1)

            scores = get_scores_for_tests(X_samples, next_q)
            score_idx = torch.clamp(scores, 0, score_bins - 1)

            for i in range(M):
                seqs[i].append(int(next_q[i]))

            last_test = next_q
            last_score = score_idx

        # Use threshold instead of argmax
        probs = torch.softmax(clf_logits, dim=1)[:, 1].cpu().numpy()
        preds = (probs >= threshold).astype(int)

    return seqs, preds


# 6) Full Validation (WITH OPTIMAL THRESHOLD)
def evaluate(model, X_val, y_val, steps=6):
    
    # Find optimal threshold
    optimal_threshold = find_optimal_threshold(model, X_val, y_val, steps)
    
    # Use optimal threshold for predictions
    seqs, preds = recommend(model, X_val, steps=steps, threshold=optimal_threshold)
    preds = np.array(preds)

    acc = (preds == y_val).mean()
    print("\n" + "="*40)
    print("📈 VALIDATION RESULTS")
    print("="*40)
    print(f"✅ Validation Accuracy: {acc:.4f}")

    print("\n📋 Classification Report:")
    print(classification_report(y_val, preds, digits=4))

    cm = confusion_matrix(y_val, preds)
    print("\n📊 Confusion Matrix:")
    print(cm)

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["True 0", "True 1"])
    plt.title("Confusion Matrix (Validation)")
    plt.savefig("val_confusion_matrix.png")
    plt.close()

    fpr, tpr, _ = roc_curve(y_val, preds)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.legend()
    plt.savefig("val_roc_curve.png")
    plt.close()

    print("\n💾 Saved validation plots: val_confusion_matrix.png, val_roc_curve.png")
    print("="*40)

    return acc, preds, seqs


# 7) MAIN
if __name__ == "__main__":

    data_path = "data/data_realistic.xlsx"
    if not os.path.exists(data_path):
        raise FileNotFoundError("❌ Run data_realistic.py first to generate data!")

    print("\n🔄 Loading data...")
    X, y = data_import(data_path)
    print(f"✅ Loaded: {X.shape} | Labels: {y.shape}")

    # ===== LARGER VALIDATION SET (25% instead of 20%) =====
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"📊 Train size: {X_train.shape} | Validation size: {X_val.shape}")

    print("\n🚀 Starting training with improvements...")
    print("   ✓ Class weights for imbalance")
    print("   ✓ Dropout (0.3) for regularization")
    print("   ✓ L2 regularization (weight_decay=1e-4)")
    print("   ✓ Early stopping (patience=20)")
    print("   ✓ Optimal threshold selection")
    print("   ✓ Larger validation set (25%)")
    print()

    model = train(
        X_train, y_train,
        X_val, y_val,
        n_tests=18,
        hidden_size=96,
        epochs=200,
        question_steps=6,
        save_path="policy_realistic_improved.pt"
    )

    print("\n🎯 Running final evaluation...")
    evaluate(model, X_val, y_val)
    
    print("\n✅ ALL DONE! Check the plots and metrics above.")