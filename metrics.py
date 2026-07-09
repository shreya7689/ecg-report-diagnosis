import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

def compute_metrics(y_true, logits):
    probs = torch.softmax(logits, dim=1)
    preds = torch.argmax(probs, dim=1)

    y_true = y_true.numpy()
    preds = preds.numpy()
    probs = probs.numpy()

    acc = accuracy_score(y_true, preds)
    f1 = f1_score(y_true, preds, average="macro")

    try:
        auc = roc_auc_score(y_true, probs, multi_class="ovr")
    except:
        auc = 0

    return acc, f1, auc