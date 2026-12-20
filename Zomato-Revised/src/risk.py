import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)


def metrics(y, prob, t=0.5):
    flag = prob >= t
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    precision, recall, f1 = [
        fnc(y, flag, zero_division=0)
        for fnc in (precision_score, recall_score, f1_score)
    ]
    by_hand = [
        tp / max(tp + fp, 1),
        tp / max(tp + fn, 1),
        2 * tp / max(2 * tp + fp + fn, 1),
    ]
    assert np.allclose(by_hand, [precision, recall, f1], atol=1e-12)
    return dict(
        threshold=t,
        TN=tn,
        FP=fp,
        FN=fn,
        TP=tp,
        precision=precision,
        recall=recall,
        F1=f1,
        PR_AUC=average_precision_score(y, prob),
        ROC_AUC=roc_auc_score(y, prob),
        INR_1000=1000 * (120 * fn + 15 * fp) / len(y),
    )


def sweep(y, prob):
    return [metrics(y, prob, i / 100) for i in range(5, 96)]
