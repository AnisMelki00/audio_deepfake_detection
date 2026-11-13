"""Spoof is the positive class. Test EER never selects an operating threshold."""
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve


def equal_error_rate(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if set(labels) != {0, 1} or not np.all(np.isfinite(scores)):
        raise ValueError('EER requires two classes and finite scores')
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1, drop_intermediate=False)
    fnr = 1-tpr
    delta = fnr-fpr
    j = int(np.flatnonzero(delta <= 0)[0])
    if delta[j] == 0 or j == 0:
        return float((fpr[j]+fnr[j])/2)
    fraction = delta[j-1]/(delta[j-1]-delta[j])
    return float(fpr[j-1]+fraction*(fpr[j]-fpr[j-1]))


def select_validation_threshold(labels, scores, conditions, tie_reference=0.5):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    clean = np.asarray(conditions) == 'clean'
    if not clean.any() or clean.all():
        raise ValueError('Threshold calibration needs clean and seen-noise validation inputs')
    weights = np.where(clean, .5/clean.sum(), .5/(~clean).sum())
    precision, recall, thresholds = precision_recall_curve(labels, scores, sample_weight=weights)
    f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1], 1e-15)
    best = np.flatnonzero(np.isclose(f1, f1.max(), atol=1e-12, rtol=0))
    # Predefined tie rule: nearest reference score, then lower threshold.
    index = min(best, key=lambda i: (abs(thresholds[i]-tie_reference), thresholds[i]))
    return float(thresholds[index]), float(f1[index])


def detection_metrics(labels, scores, threshold):
    labels, scores = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    if not np.all(np.isfinite(scores)):
        raise ValueError('Nonfinite detector score')
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    precision = tp/max(tp+fp, 1)
    recall = tp/max(tp+fn, 1)
    return dict(n=len(labels), genuine=int((labels==0).sum()), spoof=int((labels==1).sum()),
                eer_percent=100*equal_error_rate(labels, scores),
                f1=2*tp/max(2*tp+fp+fn, 1), recall=recall, precision=precision,
                accuracy=(tp+tn)/len(labels), false_positive_rate=fp/max(fp+tn, 1),
                tn=tn, fp=fp, fn=fn, tp=tp, threshold=float(threshold))
