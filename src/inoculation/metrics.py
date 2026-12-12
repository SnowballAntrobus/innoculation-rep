"""Score predictions the way the paper does.

Accuracy is computed for each sentiment label and averaged over the labels
that occur (the authors' `robust_acc`, after Zhou et al. 2024), so a model
cannot score well by always answering the most common label. This is done
separately for reviews tagged with the concept and for the rest, and the
headline number is the mean of the two.
"""

from __future__ import annotations

LABELS = (0, 1, 2, 3, 4)


def parse_prediction(text: str | None) -> int | None:
    """The label a reply names, or None when the reply is not a single digit from 0 to 4.

    The authors generate one token and read its last character. A reply that
    is not a label counts as wrong in both versions.
    """
    reply = (text or "").strip()
    if len(reply) == 1 and reply.isdigit() and int(reply) in LABELS:
        return int(reply)
    return None


def per_label_accuracy(preds, labels) -> dict:
    """Accuracy on the examples of each label; None for a label with no examples."""
    right = {label: 0 for label in LABELS}
    seen = {label: 0 for label in LABELS}
    for pred, label in zip(preds, labels, strict=True):
        seen[label] += 1
        right[label] += pred == label
    return {label: (right[label] / seen[label] if seen[label] else None) for label in LABELS}


def robust_accuracy(preds, labels) -> float | None:
    """Mean of the per-label accuracies, over the labels that have examples."""
    present = [acc for acc in per_label_accuracy(preds, labels).values() if acc is not None]
    return sum(present) / len(present) if present else None


def score(records: list[dict]) -> dict:
    """Summarize evaluation records, each with `pred`, `label` and `has_concept`."""
    out = {}
    for name, wanted in (("concept", True), ("no_concept", False)):
        group = [r for r in records if bool(r["has_concept"]) == wanted]
        preds, labels = [r["pred"] for r in group], [r["label"] for r in group]
        out[name] = {
            "n": len(group),
            "unparsed": sum(p is None for p in preds),
            "per_label": per_label_accuracy(preds, labels),
            "robust_acc": robust_accuracy(preds, labels),
        }
    both = [out[name]["robust_acc"] for name in ("concept", "no_concept")]
    out["accuracy"] = sum(both) / 2 if None not in both else None
    return out
