"""Check causal label placement and full-coverage SFT class balancing."""

from collections import Counter

import pytest

from .delivery_policy import PreparedMenu
from .delivery_warmstart import _balanced_indices, decision_label_row


def test_decision_labels_use_only_competing_tokens():
    menu = PreparedMenu(
        actions=("first", "second", "third"),
        prompt=(101, 102),
        tokens=((11, 12, 0), (11, 19, 0), (14, 0)),
        pad=0,
    )
    row, positions = decision_label_row(menu, "first", 16)
    assert positions == [2, 3]
    assert row == {"input_ids": [101, 102, 11, 12, 0], "attention_mask": [1] * 5, "labels": [-100, -100, 11, 12, -100]}
    third, positions = decision_label_row(menu, "third", 16)
    assert positions == [2] and third["labels"] == [-100, -100, 14, -100]
    with pytest.raises(ValueError, match="exceeds the fixed length"):
        decision_label_row(menu, "first", 4)


def test_balance_preserves_every_source_and_equalizes_epoch_exposure():
    buckets = {("scout", "NORTH"): [0, 1], ("scout", "EAST"): [2], ("carrier", "E"): [3, 4, 5, 6, 7]}
    epoch = _balanced_indices(buckets, seed=1559)
    assert epoch == _balanced_indices(buckets, seed=1559)
    assert set(epoch) == set(range(8))
    exposure = Counter(epoch)
    assert [sum(exposure[index] for index in values) for values in buckets.values()] == [5, 5, 5]
    assert abs(exposure[0] - exposure[1]) == 1
    with pytest.raises(ValueError, match="nonempty"):
        _balanced_indices({**buckets, ("carrier", "N"): []}, seed=1559)
