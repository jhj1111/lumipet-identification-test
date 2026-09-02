import pytest

from lumipet.data.sampler import PKSampler


def test_batches_contain_p_identities_k_each():
    labels = [i // 10 for i in range(100)]          # 개체 10개 × 10장
    s = PKSampler(labels, p=2, k=4, seed=0)
    idx = list(iter(s))
    assert len(idx) % 8 == 0
    for start in range(0, len(idx), 8):
        batch = idx[start:start + 8]
        ids = [labels[i] for i in batch]
        assert len(set(ids)) == 2
        for lab in set(ids):
            assert ids.count(lab) == 4


def test_identity_with_fewer_than_k_is_padded():
    labels = [0, 0, 1, 1, 1, 1, 2, 2, 2, 2]         # 개체 0은 2장뿐
    s = PKSampler(labels, p=3, k=4, num_samples=12, seed=0)
    batch = list(iter(s))[:12]
    ids = [labels[i] for i in batch]
    assert ids.count(0) == 4                        # 중복 허용으로 채움


def test_length_is_multiple_of_batch():
    labels = [i // 10 for i in range(100)]
    s = PKSampler(labels, p=2, k=4, seed=0)
    assert len(s) == len(list(iter(s)))
    assert len(s) % 8 == 0


def test_rejects_p_larger_than_identity_count():
    with pytest.raises(ValueError):
        PKSampler([0, 0, 1, 1], p=5, k=2)


def test_deterministic_with_same_seed():
    labels = [i // 10 for i in range(100)]
    assert list(iter(PKSampler(labels, 2, 4, seed=7))) == \
           list(iter(PKSampler(labels, 2, 4, seed=7)))
