# Cross-implementation KLD between two per-position logits dumps (f32 rows, vocab per row).
# Row i predicts token ids[i+1]. Uses llama.cpp's perplexity formula: KLD = sum over the vocab
# of p_ref*(log p_ref - log p_ours), with llama.cpp's -16 log-prob cutoff on the reference.
# Also reports per-side PPL (NLL vs the gold token, rows 0..N-2), greedy same-top rate, and
# p_diff (probability assigned to the gold token, ours vs ref).
# usage: python kld_compare.py <ids.txt> <ref.bin> <ours.bin> [label]
import numpy as np, sys

def softmax_row(r):
    r = r - r.max()
    e = np.exp(r)
    return e / e.sum(), r  # probs, logits-minus-max

def main():
    ids = np.array([int(x) for x in open(sys.argv[1])])
    n, vocab = len(ids), 0
    ref = np.memmap(sys.argv[2], dtype=np.float32, mode="r")
    ours = np.memmap(sys.argv[3], dtype=np.float32, mode="r")
    vocab = len(ref) // n
    assert len(ref) == len(ours) == n * vocab, f"shape mismatch: ref {len(ref)} ours {len(ours)} n*vocab {n*vocab}"
    klds, nll_ref, nll_ours, same_top, pdiffs = [], [], [], 0, []
    for i in range(n):
        r = np.array(ref[i*vocab:(i+1)*vocab])
        o = np.array(ours[i*vocab:(i+1)*vocab])
        pr, lr = softmax_row(r)
        po, lo = softmax_row(o)
        log_ref = lr - np.log(pr.sum())  # == log p_ref
        keep = log_ref > -16.0
        klds.append(float((pr[keep] * (log_ref[keep] - (lo[keep] - np.log(po.sum())))).sum()))
        if i + 1 < n:
            gold = ids[i + 1]
            nll_ref.append(float(np.log(pr.sum()) - lr[gold]))
            nll_ours.append(float(np.log(po.sum()) - lo[gold]))
            pdiffs.append(float(po[gold] - pr[gold]))
        same_top += int(r.argmax() == o.argmax())
    k = np.array(klds)
    label = sys.argv[4] if len(sys.argv) > 4 else "KLD"
    print(f"{label}: rows {n} vocab {vocab}")
    print(f"  KLD    {k.mean():.6f} +/- {k.std():.6f}  (max {k.max():.6f})")
    print(f"  PPL ref {np.exp(np.mean(nll_ref)):.4f}   PPL ours {np.exp(np.mean(nll_ours)):.4f}")
    print(f"  same_top {100.0*same_top/n:.2f}%   mean|p_diff| {np.mean(np.abs(pdiffs)):.6f}  max|p_diff| {np.max(np.abs(pdiffs)):.6f}")

if __name__ == "__main__":
    main()
