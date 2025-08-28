import torch

def coral_loss(src, tgt):
    d = src.size(1)
    src_c = src - src.mean(0, keepdim=True)
    tgt_c = tgt - tgt.mean(0, keepdim=True)
    cov_s = (src_c.T @ src_c) / (len(src) - 1)
    cov_t = (tgt_c.T @ tgt_c) / (len(tgt) - 1)
    return ((cov_s - cov_t) ** 2).mean() / (4 * d * d)
