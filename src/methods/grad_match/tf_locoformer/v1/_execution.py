"""Device setup and micro-batch boundaries shared by training and validation."""

import math

import torch


def configure_device(device_type, rank, deterministic):
    """Use ESPnet's cuDNN policy and the DNS recipe's FP32 precision."""
    device = torch.device(device_type, rank) if device_type == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(False)
    return device


def micro_batches(batch, size):
    for start in range(0, len(batch), size):
        stop = start + size
        yield batch[start:stop], stop >= len(batch)


def reduce_rank_metrics(rank_means, rank_weight):
    """Apply ESPnet recursive_average to equal-sized rank batches."""
    ranks = rank_means.shape[-2]
    if ranks == 1:
        return rank_means[..., 0, :]
    # The official all-gather stacks rank-local weighted scalars in rank order.
    weighted_ranks = (rank_means * rank_weight).transpose(-2, -1).contiguous()
    all_nan = weighted_ranks.isnan().all(dim=-1)
    step_sums = torch.where(all_nan, weighted_ranks.sum(dim=-1),
                            weighted_ranks.nanmean(dim=-1) * ranks)
    weight = rank_means.new_full((), rank_weight * ranks)
    return step_sums / weight


def store_scores(scores):
    """Keep IEEE outcomes distinguishable within the Store's JSON format."""
    values, nonfinite = {}, {}
    for name, score in scores.items():
        if math.isfinite(score):
            values[name] = score
        else:
            values[name] = None
            nonfinite[name] = str(score)
    if nonfinite:
        values["nonfinite"] = nonfinite
    return values
