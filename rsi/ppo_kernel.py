"""Compositions of torch operations used by the PPO kernel search and verl."""

GENOMES = tuple(f"{bound}-{loss}" for bound in ("split", "select", "signed")
                for loss in ("mul", "loss"))


def clipped_loss(ratio, advantages, low, high, dual, genome):
    import torch

    bound_kind, loss_kind = genome.split("-")
    negative = advantages < 0
    if bound_kind == "split":
        clipped = torch.where(negative, ratio.clamp(min=1 - low), ratio.clamp(max=1 + high))
    else:
        bound = torch.where(negative, 1 - low, 1 + high)
        if bound_kind == "select":
            within = torch.where(negative, ratio >= bound, ratio <= bound)
        else:
            within = (ratio - bound) * torch.where(negative, -1, 1) <= 0
        clipped = torch.where(within, ratio, bound)
    if loss_kind == "mul":
        effective = torch.where(negative, torch.minimum(clipped, torch.full_like(clipped, dual)), clipped)
        return -advantages * effective, clipped
    loss = -advantages * clipped
    return torch.where(negative, torch.minimum(loss, -advantages * dual), loss), clipped
