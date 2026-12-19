import torch
import torch.nn.functional as F


def ibot_patch_loss(student_patch_tokens, teacher_patch_tokens, student_temp=1.0, teacher_temp=1.0):
    """
    Compute cross-entropy between softmax outputs of teacher and student networks.

    Args:
        student_patch_tokens (torch.Tensor): shape (B, N, D)
        teacher_patch_tokens (torch.Tensor): shape (B, N, D)
        student_temp (float): temperature for student logits
        teacher_temp (float): temperature for teacher logits

    Returns:
        torch.Tensor: scalar loss
    """
    t = teacher_patch_tokens
    s = student_patch_tokens

    softmax_teacher = F.softmax(t / teacher_temp, dim=-1)
    log_probs = F.log_softmax(s / student_temp, dim=-1)
    loss = torch.sum(softmax_teacher * log_probs, dim=-1)  # shape: (B, N)
    return -loss.mean()



def infonce_affinity_loss(z, h, temperature=0.1, affinity_temperature=0.1):
    """
    View-alignment losses between predicted view embeddings and target view embeddings.

    L_InfoNCE  = -1/N sum_i sum_j Y_ij log p_ij,  Y = identity
    L_affinity = -1/N sum_i sum_j A_ij log p_ij,  A_ij = softmax_j(sim(t_i, t_j) / affinity_temperature)

    where p_ij = softmax_j(sim(z_i, t_j) / temperature). The affinity matrix A is computed
    from the target (EMA) embeddings and used as soft targets, so that projections with
    similar target embeddings are not pushed apart as hard negatives.

    Args:
        z (torch.Tensor): predicted embeddings, shape (N, D)
        h (torch.Tensor): target embeddings, shape (N, D)

    Returns:
        (torch.Tensor, torch.Tensor): scalar InfoNCE loss, scalar affinity loss
    """
    z = F.normalize(z, dim=1)
    h = F.normalize(h, dim=1)
    logits = torch.matmul(z, h.t()) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_infonce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))

    with torch.no_grad():
        affinity = F.softmax(torch.matmul(h, h.t()) / affinity_temperature, dim=1)
    loss_affinity = 0.5 * (F.cross_entropy(logits, affinity) + F.cross_entropy(logits.t(), affinity))
    return loss_infonce, loss_affinity


def domain_classifier_loss(logits_real, logits_sim):
    """
    L_cls = -1/N sum_i [ log f_c(z'_i) + log(1 - f_c(z*_i)) ]

    Trains the domain classifier f_c to tell real chest X-rays (label 1) from
    simulated projections (label 0). Inputs are logits.
    """
    loss_real = F.binary_cross_entropy_with_logits(logits_real, torch.ones_like(logits_real))
    loss_sim = F.binary_cross_entropy_with_logits(logits_sim, torch.zeros_like(logits_sim))
    return loss_real + loss_sim


def domain_loss(z_patch, t_patch, logits_pred):
    """
    L_domain = 1/N sum_i ||z_i^patch - t_i^patch||^2 - 1/N sum_i log f_c(z_i^patch)

    The first term is patch-level supervision of the predicted view tokens. The second
    term pushes the predicted (simulated-domain) view tokens to be classified as real.
    `logits_pred` must come from a frozen copy of f_c so this loss does not update f_c.
    """
    loss_patch = F.mse_loss(z_patch, t_patch)
    loss_adv = F.binary_cross_entropy_with_logits(logits_pred, torch.ones_like(logits_pred))
    return loss_patch + loss_adv
