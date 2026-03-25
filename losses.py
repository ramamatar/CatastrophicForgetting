import torch
import torch.nn as nn

class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature

    def forward(self, projections, labels):
        device = projections.device
        
        # Similarity Matrix
        similarity_matrix = torch.matmul(projections, projections.T)
        
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        # Kendisiyle olan benzerliği (diagonal) maskeden çıkar
        logits_mask = torch.scatter(
            torch.ones_like(mask), 
            1, 
            torch.arange(mask.shape[0]).view(-1, 1).to(device), 
            0
        )
        mask = mask * logits_mask

        logits = similarity_matrix / self.temperature
        
        # Numerical Stability
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)

        # Pozitiflerin ortalaması
        # payda sıfır olmasın diye 1e-6 ekliyoruz
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)

        loss = - mean_log_prob_pos
        loss = loss.mean()
        
        return loss