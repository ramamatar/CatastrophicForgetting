import torch
import torch.nn as nn
import torch.nn.functional as F

class EWC:
    def __init__(self, model, dataloader, device):
        self.model = model
        self.dataloader = dataloader
        self.device = device
        self.params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        self._means = {}
        self._fisher = {}
        
        self._compute_fisher()

    def _compute_fisher(self):
        for n, p in self.params.items():
            self._means[n] = p.clone().detach()
            self._fisher[n] = torch.zeros_like(p.data)

        self.model.eval()
        print("EWC: Fisher Matrix hesaplanıyor...")
        
        # Hız için veri setinin sadece bir kısmını kullanabiliriz
        # ama burada tam tur dönüyoruz.
        for inputs, labels in self.dataloader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.model.zero_grad()
            
            logits, _ = self.model(inputs) # model.py'dan logits ve features döner
            loss = F.cross_entropy(logits, labels)
            loss.backward()

            for n, p in self.params.items():
                if p.grad is not None:
                    self._fisher[n] += p.grad.data ** 2

        for n in self._fisher:
            self._fisher[n] /= len(self.dataloader)
        
        print("EWC: Hazır.")

    def penalty(self, model):
        loss = 0
        for n, p in model.named_parameters():
            if n in self._fisher:
                fisher_val = self._fisher[n]
                mean_val = self._means[n]
                loss += (fisher_val * (p - mean_val) ** 2).sum()
        return loss