import torch
import torch.nn as nn
import torch.optim as optim
import copy
import matplotlib.pyplot as plt

# Kendi modüllerimiz
from data_loader import get_dataloaders
from model import CRAModel
from vae import ConvVAE, vae_loss_function
from ewc import EWC
from losses import SupConLoss

def evaluate(model, loader, device, task_name):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            logits, _ = model(inputs)
            _, predicted = torch.max(logits.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    acc = 100 * correct / total
    print(f"Test Accuracy on {task_name}: {acc:.2f}%")
    return acc

def main():
    # Ayarlar
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")
    
    BATCH_SIZE = 64
    EPOCHS_TASK1 = 5
    EPOCHS_TASK2 = 5
    LR = 1e-3
    
    # Hiperparametreler (Bu değerleri deneme-yanılma ile optimize edebilirsin)
    LAMBDA_EWC = 5000  # Eski görevi koruma gücü
    LAMBDA_CRA = 1.0   # Hizalama gücü

    loaders = get_dataloaders(BATCH_SIZE)
    
    model = CRAModel(num_classes=20).to(device)
    vae = ConvVAE(latent_dim=64).to(device)
    
    opt_model = optim.Adam(model.parameters(), lr=LR)
    opt_vae = optim.Adam(vae.parameters(), lr=LR)
    
    criterion_cls = nn.CrossEntropyLoss()
    criterion_cra = SupConLoss()

    # ==========================
    # TASK 1: MNIST EĞİTİMİ
    # ==========================
    print("\n=== TASK 1 (MNIST) EĞİTİMİ ===")
    model.train()
    vae.train()
    
    for epoch in range(EPOCHS_TASK1):
        total_loss = 0
        for inputs, labels in loaders['task1_train']:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # --- Model Update ---
            opt_model.zero_grad()
            logits, _ = model(inputs)
            loss_cls = criterion_cls(logits, labels)
            loss_cls.backward()
            opt_model.step()
            
            # --- VAE Update ---
            opt_vae.zero_grad()
            recon, mu, logvar = vae(inputs)
            loss_vae = vae_loss_function(recon, inputs, mu, logvar)
            loss_vae.backward()
            opt_vae.step()
            
            total_loss += loss_cls.item()
            
        print(f"Epoch {epoch+1}/{EPOCHS_TASK1} - CLS Loss: {total_loss:.4f}")

    print("Task 1 bitti. Başarı ölçülüyor...")
    acc_t1_before = evaluate(model, loaders['task1_test'], device, "MNIST")

    # ==========================
    # HAZIRLIK: EWC & VAE Dondurma
    # ==========================
    print("\n=== GEÇİŞ HAZIRLIKLARI ===")
    # 1. EWC Fisher Matrisini hesapla (Task 1 üzerinde)
    ewc_handler = EWC(model, loaders['task1_train'], device)
    
    # 2. Eski modelin kopyasını al (Labeling için)
    old_model = copy.deepcopy(model)
    old_model.eval()
    for p in old_model.parameters(): p.requires_grad = False
    
    # 3. VAE'yi dondur (Artık öğrenmeyecek, üretecek)
    vae.eval()
    for p in vae.parameters(): p.requires_grad = False

    # ==========================
    # TASK 2: CIFAR-10 EĞİTİMİ (Hybrid Method)
    # ==========================
    print(f"\n=== TASK 2 (CIFAR) EĞİTİMİ ===")
    print(f"Strateji: EWC (Lambda={LAMBDA_EWC}) + Replay + CRA")
    
    model.train()
    # Optimizer'ı resetle veya yeni task için lr düşür
    opt_model = optim.Adam(model.parameters(), lr=LR) 

    for epoch in range(EPOCHS_TASK2):
        total_loss_epoch = 0
        for inputs_curr, labels_curr in loaders['task2_train']: # CIFAR verisi
            inputs_curr, labels_curr = inputs_curr.to(device), labels_curr.to(device)
            
            # --- 1. Generative Replay ---
            num_replay = inputs_curr.size(0)
            with torch.no_grad():
                inputs_replay = vae.generate(num_replay, device)
                # Eski model bu uydurma resimlere ne diyor?
                logits_replay, _ = old_model(inputs_replay)
                labels_replay = torch.argmax(logits_replay, dim=1)
            
            # --- 2. Verileri Birleştir ---
            all_inputs = torch.cat([inputs_curr, inputs_replay])
            all_labels = torch.cat([labels_curr, labels_replay])
            
            # --- 3. Forward Pass ---
            opt_model.zero_grad()
            logits, projections = model(all_inputs)
            
            # --- 4. Loss Hesaplama ---
            # A) Classification Loss
            loss_cls = criterion_cls(logits, all_labels)
            
            # B) EWC Loss (Unutmama)
            loss_ewc = ewc_handler.penalty(model)
            
            # C) CRA Loss (Hizalama)
            loss_cra = criterion_cra(projections, all_labels)
            
            # Toplam
            loss = loss_cls + (LAMBDA_EWC * loss_ewc) + (LAMBDA_CRA * loss_cra)
            
            loss.backward()
            opt_model.step()
            
            total_loss_epoch += loss.item()
            
        print(f"Epoch {epoch+1}/{EPOCHS_TASK2} - Total Loss: {total_loss_epoch:.4f}")

    # ==========================
    # FİNAL DEĞERLENDİRME
    # ==========================
    print("\n=== SONUÇLAR ===")
    acc_t1_after = evaluate(model, loaders['task1_test'], device, "MNIST (Eski Görev)")
    acc_t2 = evaluate(model, loaders['task2_test'], device, "CIFAR (Yeni Görev)")

    forgetting = acc_t1_before - acc_t1_after
    print(f"\nÖzet:")
    print(f"MNIST Başlangıç Başarısı: %{acc_t1_before:.2f}")
    print(f"MNIST Son Başarı:         %{acc_t1_after:.2f}")
    print(f"Catastrophic Forgetting:  %{forgetting:.2f} (Düşük olması iyidir)")
    print(f"CIFAR Başarısı:           %{acc_t2:.2f}")

    # Rüyaları Görselleştir (Opsiyonel)
    with torch.no_grad():
        dreams = vae.generate(8, device).cpu()
        plt.figure(figsize=(8, 2))
        for i in range(8):
            plt.subplot(1, 8, i+1)
            plt.imshow(dreams[i].permute(1, 2, 0)) # CHW -> HWC
            plt.axis('off')
        plt.title("Modelin Hatirladigi MNIST Verileri")
        plt.show()

if __name__ == "__main__":
    main()