import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
import numpy as np
import pennylane as qml
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import matplotlib.pyplot as plt
import os
from Logger import *
from DualHead import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def pretrain_backbone_classical(model, train_loader, val_loader, epochs=5, lr=1e-4):
    model = model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(epochs):
        total_loss = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device).float().view(-1,1)
            optimizer.zero_grad()
            logits = model.classical_head(model.backbone(x))
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        log(f"Pretrain Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}")
    torch.save(model.backbone.state_dict(), "backbone.pt")
    log("Pretraining complete. Backbone saved as backbone.pt")


def load_and_freeze_backbone(model):
    model.backbone.load_state_dict(torch.load("backbone.pt"))
    for name, param in model.backbone.named_parameters():
        if (name.startswith("conv1") or name.startswith("bn1") or
            name.startswith("layer1") or name.startswith("layer2") or name.startswith("layer3")):
            param.requires_grad = False
        else:
            param.requires_grad = True

def initialize_heads(model):
    model.classical_head = ClassicalHeadB()  # new, randomly initialized
    model.quantum_head = QuantumHead()      # new QNN

def joint_loss(logits_c, logits_q, targets, alpha):
    criterion = nn.BCEWithLogitsLoss()
    loss_c = criterion(logits_c, targets)
    loss_q = criterion(logits_q, targets)
    loss = alpha * loss_c + (1 - alpha) * loss_q
    return loss, loss_c.item(), loss_q.item()


def train_one_epoch(model, loader, optimizer, alpha):
    model.train()
    total_loss, total_lc, total_lq = 0,0,0
    for x,y in loader:
        x = x.to(device)
        y = y.to(device).float().view(-1,1)
        optimizer.zero_grad()
        logits_c, logits_q = model(x)
        loss, lc, lq = joint_loss(logits_c, logits_q, y, alpha)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_lc += lc
        total_lq += lq
    n = len(loader)
    return total_loss/n, total_lc/n, total_lq/n

@torch.no_grad()
def validate_one_epoch(model, loader, alpha):
    model.eval()
    total_loss, total_lc, total_lq = 0,0,0
    for x,y in loader:
        x = x.to(device)
        y = y.to(device).float().view(-1,1)
        logits_c, logits_q = model(x)
        loss, lc, lq = joint_loss(logits_c, logits_q, y, alpha)
        total_loss += loss.item()
        total_lc += lc
        total_lq += lq
    n = len(loader)
    return total_loss/n, total_lc/n, total_lq/n


@torch.no_grad()
def validate_one_epoch_with_metrics(model, loader, alpha):
    model.eval()
    total_loss, total_lc, total_lq = 0, 0, 0

    all_targets = []
    all_preds_c = []
    all_preds_q = []
    all_preds_ensemble = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device).float().view(-1, 1)

        logits_c, logits_q = model(x)
        loss, lc, lq = joint_loss(
            logits_c, logits_q, y, alpha= alpha  # dummy alpha for logging
        )

        total_loss += loss.item()
        total_lc += lc
        total_lq += lq

        all_targets.append(y.cpu())
        all_preds_c.append(torch.sigmoid(logits_c).cpu())
        all_preds_q.append(torch.sigmoid(logits_q).cpu())
        all_preds_ensemble.append(torch.sigmoid(torch.max(logits_c.cpu(), logits_q.cpu())))

    # Concatenate
    targets = torch.cat(all_targets).numpy().ravel()
    probs_c = torch.cat(all_preds_c).numpy().ravel()
    probs_q = torch.cat(all_preds_q).numpy().ravel()
    probs_ensemble = torch.cat(all_preds_ensemble).numpy().ravel()

    # Binary predictions
    preds_c = (probs_c >= 0.5).astype(int)
    preds_q = (probs_q >= 0.5).astype(int)
    preds_ensemble = (probs_ensemble >= 0.5).astype(int)

    # --- AUC ---
    auc_c = roc_auc_score(targets, probs_c)
    auc_q = roc_auc_score(targets, probs_q)
    auc_ensemble = roc_auc_score(targets, probs_ensemble)

    # --- Classical metrics ---
    acc_c  = accuracy_score(targets, preds_c)
    prec_c = precision_score(targets, preds_c, zero_division=0)
    sens_c = recall_score(targets, preds_c, zero_division=0)  # sensitivity
    f1_c   = f1_score(targets, preds_c, zero_division=0)

    # --- Quantum metrics ---
    acc_q  = accuracy_score(targets, preds_q)
    prec_q = precision_score(targets, preds_q, zero_division=0)
    sens_q = recall_score(targets, preds_q, zero_division=0)
    f1_q   = f1_score(targets, preds_q, zero_division=0)

    # --- Ensemble metrics ---
    acc_ensemble = accuracy_score(targets, preds_ensemble)
    prec_ensemble = precision_score(targets, preds_ensemble, zero_division=0)
    sens_ensemble = recall_score(targets, preds_ensemble, zero_division=0)
    f1_ensemble = f1_score(targets, preds_ensemble, zero_division=0)


    n = len(loader)

    return {
        "loss": total_loss / n,
        "loss_c": total_lc / n,
        "loss_q": total_lq / n,

        "auc_c": auc_c,
        "acc_c": acc_c,
        "prec_c": prec_c,
        "sens_c": sens_c,
        "f1_c": f1_c,

        "auc_q": auc_q,
        "acc_q": acc_q,
        "prec_q": prec_q,
        "sens_q": sens_q,
        "f1_q": f1_q,

        "acc_ensemble": acc_ensemble,
        "prec_ensemble": prec_ensemble,
        "sens_ensemble": sens_ensemble,
        "f1_ensemble": f1_ensemble,
        "auc_ensemble": auc_ensemble
    }

def alpha_sweep_training_with_metrics(model, train_loader, val_loader, alphas, epochs=10, lr=1e-4):
    results = {}

    # Create output folder
    os.makedirs("alpha_results", exist_ok=True)

    for alpha in alphas:
        log(f"\n==== Training for alpha={alpha:.2f} ====")
        model_alpha = deepcopy(model).to(device)
        # optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model_alpha.parameters()), lr=lr)
        optimizer = torch.optim.Adam(model_alpha.parameters(), lr=lr)

        history = {"train_loss":[], "train_lc":[], "train_lq":[],
                   "val_loss":[], "val_lc":[], "val_lq":[],
                   "val_auc_c":[], "val_auc_q":[],
                   "val_acc_c":[], "val_acc_q":[],
                   "val_prec_c":[], "val_prec_q":[],
                   "val_sens_c":[], "val_sens_q":[],
                   "val_f1_c":[], "val_f1_q":[],

                   "val_acc_ensemble":[], "val_prec_ensemble":[],
                   "val_sens_ensemble":[], "val_f1_ensemble":[],
                   "val_auc_ensemble":[]}

        for epoch in range(epochs):
            # Train
            tl, tlc, tlq = train_one_epoch(model_alpha, train_loader, optimizer, alpha)


            # Save metrics
            history["train_loss"].append(tl)
            history["train_lc"].append(tlc)
            history["train_lq"].append(tlq)

            if epoch==0 or (epoch+1)%10 == 0: # log every 5 epochs
                # Validate + compute AUC
                val_metrics = validate_one_epoch_with_metrics(model_alpha, val_loader, alpha)
                history["val_loss"].append(val_metrics["loss"])
                history["val_lc"].append(val_metrics["loss_c"])
                history["val_lq"].append(val_metrics["loss_q"])

                history["val_auc_c"].append(val_metrics["auc_c"])
                history["val_auc_q"].append(val_metrics["auc_q"])
                history["val_auc_ensemble"].append(val_metrics["auc_ensemble"])

                history["val_acc_c"].append(val_metrics["acc_c"])
                history["val_acc_q"].append(val_metrics["acc_q"])
                history["val_acc_ensemble"].append(val_metrics["acc_ensemble"])

                history["val_prec_c"].append(val_metrics["prec_c"])
                history["val_prec_q"].append(val_metrics["prec_q"])
                history["val_prec_ensemble"].append(val_metrics["prec_ensemble"])

                history["val_sens_c"].append(val_metrics["sens_c"])
                history["val_sens_q"].append(val_metrics["sens_q"])
                history["val_sens_ensemble"].append(val_metrics["sens_ensemble"])

                history["val_f1_c"].append(val_metrics["f1_c"])
                history["val_f1_q"].append(val_metrics["f1_q"])
                history["val_f1_ensemble"].append(val_metrics["f1_ensemble"])

            log(f"Epoch {epoch+1}: Train L={tl:.4f} (Lc={tlc:.4f}, Lq={tlq:.4f}) | "
                  f"Val L={val_metrics["loss"]:.4f} | ACC E={val_metrics["acc_ensemble"]:.4f}")

        # Save model and history
        torch.save(model_alpha.state_dict(), f"alpha_results/model_alpha_{alpha:.2f}.pt")
        np.save(f"alpha_results/history_alpha_{alpha:.2f}.npy", history)

        results[alpha] = {"model": model_alpha, "history": history}
    return results


def plot_metrics(results, alphas):
    val_loss_c = []
    val_loss_q = []
    val_auc_c = []
    val_auc_q = []

    for alpha in alphas:
        hist = results[alpha]["history"]
        val_loss_c.append(hist["val_lc"][-1])
        val_loss_q.append(hist["val_lq"][-1])
        val_auc_c.append(hist["val_auc_c"][-1])
        val_auc_q.append(hist["val_auc_q"][-1])

    # Plot Loss
    plt.figure(figsize=(8,5))
    plt.plot(alphas, val_loss_c, label="Val Loss Classical")
    plt.plot(alphas, val_loss_q, label="Val Loss Quantum")
    plt.xlabel("Alpha")
    plt.ylabel("Loss")
    plt.title("Validation Loss vs Alpha")
    plt.legend()
    plt.grid(True)
    plt.savefig("alpha_results/val_loss_vs_alpha.png")
    plt.show()

    # Plot AUC
    plt.figure(figsize=(8,5))
    plt.plot(alphas, val_auc_c, label="AUC Classical")
    plt.plot(alphas, val_auc_q, label="AUC Quantum")
    plt.xlabel("Alpha")
    plt.ylabel("AUC")
    plt.title("Validation AUC vs Alpha")
    plt.legend()
    plt.grid(True)
    plt.savefig("alpha_results/val_auc_vs_alpha.png")
    plt.show()

def plot_mean_std(all_results, alphas, metric="val_auc_c", save_dir="alpha_results/plots"):
    os.makedirs(save_dir, exist_ok=True)

    mean_vals = []
    std_vals = []

    for alpha in alphas:
        values = [all_results[seed][alpha]["history"][metric][-1]
                  for seed in all_results]
        mean_vals.append(np.mean(values))
        std_vals.append(np.std(values))

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        alphas,
        mean_vals,
        yerr=std_vals,
        fmt='-o',
        capsize=5,
        linewidth=2
    )
    plt.xlabel(r"$\alpha$", fontsize=12)
    plt.ylabel(metric.replace("_", " ").title(), fontsize=12)
    plt.title(f"{metric} vs α (mean ± std over seeds)", fontsize=13)
    plt.grid(True, alpha=0.3)

    # Save before showing
    save_path = os.path.join(save_dir, f"{metric}_vs_alpha.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    # plt.show()

    log(f"Saved plot to: {save_path}")