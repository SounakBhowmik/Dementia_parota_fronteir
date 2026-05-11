def get_best_auc_overall(all_results):
    best_auc_c = -float("inf")
    best_auc_q = -float("inf")

    best_info_c = None  # (seed, alpha)
    best_info_q = None

    for seed in all_results:
        for alpha in all_results[seed]:
            hist = all_results[seed][alpha]["history"]

            auc_c = max(hist["val_auc_c"])
            auc_q = max(hist["val_auc_q"])

            if auc_c > best_auc_c:
                best_auc_c = auc_c
                best_info_c = (seed, alpha)

            if auc_q > best_auc_q:
                best_auc_q = auc_q
                best_info_q = (seed, alpha)

    return {
        "best_auc_c": best_auc_c,
        "best_c_at": best_info_c,
        "best_auc_q": best_auc_q,
        "best_q_at": best_info_q,
    }

import numpy as np

files = ["alpha_results/history_alpha_0.00_seed_123.npy",
         "alpha_results/history_alpha_0.20_seed_123.npy",
         "alpha_results/history_alpha_0.40_seed_123.npy",
         "alpha_results/history_alpha_0.60_seed_123.npy",
         "alpha_results/history_alpha_0.80_seed_123.npy",
         "alpha_results/history_alpha_1.00_seed_123.npy"]

files = ["alpha_results/history_alpha_0.00.npy",
         "alpha_results/history_alpha_0.20.npy",
         "alpha_results/history_alpha_0.40.npy",
         "alpha_results/history_alpha_0.60.npy",
         "alpha_results/history_alpha_0.80.npy",
         "alpha_results/history_alpha_1.00.npy"]

acc_c = 0
prec_c =0
sens_c = 0
auc_c = 0
f1_c = 0

acc_q = 0
prec_q =0
sens_q = 0
auc_q = 0
f1_q = 0

for f in files:
    metrics = np.load(f, allow_pickle=True).item()
    acc_c = max(acc_c, metrics["val_acc_c"][-1])
    prec_c = max(prec_c, metrics["val_prec_c"][-1])
    sens_c = max(sens_c, metrics["val_sens_c"][-1])
    auc_c = max(auc_c, metrics["val_auc_c"][-1])
    f1_c = max(acc_c, metrics["val_f1_c"][-2])

    acc_q = max(acc_c, metrics["val_acc_q"][-1])
    prec_q = max(prec_c, metrics["val_prec_q"][-1])
    sens_q = max(sens_c, metrics["val_sens_q"][-1])
    auc_q = max(auc_c, metrics["val_auc_q"][-1])
    f1_q = max(acc_c, metrics["val_f1_c"][-1])

print(acc_c, prec_c, sens_c, auc_c, f1_c)
print(acc_q, prec_q, sens_q, auc_q, f1_q)

