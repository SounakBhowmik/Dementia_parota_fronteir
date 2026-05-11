from data.split import build_patient_index, patient_wise_split
from data.loaders import create_dataloaders
from Utils_train import *
from Logger import *
import os

if __name__ == '__main__':

    num_epochs_bb = 40
    num_epochs_train = 80
    alphas = np.arange(0.0, 1.2, 0.1)
    seeds = [42, 123, 651]
    results_dir = "alpha_results_Ensemble_on"
    os.makedirs(results_dir, exist_ok=True)
    '''
        # For sanity test
        # Comment out during actual experiment
    '''
    num_epochs_bb = 1
    num_epochs_train = 1
    alphas = np.arange(0.0, 1.5, 0.5)
    seeds = [43]


    all_results = {}
    patient_dict = build_patient_index("Dataset")

    train_samples, val_samples = patient_wise_split(
        patient_dict,
        seed=158 # We fix the train test val split at the beginning of the experiemnt and never change it
    )

    train_loader, val_loader = create_dataloaders(
        train_samples,
        val_samples
    )

    for run_idx, seed in enumerate(seeds):

        log(f"\n===== Run {run_idx + 1} with seed {seed} =====")
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # Instantiate model
        model = DualHeadModel().to(device)

        # Step 1: Pretrain backbone + Classical Head A
        pretrain_backbone_classical(model, train_loader, val_loader, epochs=num_epochs_bb, lr=1e-4)

        # Step 2-3: Load backbone & freeze till layer2
        load_and_freeze_backbone(model)

        # Step 4: Initialize Classical Head B + Quantum Head
        initialize_heads(model)

        # Step 5-7: α-sweep with metrics
        results = alpha_sweep_training_with_metrics(model, train_loader, val_loader, alphas, epochs=num_epochs_train, lr=1e-4)

        # Save results for this seed
        all_results[seed] = results
        # torch.save(results, f"alpha_results/all_results_seed_{seed}.pt")
        for alpha in results:
            torch.save(results[alpha]["model"].state_dict(),
                       f"{results_dir}/model_alpha_{alpha:.2f}_seed_{seed}.pt")
            np.save(f"{results_dir}/history_alpha_{alpha:.2f}_seed_{seed}.npy", results[alpha]["history"])



    plot_mean_std(all_results, alphas, metric="val_loss", save_dir=f"{results_dir}/plots")
    plot_mean_std(all_results, alphas, metric="val_auc_c", save_dir=f"{results_dir}/plots")
    plot_mean_std(all_results, alphas, metric="val_auc_q", save_dir=f"{results_dir}/plots")
    plot_mean_std(all_results, alphas, metric="val_auc_ensemble", save_dir=f"{results_dir}/plots")
