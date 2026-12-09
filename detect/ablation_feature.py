from pathlib import Path
from detector import CombinedDataset, final_adversarial_training


def run_feature_ablation():
    import argparse
    parser = argparse.ArgumentParser(description="Run OnionProbe feature ablations")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--split_manifest", help="CSV with ip_port and split columns")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--normal_gen", required=True)
    parser.add_argument("--malicious_gen", required=True)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--disc_lr", type=float, default=5e-5)
    parser.add_argument("--gen_lr", type=float, default=5e-4)
    parser.add_argument("--adv_weight", type=float, default=1.0)
    parser.add_argument("--real_normal_ratio", type=float, default=0.8)
    parser.add_argument("--real_malicious_ratio", type=float, default=0.2)
    args = parser.parse_args()


    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset = CombinedDataset(args.data_dir, args.split_manifest)
    modalities = ("set_feature", "time_feature", "bandwidth_feature")
    variants = [("full", modalities)] + [
        (f"without_{name}", tuple(feature for feature in modalities if feature != name))
        for name in modalities
    ]
    results = []
    for name, features in variants:
        metrics = final_adversarial_training(
            args.data_dir, args.normal_gen, args.malicious_gen,
            output_dir=output / name, dataset=dataset, enabled_features=features,
            epochs=args.epochs, batch_size=args.batch_size, disc_lr=args.disc_lr,
            gen_lr=args.gen_lr, adv_weight=args.adv_weight,
            real_normal_ratio=args.real_normal_ratio, real_malicious_ratio=args.real_malicious_ratio
        )
        results.append({"name": name, "metrics": metrics})
    table_path = output / "feature_ablation.txt"

    with open(table_path, 'w', encoding='utf-8') as f:
        f.write("Feature Ablation Experiment Results\n")
        f.write("="*100 + "\n")
        f.write(f"{'Experiment':<25} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1 Score':<10} {'AUC':<10}\n")
        f.write("-" * 100 + "\n")

        for res in results:
            m = res['metrics']
            f.write(f"{res['name']:<25} {m['accuracy']:<10.4f} {m['precision']:<10.4f} {m['recall']:<10.4f} {m['f1']:<10.4f} {m['auc']:<10.4f}\n")
        f.write("="*100 + "\n")

    print(f"\nAll experiments completed. Results saved to {table_path}")

if __name__ == "__main__":
    run_feature_ablation()
