#!/usr/bin/env python3
"""
Usage:
  python run_all_experiments.py --dataset MOT17 --data-root /path/to/MOT17
  python run_all_experiments.py --dataset DanceTrack --data-root /path/to/DanceTrack
  python run_all_experiments.py --dataset MOT17 --data-root /data/MOT17 --exp 1 4 7
  python run_all_experiments.py --dataset MOT17 --data-root /data/MOT17 --device cuda
"""

import sys, os, argparse, time
import torch, numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from diffutrack.experiments import (
    ExperimentConfig,
    experiment_main_comparison,
    experiment_component_ablation,
    experiment_output_strategy,
    experiment_gamma_sensitivity,
    experiment_nli_bucketing,
    experiment_uncertainty_coverage,
    experiment_ddim_steps,
    experiment_fallback_stats,
    experiment_identity_failures,
    experiment_runtime,
)
from diffutrack.visualize import (
    plot_concept_comparison, plot_tpcl_decay, plot_nli_bucketing,
    plot_coverage_curve, plot_ddim_sensitivity, plot_attention_heatmap,
    plot_diffusion_process,
)


def main():
    parser = argparse.ArgumentParser(description="DiffuTrack Full Experiment Suite")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset name: MOT17 / MOT20 / DanceTrack")
    parser.add_argument("--data-root", type=str, required=True,
                        help="Path to dataset root directory")
    parser.add_argument("--train-split", type=str, default="train",
                        help="Split to use for training (default: train)")
    parser.add_argument("--eval-split", type=str, default="train",
                        help="Split to use for evaluation (default: train)")
    parser.add_argument("--exp", nargs="*", type=int, default=None,
                        help="Specific experiment numbers to run (default: all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device: cpu / cuda / cuda:0")
    parser.add_argument("--fast", action="store_true",
                        help="Use smaller model for faster experiments")
    parser.add_argument("--mdm-epochs", type=int, default=50)
    parser.add_argument("--tpcl-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    fig_dir = os.path.join(args.output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    config = ExperimentConfig(
        seed=args.seed,
        fast_mode=args.fast,
        dataset_root=args.data_root,
        dataset_name=args.dataset,
        train_split=args.train_split,
        eval_split=args.eval_split,
        device=args.device,
        mdm_epochs=args.mdm_epochs,
        tpcl_epochs=args.tpcl_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    print(f"\n{'=' * 60}")
    print(f"  DiffuTrack — Full Experiment Suite")
    print(f"  Dataset: {args.dataset} @ {args.data_root}")
    print(f"  Device: {args.device}")
    print(f"{'=' * 60}")

    run_all = args.exp is None
    exps = set(args.exp or [])
    results = {}
    t0 = time.time()

    plot_concept_comparison(fig_dir)
    plot_tpcl_decay(fig_dir, gamma=config.gamma)

    if run_all or 1 in exps:
        results["1"] = experiment_main_comparison(config)
    if run_all or 2 in exps:
        results["2"] = experiment_component_ablation(config, num_seeds=3)
    if run_all or 3 in exps:
        results["3"] = experiment_output_strategy(config, num_seeds=3)
    if run_all or 4 in exps:
        results["4"] = experiment_gamma_sensitivity(config)
    if run_all or 5 in exps:
        results["5"] = experiment_nli_bucketing(config)
        plot_nli_bucketing(results["5"], fig_dir)
    if run_all or 6 in exps:
        results["6"] = experiment_uncertainty_coverage(config)
        plot_coverage_curve(results["6"], fig_dir)
    if run_all or 7 in exps:
        results["7"] = experiment_ddim_steps(config)
        plot_ddim_sensitivity(results["7"], fig_dir)
    if run_all or 8 in exps:
        results["8"] = experiment_fallback_stats(config)
    if run_all or 9 in exps:
        results["9"] = experiment_identity_failures(config)
    if run_all or 10 in exps:
        results["10"] = experiment_runtime(config)

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  Done in {elapsed:.1f}s. Figures: {os.path.abspath(fig_dir)}")
    figs = sorted(f for f in os.listdir(fig_dir) if f.endswith(".png"))
    for f in figs:
        print(f"    {f}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
