# Adapted from HepatoAI-Lab/SCOPE for RECAP. See NOTICE.
"""Research CLI for RECAP."""

import argparse


def main():
    parser = argparse.ArgumentParser(
        prog="recap-rfs", description="Preoperative recurrence-free survival research tools"
    )
    sub = parser.add_subparsers(dest="operation", required=True)
    build = sub.add_parser("manifest", help="Join images, cohort and training slides")
    build.add_argument("--mri", required=True)
    build.add_argument("--cohort", required=True)
    build.add_argument("--slides", help="Omit for an MRI-only baseline")
    fit = sub.add_parser("train", help="Fit on the train split only")
    fit.add_argument("--config", default="configs/recap.yaml")
    fit.add_argument("--alignment", choices=["paired", "none", "shuffled"], default="paired")
    predict = sub.add_parser("predict", help="Preoperative inference")
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--mars-repo")
    predict.add_argument("--batch-size", type=int, default=1)
    for command in (fit, predict):
        command.add_argument("--manifest", required=True)
        command.add_argument("--device", default="cpu")
        command.add_argument("--mri-only", action="store_true", help="Skip the clinical Cox model")
    ev = sub.add_parser("evaluate", help="Compare saved scores with held-out survival")
    ev.add_argument("--predictions", required=True)
    ev.add_argument("--followup", required=True)
    ev.add_argument("--windows", help="CSV with centre-specific AUC and curve limits in months")
    ev.add_argument("--months", type=int, nargs="+", default=[12, 24, 36, 48, 60])
    ev.add_argument("--min-controls", type=int, default=10)
    for command in (predict, ev):
        command.add_argument("--split", choices=["val", "test", "external"])
    demo = sub.add_parser("demo", help="Run a CPU smoke test with random tensors")
    for command in (fit, predict, ev, build, demo):
        command.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.operation == "manifest":
        from .preprocessing.manifest import build_patient_manifest

        build_patient_manifest(args.mri, args.cohort, args.slides, args.out)
    elif args.operation == "train":
        from .training.engine import train

        print(
            train(args.manifest, args.config, args.out, args.device, args.alignment, not args.mri_only)
        )
    elif args.operation == "predict":
        from .predict import predict as apply_model

        apply_model(
            args.manifest,
            args.checkpoint,
            args.out,
            args.split,
            args.device,
            args.mri_only,
            args.mars_repo,
            args.batch_size,
        )
    elif args.operation == "evaluate":
        from .evaluation.survival import evaluate

        evaluate(
            args.predictions,
            args.followup,
            args.out,
            args.split,
            args.months,
            args.min_controls,
            args.windows,
        )
    elif args.operation == "demo":
        from .demo import run_demo

        run_demo(args.out)


if __name__ == "__main__":
    main()
