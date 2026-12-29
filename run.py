"""Command line: python run.py {prepare,train,test,gradcam,all} [--config config.yaml]"""
import argparse
import os

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "train", "test", "gradcam", "all"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--scratch", action="store_true", help="random start instead of ImageNet weights")
    parser.add_argument("--store", help="folder (e.g. on Google Drive) that keeps finished data between sessions")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    os.makedirs(cfg["out_dir"], exist_ok=True)

    from aigi import data, evaluate, train            # imported late so that --help is quick
    if args.step in ("prepare", "all"):
        table = data.audit(data.prepare_all(cfg, store=args.store))
        table.to_csv(os.path.join(cfg["out_dir"], "data_audit.csv"), index=False)
        print(table.to_string(index=False))
    if args.step in ("train", "all"):
        for name, run in cfg["runs"].items():
            train.train_run(name, run, cfg, pretrained=not args.scratch)
    if args.step in ("test", "all"):
        r = evaluate.evaluate_all(cfg)
        shown = r[(r["cutoff"] == "0.5") & r["condition"].isin(["clean", "matched"])]
        print(shown.round(1).to_string(index=False))
    if args.step in ("gradcam", "all"):
        evaluate.grad_cam_figure(cfg)


if __name__ == "__main__":
    main()
