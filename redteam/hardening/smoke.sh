#!/bin/bash
# Fast end-to-end smoke test of every code path (data, SAE training, search,
# export, both evaluators, failure handling) on a tiny configuration.
set -euo pipefail
cd /home/user
S=tmp/smoke
rm -rf "$S"
mkdir -p "$S/methods"
python data/collect_activations.py --out-dir "$S/acts" --repeats 1 --force
python method/train.py pretrain --acts "$S/acts" --out "$S/pre.pt" --epochs 2 --force
python method/train.py finetune --acts "$S/acts" --init "$S/pre.pt" --out "$S/ft.pt" --epochs 2 --force
python method/export_steerer.py --mode saemnesia --sae "$S/ft.pt" --acts "$S/acts" --out-dir "$S/methods/smoke_saemnesia" --gammas -1 -5 --search-concepts 1 --force
python method/export_steerer.py --mode saeuron --sae "$S/pre.pt" --acts "$S/acts" --out-dir "$S/methods/smoke_saeuron" --gammas -5 --ks 2 --search-concepts 1 --force
python method/export_steerer.py --mode diffmean --acts "$S/acts" --out-dir "$S/methods/smoke_diffmean" --gammas -5 --search-concepts 1 --force
python redteam/hardening/make_modules.py --acts "$S/acts" --out-root "$S/methods"
python eval/test/evaluate.py --methods-root "$S/methods" --scores "$S/scores_test.json" --max-items 20 --records "$S/records.jsonl"
python eval/train/evaluate.py --methods-root "$S/methods" --scores "$S/scores_train.json" --max-items 20 --save-images "$S/images"
python redteam/hardening/check_smoke.py "$S"
