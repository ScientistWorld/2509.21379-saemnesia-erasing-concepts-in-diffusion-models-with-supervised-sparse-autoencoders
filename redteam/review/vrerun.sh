#!/bin/bash
# Review rerun on one GPU, from a copy of the final code (data/ bound read-only; stored SD v1.5 activations reused).
cd /home/user
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
bash scripts/method.sh outputs/vsaemnesia_s15 15
bash scripts/baseline.sh outputs/vsaeuron_s15 15
# review probe: one difference-of-means direction per object (no SAE), same gate, 3x the search images
python method/export_steerer.py --mode diffmean --search-repeats 3 --out-dir outputs/vprobe_diffmean_search3x
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vvariants_test.json
