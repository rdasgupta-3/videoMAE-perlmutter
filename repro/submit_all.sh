#!/bin/bash
# submit_all.sh: submit every job once, linked together, then walk away.
#
#   J1  eval      authors' fine-tuned model             1 node   0.5 h  (debug)   Layer 1
#   J2  finetune  authors' pretrained model             1 node   4.5 h            Layer 2
#   J3  pretrain  from scratch                          2 nodes  11 h             Layer 3
#   J4  finetune  OUR pretrained model  (after J3)      2 nodes  7 h              Layer 3
#   J5  eval      OUR fine-tuned model  (after J4)      1 node   0.75 h  only if J4 ran out of time
#
# Run from the repro folder:   bash submit_all.sh
# Optional email when each job ends or fails:   EMAIL=you@example.edu bash submit_all.sh
cd "$(dirname "$0")" || exit 1
mkdir -p logs

MAIL=()
if [ -n "$EMAIL" ]; then MAIL=(--mail-type=END,FAIL --mail-user="$EMAIL"); fi

# The most each job can use (nodes x time limit). Jobs that finish early use less.
cat <<'EOF'
Plan (maximum node-hours if every job runs to its time limit):
  J1 eval authors' fine-tuned model     1 node  x 0.5 h  =  0.5
  J2 fine-tune authors' pretrained      1 node  x 4.5 h  =  4.5
  J3 pretrain from scratch              2 nodes x 11 h   = 22
  J4 fine-tune our model (after J3)     2 nodes x 7 h    = 14
  J5 eval our model (after J4, if needed) 1 node x 0.75 h  =  0.75
  TOTAL MAXIMUM                                           = 41.75 node-hours
Check you have at least this much left on iris.nersc.gov (project m4431, your user row).
EOF
read -r -p "Submit all 5 jobs now? (y/n) " ok
[ "$ok" = "y" ] || { echo "Nothing submitted."; exit 0; }

J1=$(sbatch --parsable "${MAIL[@]}" eval.sbatch)
J2=$(sbatch --parsable "${MAIL[@]}" -N 1 -t 04:30:00 \
       --export=ALL,TAG=authors_pretrain finetune.sbatch)
J3=$(sbatch --parsable "${MAIL[@]}" -N 2 -t 11:00:00 pretrain.sbatch)
J4=$(sbatch --parsable "${MAIL[@]}" -N 2 -t 07:00:00 --dependency=afterany:"$J3" \
       --export=ALL,TAG=own_pretrain,INIT=latest:pretrain_main finetune.sbatch)
J5=$(sbatch --parsable "${MAIL[@]}" -N 1 -q regular -t 00:45:00 --dependency=afterany:"$J4" \
       --export=ALL,TAG=own_finetune,CKPT=latest:finetune_own_pretrain,SKIP_IF_DONE=finetune_own_pretrain \
       eval.sbatch)

echo "Submitted: J1=$J1 J2=$J2 J3=$J3 J4=$J4 J5=$J5"
echo "$J1 $J2 $J3 $J4 $J5" > logs/job_ids.txt
echo "Check progress any time with:  squeue -u \$USER"
echo "When everything is done:       bash final_report.sh | tee final_report.txt"
