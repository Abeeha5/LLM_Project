set -uo pipefail
ts() { date -Is; }
echo "== $(ts) start msa" >> /kaggle/working/logs/msa.log; echo "start msa"
echo "== $(ts) train msa" >> /kaggle/working/logs/msa.log
/usr/bin/python3 -u /kaggle/working/code/assignment2/scripts/train_lora.py --track msa --out_dir /kaggle/working/runs/lora_r16_n8000_msa --epochs 1 --resume --keep_last_ckpts 1 --n 8000 --time_budget_min 200 >> /kaggle/working/logs/msa.log 2>&1 || { rc=$?; msg="FAILED train msa exit $rc"; echo "== $(ts) $msg" >> /kaggle/working/logs/msa.log; echo "$msg"; exit "$rc"; }
echo "== $(ts) generate-heldout msa" >> /kaggle/working/logs/msa.log
/usr/bin/python3 -u /kaggle/working/code/assignment2/scripts/generate.py --track msa --split heldout --adapter /kaggle/working/runs/lora_r16_n8000_msa/adapter_final --out /kaggle/working/outputs/predictions/heldout/lora_r16_n8000_msa.jsonl >> /kaggle/working/logs/msa.log 2>&1 || { rc=$?; msg="FAILED generate-heldout msa exit $rc"; echo "== $(ts) $msg" >> /kaggle/working/logs/msa.log; echo "$msg"; exit "$rc"; }
echo "== $(ts) generate-dev msa" >> /kaggle/working/logs/msa.log
/usr/bin/python3 -u /kaggle/working/code/assignment2/scripts/generate.py --track msa --split dev --adapter /kaggle/working/runs/lora_r16_n8000_msa/adapter_final --out /kaggle/working/outputs/predictions/dev/lora_r16_n8000_msa.jsonl >> /kaggle/working/logs/msa.log 2>&1 || { rc=$?; msg="FAILED generate-dev msa exit $rc"; echo "== $(ts) $msg" >> /kaggle/working/logs/msa.log; echo "$msg"; exit "$rc"; }
echo "== $(ts) done msa" >> /kaggle/working/logs/msa.log; echo "done msa"
echo "== $(ts) start ajp" >> /kaggle/working/logs/ajp.log; echo "start ajp"
echo "== $(ts) train ajp" >> /kaggle/working/logs/ajp.log
/usr/bin/python3 -u /kaggle/working/code/assignment2/scripts/train_lora.py --track ajp --out_dir /kaggle/working/runs/lora_r16_n8000_ajp --epochs 1 --resume --keep_last_ckpts 1 --n 8000 --time_budget_min 200 >> /kaggle/working/logs/ajp.log 2>&1 || { rc=$?; msg="FAILED train ajp exit $rc"; echo "== $(ts) $msg" >> /kaggle/working/logs/ajp.log; echo "$msg"; exit "$rc"; }
echo "== $(ts) generate-heldout ajp" >> /kaggle/working/logs/ajp.log
/usr/bin/python3 -u /kaggle/working/code/assignment2/scripts/generate.py --track ajp --split heldout --adapter /kaggle/working/runs/lora_r16_n8000_ajp/adapter_final --out /kaggle/working/outputs/predictions/heldout/lora_r16_n8000_ajp.jsonl >> /kaggle/working/logs/ajp.log 2>&1 || { rc=$?; msg="FAILED generate-heldout ajp exit $rc"; echo "== $(ts) $msg" >> /kaggle/working/logs/ajp.log; echo "$msg"; exit "$rc"; }
echo "== $(ts) generate-dev ajp" >> /kaggle/working/logs/ajp.log
/usr/bin/python3 -u /kaggle/working/code/assignment2/scripts/generate.py --track ajp --split dev --adapter /kaggle/working/runs/lora_r16_n8000_ajp/adapter_final --out /kaggle/working/outputs/predictions/dev/lora_r16_n8000_ajp.jsonl >> /kaggle/working/logs/ajp.log 2>&1 || { rc=$?; msg="FAILED generate-dev ajp exit $rc"; echo "== $(ts) $msg" >> /kaggle/working/logs/ajp.log; echo "$msg"; exit "$rc"; }
echo "== $(ts) done ajp" >> /kaggle/working/logs/ajp.log; echo "done ajp"
echo "PIPELINE OK"
