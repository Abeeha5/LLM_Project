set -uo pipefail
ts() { date -Is; }
echo "== $(ts) start en" >> /kaggle/working/logs/en.log; echo "start en"
echo "== $(ts) train en" >> /kaggle/working/logs/en.log
/usr/bin/python3 -u /kaggle/working/code/assignment2/scripts/train_lora.py --track en --out_dir /kaggle/working/runs/lora_r16_n8000_en --epochs 1 --resume --keep_last_ckpts 1 --n 8000 --time_budget_min 200 >> /kaggle/working/logs/en.log 2>&1 || { rc=$?; msg="FAILED train en exit $rc"; echo "== $(ts) $msg" >> /kaggle/working/logs/en.log; echo "$msg"; exit "$rc"; }
echo "== $(ts) generate-heldout en" >> /kaggle/working/logs/en.log
/usr/bin/python3 -u /kaggle/working/code/assignment2/scripts/generate.py --track en --split heldout --adapter /kaggle/working/runs/lora_r16_n8000_en/adapter_final --out /kaggle/working/outputs/predictions/heldout/lora_r16_n8000_en.jsonl >> /kaggle/working/logs/en.log 2>&1 || { rc=$?; msg="FAILED generate-heldout en exit $rc"; echo "== $(ts) $msg" >> /kaggle/working/logs/en.log; echo "$msg"; exit "$rc"; }
echo "== $(ts) generate-dev en" >> /kaggle/working/logs/en.log
/usr/bin/python3 -u /kaggle/working/code/assignment2/scripts/generate.py --track en --split dev --adapter /kaggle/working/runs/lora_r16_n8000_en/adapter_final --out /kaggle/working/outputs/predictions/dev/lora_r16_n8000_en.jsonl >> /kaggle/working/logs/en.log 2>&1 || { rc=$?; msg="FAILED generate-dev en exit $rc"; echo "== $(ts) $msg" >> /kaggle/working/logs/en.log; echo "$msg"; exit "$rc"; }
echo "== $(ts) done en" >> /kaggle/working/logs/en.log; echo "done en"
echo "== $(ts) start arz" >> /kaggle/working/logs/arz.log; echo "start arz"
echo "== $(ts) train arz" >> /kaggle/working/logs/arz.log
/usr/bin/python3 -u /kaggle/working/code/assignment2/scripts/train_lora.py --track arz --out_dir /kaggle/working/runs/lora_r16_n8000_arz --epochs 1 --resume --keep_last_ckpts 1 --n 8000 --time_budget_min 200 >> /kaggle/working/logs/arz.log 2>&1 || { rc=$?; msg="FAILED train arz exit $rc"; echo "== $(ts) $msg" >> /kaggle/working/logs/arz.log; echo "$msg"; exit "$rc"; }
echo "== $(ts) generate-heldout arz" >> /kaggle/working/logs/arz.log
/usr/bin/python3 -u /kaggle/working/code/assignment2/scripts/generate.py --track arz --split heldout --adapter /kaggle/working/runs/lora_r16_n8000_arz/adapter_final --out /kaggle/working/outputs/predictions/heldout/lora_r16_n8000_arz.jsonl >> /kaggle/working/logs/arz.log 2>&1 || { rc=$?; msg="FAILED generate-heldout arz exit $rc"; echo "== $(ts) $msg" >> /kaggle/working/logs/arz.log; echo "$msg"; exit "$rc"; }
echo "== $(ts) generate-dev arz" >> /kaggle/working/logs/arz.log
/usr/bin/python3 -u /kaggle/working/code/assignment2/scripts/generate.py --track arz --split dev --adapter /kaggle/working/runs/lora_r16_n8000_arz/adapter_final --out /kaggle/working/outputs/predictions/dev/lora_r16_n8000_arz.jsonl >> /kaggle/working/logs/arz.log 2>&1 || { rc=$?; msg="FAILED generate-dev arz exit $rc"; echo "== $(ts) $msg" >> /kaggle/working/logs/arz.log; echo "$msg"; exit "$rc"; }
echo "== $(ts) done arz" >> /kaggle/working/logs/arz.log; echo "done arz"
echo "PIPELINE OK"
