import os
import subprocess
import time
# from our_utils import plt_compare

# model = "EVA100"
model = "bicycle"

command1 = (f'python train.py -s ../data/{model} -m ./output/{model} '
            f' --eval  --densification_interval 500  --optimizer_type default --grad_abs_thresh 0.0012')
start = time.time()
result = subprocess.run(command1, shell=True)
if result.returncode != 0:
    exit(1)
end = time.time()
cost = end - start
command2 = f'python render.py -m ./output/{model} --skip_train --quiet'
subprocess.run(command2, shell=True)
command3 = f'python metrics.py -m ./output/{model}'
result = subprocess.run(command3, shell=True, capture_output=True, text=True, encoding='utf-8')
with open(rf"./output/{model}_metric.txt", "a", encoding="UTF-8") as rec:
    rec.write(f"{model}\n")
    rec.write(f"{cost}\n")
    rec.write(result.stdout)
    rec.write("\n")
print("============down===========")
# plt_compare("{model}", "./output")
# time.sleep(60)
