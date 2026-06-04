import os
import subprocess
import time

m360 = 1
tat = 1
db = 1


if m360:
    if  os.path.exists(f"./gsoutput/bicycle"):
        command2 = f'python run_time_render.py -m ./gsoutput/bicycle --skip_train --quiet --method ours'
        subprocess.run(command2, shell=True)
        print("============down===========")
        time.sleep(30)

    if  os.path.exists(f"./gsoutput/flowers"):
        command2 = f'python run_time_render.py -m ./gsoutput/flowers --skip_train --quiet --method ours'
        subprocess.run(command2, shell=True)
        print("============down===========")
        time.sleep(30)

    if  os.path.exists(f"./gsoutput/garden"):
        command2 = f'python run_time_render.py -m ./gsoutput/garden --skip_train --quiet --method ours'
        subprocess.run(command2, shell=True)
        print("============down===========")
        time.sleep(30)

    if  os.path.exists(f"./gsoutput/stump"):
        command2 = f'python run_time_render.py -m ./gsoutput/stump --skip_train --quiet --method ours'
        subprocess.run(command2, shell=True)
        print("============down===========")
        time.sleep(30)

    if  os.path.exists(f"./gsoutput/treehill"):
        command2 = f'python run_time_render.py -m ./gsoutput/treehill --skip_train --quiet --method ours'
        subprocess.run(command2, shell=True)
        print("============down===========")
        time.sleep(30)

    if  os.path.exists(f"./gsoutput/room"):
        command2 = f'python run_time_render.py -m ./gsoutput/room --skip_train --quiet --method ours'
        subprocess.run(command2, shell=True)
        print("============down===========")
        time.sleep(30)

    if  os.path.exists(f"./gsoutput/counter"):
        command2 = f'python run_time_render.py -m ./gsoutput/counter --skip_train --quiet --method ours'
        subprocess.run(command2, shell=True)
        print("============down===========")
        time.sleep(30)

    if  os.path.exists(f"./gsoutput/kitchen"):
        command2 = f'python run_time_render.py -m ./gsoutput/kitchen --skip_train --quiet --method ours'
        subprocess.run(command2, shell=True)
        print("============down===========")
        time.sleep(30)

    if  os.path.exists(f"./gsoutput/bonsai"):
        command2 = f'python run_time_render.py -m ./gsoutput/bonsai --skip_train --quiet --method ours'
        subprocess.run(command2, shell=True)
        print("============down===========")
        time.sleep(30)

if tat:
    if  os.path.exists(f"./gsoutput/truck"):
        command2 = f'python run_time_render.py -m ./gsoutput/truck --skip_train --quiet --method ours --mult 0.7 '
        subprocess.run(command2, shell=True)
        print("============down===========")
        time.sleep(30)

    if  os.path.exists(f"./gsoutput/train"):
        command2 = f'python run_time_render.py -m ./gsoutput/train --skip_train --quiet --method ours --mult 0.7 '
        subprocess.run(command2, shell=True)
        print("============down===========")
        time.sleep(30)

if db:
    if  os.path.exists(f"./gsoutput/playroom"):
        command2 = f'python run_time_render.py -m ./gsoutput/playroom --skip_train --quiet --method ours --mult 0.7 '
        subprocess.run(command2, shell=True)
        print("============down===========")
        time.sleep(30)

    if  os.path.exists(f"./gsoutput/drjohnson"):
        command2 = f'python run_time_render.py -m ./gsoutput/drjohnson --skip_train --quiet --method ours --mult 0.7 '
        subprocess.run(command2, shell=True)
        print("============down===========")
        time.sleep(30)
