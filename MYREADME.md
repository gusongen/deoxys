# 3D Mouse Teleoperation
```
root_path='/home/tars/robot-control-ws/deoxys_control'
cd root_path
```

## Run script
```
./data_collection.sh
```

## Change the task:
```
TASK="box_on_shelf_2"  # line 3 in data_collection.sh
```

## Main page
![alt text](image.png)

Steps:
1. press [1]: initialize the franka and gripper
2. Execute in the loop: \
    press [2]: set zero \
    press [3]: start teleoperation and data collection \
    press [4]: stop collection and save data

You can find the collected data in “/home/tars/franka_data_collection“


# Process your data:
```
python process_franka_data.py --task="box_on_shelf_2" --vis (store_true)
```


You can find the processed data in “/home/tars/franka_data_process”