#!/bin/bash
# ================== 配置区域 ==================
TASK="box_on_shelf_2"  # 在这里定义任务名称
FRANKA_CTRL_DIR="/home/tars/robot-control-ws/deoxys_control/deoxys"
# 数据存储路径
DATA_DIR="/home/tars/franka_data_collection/${TASK}"

if [ ! -d "$DATA_DIR" ]; then
    echo "创建目录: $DATA_DIR"
    mkdir -p "$DATA_DIR"
else
    echo "目录已存在: $DATA_DIR"
fi

if [ -d "$DATA_DIR" ] && [ -r "$DATA_DIR" ]; then
    TRAJ_NUMBER=$(find "$DATA_DIR" -mindepth 1 -maxdepth 1 -type d | wc -l)
    echo "任务轨迹数量: $TRAJ_NUMBER"
else
    echo "错误：无法访问目录 $DATA_DIR"
    return 1
fi

# 命令配置
CAMERA_CMD="python ./realsense_pub_node.py"
RECORD_CMD="python ./sub_record.py --root_dir=${DATA_DIR} --traj_number=${TRAJ_NUMBER}"
ROS_CMD="roscore"
FRANKA_CTRL_CMD="sh loop_frank_interface.sh"
FRANKA_GRIPPER_CMD="sh loop_gripper_interface.sh"
TELEOP_CMD="python examples/run_deoxys_with_space_mouse.py"
RESET_CMD="python examples/reset_robot_joints.py"

# 终端窗口管理
MAIN_TERMINAL_TITLE="Franka数据采集"
DATA_RECORD_TITLE="数据录制"
DATA_PUB_TITLE="数据发布控制台"

# ================== 颜色定义 ==================
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# ================== 功能函数 ==================


# 关闭所有相关终端
close_all_terminals() {
    sleep 2
    echo -e "${YELLOW}正在关闭所有终端窗口...${NC}"
    pkill -f "gnome-terminal.*$MAIN_TERMINAL_TITLE" 2>/dev/null
    pkill -f "gnome-terminal.*$DATA_RECORD_TITLE" 2>/dev/null
    pkill -f "gnome-terminal.*$DATA_PUB_TITLE" 2>/dev/null
    pkill -f "$CAMERA_CMD" 2>/dev/null
    pkill -f "$RECORD_CMD" 2>/dev/null
    # pkill -f "$FRANKA_CTRL_CMD" 2>/dev/null
    # pkill -f "$FRANKA_GRIPPER_CMD" 2>/dev/null
    pkill -f "$TELEOP_CMD" 2>/dev/null
    pkill -f "$ROS_CMD" 2>/dev/null
    pkill -f "$RESET_CMD" 2>/dev/null
    sleep 1
}


# 启动遥操作
start_tele_op(){
    echo -e "${YELLOW}[步骤] 启动roscore...${NC}"
    
    pkill -f "gnome-terminal.*$DATA_PUB_TITLE" 2>/dev/null
    pkill -f "gnome-terminal.*$MAIN_TERMINAL_TITLE" 2>/dev/null
    sleep 0.5
    
    gnome-terminal --title="$DATA_PUB_TITLE" --tab -- bash -c \
        "$ROS_CMD; exec bash"

    gnome-terminal --title="$MAIN_TERMINAL_TITLE" --tab -- bash -c \
        "cd '$FRANKA_CTRL_DIR' && $FRANKA_GRIPPER_CMD; exec bash"

    gnome-terminal --title="$MAIN_TERMINAL_TITLE" --tab -- bash -c \
        "cd '$FRANKA_CTRL_DIR' && $FRANKA_CTRL_CMD; exec bash"
      
    sleep 1
    return 0
}

# Reset
reset_arm(){
    echo -e "${YELLOW}[步骤] Reset Zero...${NC}"
    gnome-terminal --title="$MAIN_TERMINAL_TITLE" -- bash -c \
        "cd '$FRANKA_CTRL_DIR' && echo -e '${YELLOW}Reset Zero...${NC}' && $RESET_CMD; exec bash" &
    
    return 0
}

# 运行数据录制
run_data_record() {
    echo -e "${YELLOW}[步骤] 数据发布...${NC}"

    TRAJ_NUMBER=$(find "$DATA_DIR" -mindepth 1 -maxdepth 1 -type d | wc -l)
    RECORD_CMD="python ./sub_record.py --root_dir=${DATA_DIR} --traj_number=${TRAJ_NUMBER}"

    pkill -f "gnome-terminal.*$DATA_RECORD_TITLE" 2>/dev/null
    sleep 0.5

    gnome-terminal --title="$DATA_RECORD_TITLE" -- bash -c \
        "cd '$FRANKA_CTRL_DIR' && echo -e '${YELLOW}启动遥操作...${NC}' && $TELEOP_CMD; exec bash" &
    
    gnome-terminal --title="$DATA_RECORD_TITLE" --tab -- bash -c \
        "echo -e '${YELLOW}发布相机数据...${NC}' && $CAMERA_CMD; exec bash" &

    sleep 1

    echo -e "${YELLOW}[步骤] 全部数据订阅...${NC}"
    gnome-terminal --tab -- bash -c \
        "echo -e '${YELLOW}执行数据录制...${NC}' && setsid $RECORD_CMD & wait \$!; exec bash" &
    
    return 0
}

# 停止数据录制
stop_data_record(){
    echo "Stopping all data collection processes..."

    pkill -f "$RECORD_CMD"
    echo "Data collection stopped."
    sleep 4
    pkill -f "$CAMERA_CMD"
    pkill -f "$TELEOP_CMD"
    pkill -f "$RESET_CMD" 2>/dev/null
}


# ================== 主页面 ==================
show_menu() {
    clear
    echo -e "${GREEN}=== 多模态触觉数据采集系统 ===${NC}"
    echo -e "1. 启动遥操作"
    echo -e "2. 机械臂复位"
    echo -e "3. 开始录制数据"
    echo -e "4. 停止录制数据"
    echo -e "0. 退出并关闭所有终端"
    echo -n "请选择: "
}

# ================== 步骤执行 ==================
execute_step() {
    case $1 in
        1) start_tele_op ;;
        2) reset_arm ;;
        3) run_data_record ;;
        4) stop_data_record ;;
        0) 
            close_all_terminals
            echo -e "${GREEN}系统已安全退出${NC}"
            exit 0 
            ;;
        *) echo -e "${RED}无效输入，请重试${NC}"; sleep 1 ;;
    esac
}

# ================== 主循环 ==================
while true; do
    show_menu
    read -r choice
    case $choice in
        [1-4]) execute_step "$choice" ;;
        0) execute_step 0 ;;
        *) echo -e "${RED}无效输入，请重试${NC}"; sleep 1 ;;
    esac
    echo -e "${YELLOW}按回车继续...${NC}"
    read -r
done