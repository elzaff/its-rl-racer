# Trained RL Policies (`<agent>.npz`)

Place trained `policy.npz` files from `training/train.py` or Colab (`hasil_<agent>.zip`) here, named by agent:

    src/its_racer/policies/umar.npz
    src/its_racer/policies/budi.npz

Compare all agents on the 10-lap benchmark:

    python training/train.py --compare

Rebuild and run an agent in ROS 2 + Gazebo:

    colcon --log-base ../its-racer-runtime/log build --base-paths src --build-base ../its-racer-runtime/build --install-base ../its-racer-runtime/install
    source ../its-racer-runtime/install/setup.bash
    ros2 launch its_racer race.launch.py controller:=rl agent:=umar seed:=42 boxes:=5 pace:=1.0
