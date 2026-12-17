SparkX Trained Survivor Model Integration Package

Contents:
- sparkx-trained-survivor-pipeline.patch  Complete source changes
- train_survivor_model.py                 Offline HOG/SVM training script

Apply the source changes:
  cd <SparkX_AI_Challenge checkout>/
  git apply sparkx-trained-survivor-pipeline.patch

Capture training data in the practice world:
  ros2 launch sparkx_sim sim.launch.py world:=practice_small_day gt_bbox_camera:=true
  ros2 run sparkx_bringup teleop
  ros2 run sparkx_bringup dataset_capture --ros-args -p out_dir:=~/sparkx_dataset -p every_n:=3

Train the model:
  python3 train_survivor_model.py ~/sparkx_dataset \
    sparkx_ws/src/sparkx_team/models/survivor_svm.yml

Build and verify:
  cd sparkx_ws
  colcon build --packages-select sparkx_team
  python3 tools/model_selftest.py
  python3 tools/sparkx_lock.py verify

Important:
- The model is not included because training requires labeled simulation captures.
- The integration requires the official numpy/OpenCV/onnxruntime environment.
- dataset_capture and gt_bbox_camera are practice-only tools and must not be used in the competition run.
