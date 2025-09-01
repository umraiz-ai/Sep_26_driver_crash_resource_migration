#!/bin/bash

# python object_detection_pic.py \
#     --model BSNet0-20240820_0-YOLOv9 \
#     --input_shape 320x416x3 \
#     --input_dir ./image
python ppe_example_started.py \
  --model /home/dpi/raspberrypi_20241209/inference/example/utils/object_detection_yolov9/req_files_ppr/model_320x416x3_inv-f.tachyrt \
  --input_shape 320x416x3 \
  --input_dir ./test_image_ppe \
  --class_json /home/dpi/raspberrypi_20241209/inference/example/utils/object_detection_yolov9/req_files_ppr/class.json \
  --post_config /home/dpi/raspberrypi_20241209/inference/example/utils/object_detection_yolov9/req_files_ppr/post_process_320x416x3.json \
  --post_module_dir /home/dpi/raspberrypi_20241209/inference/example/utils/object_detection_yolov9/req_files_ppr/
