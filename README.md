## How to set interface environment
This version runs perfectly with the external arguments. 
I can pinpoint all the arguments now. 
I have not started running the custom compiled yolo.


python ppe_example_started.py \
  --model /home/dpi/raspberrypi_20241209/inference/example/utils/object_detection_yolov9/BSNet0-20240820_0-YOLOv9/model_320x416x3_inv-f.tachyrt \
  --input_shape 320x416x3 \
  --input_dir ./image \
  --class_json /home/dpi/raspberrypi_20241209/inference/example/utils/object_detection_yolov9/BSNet0-20240820_0-YOLOv9/class.json \
  --post_config /home/dpi/raspberrypi_20241209/inference/example/utils/object_detection_yolov9/BSNet0-20240820_0-YOLOv9/post_process_320x416x3.json \
  --post_module_dir /home/dpi/raspberrypi_20241209/inference/example/utils/object_detection_yolov9/BSNet0-20240820_0-YOLOv9/
