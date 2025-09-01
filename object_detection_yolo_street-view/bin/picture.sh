#!/bin/bash

python object_detection_pic.py \
    --model Load3-20220918_0-YOLOv4_D \
    --input_shape 160x288x3 \
    --input_dir ./image
