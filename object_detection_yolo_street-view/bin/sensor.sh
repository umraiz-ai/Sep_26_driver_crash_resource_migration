#!/bin/bash

python object_detection_sen.py \
    --model Load3-20220918_0-YOLOv4_D \
    --input_shape 160x288x3 \
    --tx 2 \
    --inverse_data  false \
    --inverse_sync  false \
    --inverse_clock false
