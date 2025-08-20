#!bin/bash

docker build -t ecg-moco:base .
docker run -it --ipc=host --pid=host --name ecg-moco-base --gpus all -v $(pwd):/workspace ecg-moco:base