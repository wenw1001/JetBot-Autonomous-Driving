# JetBot Autonomous Driving with Traffic Sign Recognition

**A miniature self-driving car, built on the NVIDIA Jetson Nano, that stays in its lane and obeys traffic signs.**

## Overview

This project turns a JetBot, a small two-wheeled robot powered by a Jetson Nano, into a self-driving car. A single front camera is its only sensor. Two neural networks run on the Jetson Nano itself: one keeps the car in its lane, and the other looks for traffic signs. When the car comes close to a sign, it stops, waits, slows down or speeds up, just as a driver would.

## Demo

<table align="center">
  <tr>
    <th>On the track (click to play)</th>
    <th>What the car sees (example frame)</th>
  </tr>
  <tr>
    <td>
      <a href="https://www.youtube.com/watch?v=Eqr76V0940g">
        <img src="https://img.youtube.com/vi/Eqr76V0940g/maxresdefault.jpg" width="480" alt="Demo video: the JetBot driving the track and responding to traffic signs">
      </a>
    </td>
    <td>
      <img src="docs/images/on_track_detection.jpeg" width="270" alt="Camera view of the taped track with a blue box around a distant road-closed sign">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center"><em>The example is a single frame from the car's camera. The blue box marks a detected sign, in this case a road-closed sign.</em></td>
  </tr>
</table>

## Features

- **Lane following:** steers itself around a marked track.
- **Traffic sign response:** recognizes six signs and reacts to each one.
- **AI sign description:** asks an OpenAI vision model to identify each sign in plain language.
- **Real-time control:** keeps steering while sign detection and network requests run in the background.

## Built with

| Part | Technology |
| --- | --- |
| Computer | NVIDIA Jetson Nano, 4 GB |
| Robot | NVIDIA JetBot with a front camera |
| Lane following | ResNet-18, PyTorch |
| Sign detection | YOLOv4-tiny |
| On-board acceleration | TensorRT |
| Sign description | FastAPI server, OpenAI API |

## How it works

```mermaid
flowchart LR
    camera[Camera] --> lane[ResNet-18 lane model<br/>TensorRT, FP16]
    lane --> pd[PD steering]
    pd --> motors[Motors]
    camera -->|latest frame only| yolo[YOLOv4-tiny sign detector<br/>TensorRT]
    yolo -->|speed and steering factors| pd
    yolo -->|photo of the detected sign type| server[FastAPI server<br/>on a laptop]
    server --> gpt[OpenAI vision model]
```

- **Lane following.** A ResNet-18 regresses the point to steer towards from each frame. A PD controller turns its angle into left and right motor values.
- **Sign reactions.** YOLOv4-tiny runs on a separate thread. The bounding-box width stands in for distance, so the car reacts only when a sign is close.
- **Sign description.** After each reaction, the car sends its stored photo of that sign type to a server on the local network, which asks an OpenAI model what the sign is. The answer is printed and never controls the car.

### Traffic signs

| Sign | Name | What the car does |
| :---: | --- | --- |
| <img src="notebook/standard_sign/block.jpeg" width="96" alt="Road closed sign"> | Road closed | Halts |
| <img src="notebook/standard_sign/stop.jpeg" width="96" alt="Stop sign"> | Stop | Waits 2 s, then drives on |
| <img src="notebook/standard_sign/railway.jpeg" width="96" alt="Railway crossing sign"> | Railway crossing | Waits 5 s, then drives on |
| <img src="notebook/standard_sign/pedestrian.jpeg" width="96" alt="Pedestrian sign"> | Pedestrian | Slows to 90% speed |
| <img src="notebook/standard_sign/min30.jpeg" width="96" alt="Minimum speed 30 sign"> | Minimum speed 30 | Slows to 90% speed |
| <img src="notebook/standard_sign/max60.jpeg" width="96" alt="Speed limit 60 sign"> | Speed limit 60 | Speeds up to 120% |

## Engineering notes

**Nothing may block the camera callback.** A single request to the vision model took about 1.5 to 4 s. When it ran in the driving loop, the car left the lane while waiting. Detection and the request now run in their own thread. The frame queue holds one item, so the detector never works through a backlog.

**Two Python versions.** The JetBot image is tied to Python 3.6 by its CUDA and TensorRT builds, and the OpenAI SDK needs a newer one. Putting the SDK behind an HTTP server keeps the robot's environment untouched and the API key off the robot.

**Memory is the limit.** With both models and the camera loaded, the Nano had about 60 MB of its 3.9 GB available, and the camera sometimes froze. Restarting the Nano before a run was the only reliable fix we found. The next step would be a smaller lane model, to free memory for the camera.

**Tuning beat more data.** Raising the derivative gain fixed most of the wobble and late turns. Adding clockwise laps to the training set made driving worse, and ResNet-50 did no better than ResNet-18.

## Running it

### Sign server (laptop, Python 3.9+)

```bash
cd server
pip install -r requirements.txt
cp .env.example .env    # then fill in OPENAI_API_KEY
uvicorn app:app --host 0.0.0.0 --port 8000 --env-file .env
```

The server has no authentication, and every request costs API credit. Run it on a trusted network only.

### Robot (Jetson Nano)

The car needs the JetBot SD card image with `torch2trt`, `pycuda` and `psutil`. Sign detection also uses [tensorrt_demos](https://github.com/jkjung-avt/tensorrt_demos). Its current version has a different interface, so download it on the car and check out the matching one:

```bash
git clone https://github.com/jkjung-avt/tensorrt_demos.git
cd tensorrt_demos
git checkout e039e0824876d46443aa19e9ad7cf8f7723c713e
make -C plugins
echo "from utils.yolo_with_plugins import TrtYOLO as TRT_YOLO" > utils/yolo.py
```

Then get the two model files, `best_steering_model_xy_trt.pth` and `yolov4-tiny-416.trt`:

- **Request ours** through [Google Drive](https://drive.google.com/drive/folders/1Ur1w__UOGxjwwJpOFTCn_b8P_Cps9r82?usp=sharing). They were built on our Jetson Nano and may not load with a different TensorRT version. The lane model learned our track, so it may not follow yours well.
- **Or train your own** by following [Training the models](#training-the-models).

Set up the car:

1. Copy the contents of this repository's `notebook/` folder into the `tensorrt_demos` folder you just cloned.
2. Add the two model files. The folder should now look like this:

   ```text
   tensorrt_demos/                         # cloned from GitHub
   ├── plugins/
   ├── utils/
   ├── yolo/
   │   └── yolov4-tiny-416.trt             # sign model
   ├── best_steering_model_xy_trt.pth      # lane model
   ├── autonomous_driving.ipynb            # from this repository
   └── standard_sign/                      # from this repository
   ```

3. Open [`autonomous_driving.ipynb`](notebook/autonomous_driving.ipynb) in Jupyter on the robot and set `SERVER_URL` to the laptop's address.
4. Run the cells in order. The car starts moving at the **Start** cell. Run the **Stop** cells to end.

Speed and steering can be tuned with the sliders while the car drives.

### Server tests

```bash
pip install -r server/requirements-dev.txt
python -m unittest discover -s tests -t .
```

## Training the models

### Lane model

We used the [JetBot road-following notebooks](https://github.com/NVIDIA-AI-IOT/jetbot/tree/master/notebooks/road_following):

1. **Collect and label:** run `data_collection_gamepad.ipynb` on the car. Place it at many points on the track, and for each image use a gamepad to mark the spot it should drive towards.
2. **Train:** run `train_model.ipynb` to fine-tune ResNet-18 on those points.
3. **Optimize:** run `live_demo_build_trt.ipynb` on the Jetson Nano. It produces `best_steering_model_xy_trt.pth`.

### Sign model

We labeled our own photos in Roboflow and trained YOLOv4-tiny with Darknet:

1. **Collect:** photograph each sign with the car's own camera, at different distances and angles.
2. **Label:** draw a box around every sign in [Roboflow](https://roboflow.com), then export the dataset in **YOLO Darknet** format. The classes must be in this order:

   | Id | 0 | 1 | 2 | 3 | 4 | 5 |
   | --- | --- | --- | --- | --- | --- | --- |
   | Sign | Road closed | Speed limit 60 | Minimum speed 30 | Pedestrian | Railway crossing | Stop |

3. **Train:** follow the [Darknet guide for custom objects](https://github.com/AlexeyAB/darknet#how-to-train-tiny-yolo-to-detect-your-custom-objects), starting from `yolov4-tiny-custom.cfg`. For six signs, set `classes=6` in both `[yolo]` layers and `filters=33` in the `[convolutional]` layer before each one. Keep the input size at 416 x 416.
4. **Convert:** copy the trained files into `tensorrt_demos/yolo/` as `yolov4-tiny-416.cfg` and `yolov4-tiny-416.weights`. Then run this on the Jetson Nano:

   ```bash
   sudo pip3 install onnx==1.4.1
   cd tensorrt_demos/yolo
   python3 yolo_to_onnx.py -c 6 -m yolov4-tiny-416
   python3 onnx_to_tensorrt.py -c 6 -m yolov4-tiny-416
   ```

   This produces `yolov4-tiny-416.trt`.

## Background

This began as a team project for an embedded vision course at National Taipei University of Technology. I worked on the driving and detection code, the tuning and the debugging, and hosted the server.

It builds on [NVIDIA JetBot](https://github.com/NVIDIA-AI-IOT/jetbot) (the road-following notebooks), [torch2trt](https://github.com/NVIDIA-AI-IOT/torch2trt) and [tensorrt_demos](https://github.com/jkjung-avt/tensorrt_demos).
