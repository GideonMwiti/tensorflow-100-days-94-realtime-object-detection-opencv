# Project 94: Real-Time Object Detection with OpenCV

This repository implements a **Real-Time Object Detection and Trajectory Tracking Pipeline** using OpenCV. The system is designed to simulate a real-time webcam video stream containing moving targets, isolate object boundaries using color-segmentation thresholding (acting as a light-weight DNN fallback model), and compile tracking coordinates into a trajectory analytics graph.

---

## Technical and Mathematical Overview

### 1. OpenCV DNN Module (YOLO/MobileNet-SSD)
The OpenCV `cv2.dnn` module is a high-performance inference engine for deep neural networks. It can load darknet configurations (`readNetFromDarknet`) or caffe networks (`readNetFromCaffe`) and processes inputs in three steps:
1. **Blob Conversion:** Resizes images to model input size (e.g. $300\times300$ or $416\times416$), scales pixel values, and swaps Red/Blue channels:
   $$B = \text{cv2.dnn.blobFromImage}(I, \text{scale}, \text{size}, \text{mean}, \text{swapRB})$$
2. **Forward Propagation:** Executes network layers:
   $$\text{outputs} = \text{net.forward}(\text{out\_layer\_names})$$
3. **Non-Maximum Suppression (NMS):** Filters overlapping candidate boxes based on class score thresholds and IoU overlap limitations.

### 2. Segment-Based Bounding Box Tracking (Fallback)
If model files are offline, the pipeline runs a **color-segmentation object detector** based on channel color threshold masks. For an object with range boundaries $[\mathbf{C}_{min}, \mathbf{C}_{max}]$ in color space:

$$\text{Mask}(x,y) = \mathbb{1}\left[ \mathbf{C}_{min} \le I(x,y) \le \mathbf{C}_{max} \right]$$

We extract the coordinates of active pixels:

$$\mathcal{S} = \{ (x, y) \mid \text{Mask}(x, y) = 1 \}$$

The bounding box coordinates are determined by the boundaries of this pixel set:

$$x_{min} = \min_{(x,y) \in \mathcal{S}} x, \quad x_{max} = \max_{(x,y) \in \mathcal{S}} x$$
$$ymin = \min_{(x,y) \in \mathcal{S}} y, \quad y_{max} = \max_{(x,y) \in \mathcal{S}} y$$

The tracked trajectory coordinates are computed as the box centroid:

$$\mathbf{p}_{\text{center}} = \left( \frac{x_{min} + x_{max}}{2}, \, \frac{y_{min} + y_{max}}{2} \right)$$

---

## Getting Started

### Prerequisites
Install OpenCV, PIL, and matplotlib:

```bash
pip install opencv-python numpy pillow matplotlib
```

### Running the Project
Run the real-time detection simulation:

```bash
python main.py
```

---

## Results & Visual Dashboard

Upon execution, the script generates a performance dashboard saved as `realtime_yolo_results.png`.

The dashboard displays:
1. **Video Stream Snapshots:** Three consecutive frames (t=0, t=12, t=28) containing detected objects (stationary laptop, moving cup, bouncing apple) overlaid with bounding boxes and labels.
2. **Tracking Trajectory Graph:** Traces the coordinate changes of the cup (horizontal direction) and the apple (vertical bounce) over all 30 frames.
