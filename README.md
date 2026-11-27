# EXP. 12 – Face Detection with Haar Cascades

# NAME: THARSHINI.M
# REG NO: 212224230287

## Aim

To implement Region of Interest (ROI) segmentation, edge detection, contour detection and object detection using OpenCV and Python.

## Software Requirements

- Python
- Anaconda
- Jupyter Notebook
- OpenCV
- NumPy
- Matplotlib
- MobileNet-SSD Pre-trained Model

## Techniques Used

- Region of Interest (ROI) Segmentation
- Grayscale Conversion
- Gaussian Blur
- Canny Edge Detection
- Contour Detection
- MobileNet-SSD Object Detection

## Algorithm

1. Import the required libraries: OpenCV, NumPy, Matplotlib and OS.
2. Read the input image using `cv2.imread()`.
3. Convert the image from BGR to RGB for displaying.
4. Define the Region of Interest (ROI) using image coordinates.
5. Create a blank mask and place the ROI on the mask.
6. Apply bitwise AND operation to obtain the segmented ROI.
7. Convert the original image into grayscale.
8. Apply Gaussian Blur to reduce noise.
9. Apply Canny Edge Detection to identify edges.
10. Find contours using `cv2.findContours()`.
11. Filter contours based on their area and draw bounding boxes.
12. Load the pre-trained MobileNet-SSD model using the configuration and weights files.
13. Create a blob from the input image using `cv2.dnn.blobFromImage()`.
14. Perform object detection using `net.forward()`.
15. Filter detections based on a confidence threshold of 0.5.
16. Draw bounding boxes and labels around detected objects.
17. Display the final object detection result.

## Implementation

### 1. Import Libraries

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
```

### 2. Read and Convert the Image

```python
image = cv2.imread('nniki.jpeg')

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
```

### 3. Display Original Image

```python
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()
```

**OUTPUT:**

<img width="254" height="293" alt="{2B63A649-5DAB-41DC-A99D-F5D408B6411B}" src="https://github.com/user-attachments/assets/b99cb7f8-4bbb-4e47-87db-f6365e237690" />


### 4. Region of Interest (ROI) Segmentation

```python
roi = image[100:420, 200:550]

mask = np.zeros_like(image)

mask[100:420, 200:550] = roi

segmented_roi = cv2.bitwise_and(image, mask)
```

### 5. Display Segmented ROI

```python
segmented_roi_rgb = cv2.cvtColor(
    segmented_roi, cv2.COLOR_BGR2RGB
)

plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()
```

**OUTPUT:**

<img width="205" height="280" alt="{2856960E-98C8-46A2-BC16-17EE1D17F419}" src="https://github.com/user-attachments/assets/0470a427-013d-4eac-875a-590eb7b5fd3c" />


### 6. Convert Image to Grayscale and Apply Gaussian Blur

```python
gray_image = cv2.cvtColor(
    image, cv2.COLOR_BGR2GRAY
)

blurred_image = cv2.GaussianBlur(
    gray_image, (5, 5), 0
)
```

### 7. Apply Canny Edge Detection

```python
edges = cv2.Canny(
    blurred_image, 50, 150
)

plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
plt.show()
```

**OUTPUT:**
<img width="202" height="278" alt="{FC08D985-6ADA-4F19-AD22-BFB8F4AE537F}" src="https://github.com/user-attachments/assets/4a78fc5f-f29b-4b2e-b289-395d8c7b4fd8" />


### 8. Find Contours and Draw Bounding Boxes

```python
contours, _ = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

result_image = image.copy()

for contour in contours:
    if cv2.contourArea(contour) > 50:
        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            result_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )
```

### 9. Display Contour Detection Result

```python
plt.imshow(
    cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
)

plt.title("Contour Detection")
plt.axis('off')
plt.show()
```

**OUTPUT:**

<img width="194" height="279" alt="{69922781-E85D-464A-8853-699A08C59C1C}" src="https://github.com/user-attachments/assets/a4c14141-05dc-47fe-a97d-6a5e17082107" />


### 10. Load MobileNet-SSD Pre-trained Model

```python
config_file = 'MobileNet-SSD/deploy.prototxt'

weights = 'MobileNet-SSD/mobilenet_iter_73000.caffemodel'

net = cv2.dnn.readNetFromCaffe(
    config_file, weights
)

print("MobileNet-SSD model loaded successfully!")
```

### 11. Define Class Labels

```python
class_labels = {
    0: 'background',
    1: 'aeroplane',
    2: 'bicycle',
    3: 'bird',
    4: 'boat',
    5: 'bottle',
    6: 'bus',
    7: 'car',
    8: 'cat',
    9: 'chair',
    10: 'cow',
    11: 'diningtable',
    12: 'dog',
    13: 'horse',
    14: 'motorbike',
    15: 'Nikila',
    16: 'pottedplant',
    17: 'sheep',
    18: 'sofa',
    19: 'train',
    20: 'tvmonitor'
}
```

### 12. Read the Image and Create Blob

```python
image = cv2.imread('nniki.jpeg')

(h, w) = image.shape[:2]

image_rgb = cv2.cvtColor(
    image, cv2.COLOR_BGR2RGB
)

blob = cv2.dnn.blobFromImage(
    image, 0.007843, (300, 300), 127.5
)
```

### 13. Perform Object Detection

```python
net.setInput(blob)

detections = net.forward()
```

### 14. Draw Bounding Boxes and Labels

```python
for i in range(detections.shape[2]):

    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:

        index = int(detections[0, 0, i, 1])

        label = class_labels[index]

        box = detections[0, 0, i, 3:7] * np.array(
            [w, h, w, h]
        )

        (startX, startY, endX, endY) = box.astype("int")

        cv2.rectangle(
            image_rgb,
            (startX, startY),
            (endX, endY),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image_rgb,
            label,
            (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )
```

### 15. Display Object Detection Result

```python
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```

**OUTPUT:**

<img width="227" height="279" alt="{32F36217-3DAD-49A8-9239-26ECFEF572D0}" src="https://github.com/user-attachments/assets/89fba5b6-bb74-40f6-906b-9fd81d44383d" />


## Result

Thus, ROI segmentation, Canny edge detection, contour detection and object detection using the MobileNet-SSD pre-trained model were successfully implemented using OpenCV and Python.
