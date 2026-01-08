# YOLO Installation Interaction Scripts

A small set of Python scripts for **interactive installations / exhibitions**, built with **Ultralytics YOLO + OpenCV**.  
It provides two interaction modes:

1) **Real-time detection + narrative/text annotation overlay** (with a “freeze for 10s” interaction)  
2) **Real-time detection → class-based video triggering** (switches video after a class remains stable for >2s)

---

## Suggested Repository Structure

```txt
.
├─ README.md
├─ requirements.txt
├─ src/
│  ├─ yolo_annotation_overlay.py      # from: 100-202501071838.py
│  └─ yolo_video_trigger.py           # from: 10-202501061616.py
└─ assets/
   ├─ videos/                         # keep only small demo videos here
   └─ fonts/

Requirements

Python 3.9+ (recommended: 3.10 / 3.11)

A camera (default index: 0)

Dependencies:

ultralytics

opencv-python

numpy

Pillow

Install
pip install -r requirements.txt


Example requirements.txt:

ultralytics
opencv-python
numpy
Pillow
