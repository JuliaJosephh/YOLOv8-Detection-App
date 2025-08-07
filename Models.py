from ultralytics import YOLO
model_Pose_Detection = YOLO('yolov8x-pose.pt') #Pose detection
model_multi_Object_detection=YOLO('yolov8x.pt') #Multi-Object detection
model_Classification = YOLO('yolov8x-cls.pt') #Classification
model_Segmentation = YOLO('yolov8x-seg.pt') #Segmentation