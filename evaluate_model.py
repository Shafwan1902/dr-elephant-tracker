from ultralytics import YOLO
import multiprocessing

# On Windows, this block is MANDATORY for any code that uses multiple workers
if __name__ == '__main__':
    # 1. Load your model
    # (Double check the path! If you retrained, it might be in 'my_elephant_model3')
    model = YOLO("runs/detect/elephant_v2_small/weights/best.pt")

    print(" Starting Final Reliability Exam (v2 Small Model)...")

    metrics = model.val(data='data.yaml', split='test', device=0)

    print("\n---------------------------------------------")
    print(f" Precision:  {metrics.box.mp:.3f}")
    print(f" Recall:     {metrics.box.mr:.3f}")
    print(f" mAP50:      {metrics.box.map50:.3f}")
    print(f" mAP50-95:   {metrics.box.map:.3f}")
    print("---------------------------------------------")