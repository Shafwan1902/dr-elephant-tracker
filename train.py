from ultralytics import YOLO
import multiprocessing

if __name__ == '__main__':
    multiprocessing.freeze_support()

    # --- CONFIGURATION ---
    # YOLOv8s (Small) has 2x more parameters than Nano = better accuracy
    # Still fast enough for real-time inference on RTX 4050
    MODEL = 'yolov8s.pt'
    RUN_NAME = 'elephant_v2_small'
    # ---------------------

    model = YOLO(MODEL)

    print(f"Starting training with {MODEL} on GPU...")
    print(f"Run name: {RUN_NAME}")

    results = model.train(
        data='data.yaml',
        epochs=100,            # More epochs — patience will auto-stop if it converges
        patience=15,           # Stop early if no improvement for 15 epochs
        imgsz=640,             # 640 is optimal for YOLOv8s on 6GB VRAM
        batch=16,              # RTX 4050 (6GB) can handle batch 16 at 640px
        device=0,              # Use GPU
        workers=4,             # Data loading workers
        name=RUN_NAME,
        plots=True,
        save=True,
        save_period=10,        # Save checkpoint every 10 epochs
        val=True,

        # --- Augmentation tuned for plantation/thermal ---
        hsv_h=0.02,           # Slight hue shift (thermal colors vary)
        hsv_s=0.7,            # Saturation variation
        hsv_v=0.5,            # Brightness variation (day/night)
        degrees=5.0,          # Slight rotation (elephants don't appear upside-down)
        translate=0.15,       # Shift (elephants at frame edges)
        scale=0.6,            # Zoom variation (near/far elephants)
        flipud=0.0,           # No vertical flip (unnatural)
        fliplr=0.5,           # Horizontal flip (elephant from either side)
        mosaic=1.0,           # Mosaic augmentation (great for small datasets)
        mixup=0.1,            # Light mixup for better generalization
        copy_paste=0.1,       # Copy-paste augmentation
    )

    print("TRAINING FINISHED!")
    print(f"Best model saved at: runs/detect/{RUN_NAME}/weights/best.pt")