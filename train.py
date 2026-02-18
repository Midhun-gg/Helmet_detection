from ultralytics import YOLO
import os

def main():
    # Load a model
    model = YOLO('yolov8n.pt')  # load a pretrained model (recommended for training)

    # Train the model
    # imgsz=640 is standard for YOLOv8
    # epochs=50 is a good starting point, increase to 100 for better results if needed
    # batch=-1 will auto-adjust batch size based on GPU memory
    results = model.train(
        data='data.yaml',
        epochs=50,
        imgsz=640,
        batch=-1, 
        device=0, # Use 'cpu' since no GPU is available
        project='models',
        name='helmet_detection',
        exist_ok=True,
        pretrained=True,
        optimizer='auto',
        verbose=True,
        seed=42
    )

    # Validate the model
    metrics = model.val()
    print(f"mAP@50-95: {metrics.box.map}")
    print(f"mAP@50: {metrics.box.map50}")

    # Export the model (optional)
    success = model.export(format='onnx')

if __name__ == '__main__':
    # Ensure dataset structure exists before training
    # Updated to check for the Roboflow dataset folder
    if not os.path.exists('Helmet-detection-2/train/images'):
        print("Error: Dataset not found in 'Helmet-detection-2/'. Please ensure you have downloaded the dataset.")
    else:
        main()
