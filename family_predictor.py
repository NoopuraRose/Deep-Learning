from ultralytics import YOLO 

# Defining model
model_name = "yolov8n-cls.pt"
test_file = "preema_image.JPG"

model = YOLO(model_name)

# prediction
result = model(test_file)
data = result[0]
label = data.names[data.probs.top1] 
conf = data.probs.top1conf.item() 
print(f"{label} ({conf:.2%})")