from roboflow import Roboflow
rf = Roboflow(api_key="owPdz12cQTAxwOgQlvwh")
project = rf.workspace("helmetdetection-bbmdr").project("helmet-detection-3yekv")
version = project.version(2)
dataset = version.download("yolov8")
                