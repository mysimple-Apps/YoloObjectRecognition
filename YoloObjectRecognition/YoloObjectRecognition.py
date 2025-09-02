# Importiert die YOLO-Klasse aus der ultralytics-Bibliothek für Objekterkennung
# pip install ultralytics Python >3.10
from ultralytics import YOLO

# Importiert die OpenCV-Bibliothek für Bildverarbeitung und Videocapture
# pip install opencv-python
import cv2

# Importiert die math-Bibliothek für mathematische Operationen (hier für Rundung)
import math 

# Initialisiert die Webcam (0 steht für die Standardkamera)
capt = cv2.VideoCapture(0)

# Setzt die Breite des Kamerabilds auf 640 Pixel
capt.set(3, 640)

# Setzt die Höhe des Kamerabilds auf 480 Pixel
capt.set(4, 480)

# Lädt das YOLOv8 Nano-Modell (leichteste Version) von der angegebenen Datei
model = YOLO("yolo-Weights/yolov8n.pt")

# Definiert eine Liste mit allen Klassen, die YOLOv8 erkennen kann (80 COCO-Klassen)
    
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"
              ]



# Endlosschleife für kontinuierliche Verarbeitung der Webcam-Bilder
while True:
    # Liest ein Frame von der Webcam (success = Erfolgsstatus, img = das Bild)
    success, img = capt.read()
    
    # Verarbeitet das Bild mit dem YOLO-Modell alle Klassen (stream=True für Effizienz bei Videos)
    # results = model(img, stream=True)

    # Verarbeitet das Bild mit dem YOLO-Modell Klasse 0 = "Person"  73="Book" (stream=True für Effizienz bei Videos)
    results = model.predict(img, classes=[0,73], verbose=False,stream=True)  

    # Durchläuft alle Erkennungsergebnisse
    for r in results:
        # Extrahiert die Bounding-Box-Informationen aus den Ergebnissen
        boxes = r.boxes

        # Durchläuft jede erkannte Bounding Box
        for box in boxes:
            # Extrahiert die Koordinaten der Bounding Box (x1,y1 = links oben, x2,y2 = rechts unten)
            x1, y1, x2, y2 = box.xyxy[0]
            
            # Konvertiert die Koordinaten von Float zu Integer für die OpenCV-Verarbeitung
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # Extrahiert die Klassen-ID des erkannten Objekts und erstellt unterschiedliche Rectanglefarben
            classID= int(box.cls[0])  
            r = (classID * 24) % 256
            g = (classID * 73) % 256
            b = (classID * 109) % 256
            color= (r, g, b)

            # Zeichnet ein Rechteck um das erkannte Objekt (Farbe: grün, Dicke: 2 Pixel)

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            # Berechnet das Konfidenzniveau (Erkennungssicherheit) und rundet auf 2 Dezimalstellen
            confidence = math.ceil((box.conf[0]*100))/100
            
            # if (confidence < 0.6):  # Filtert schwache Erkennungen heraus)

    
            # Gibt das Konfidenzniveau/Vertrauenswert in der Konsole aus
            print("Confidence/Vertrauenswert --->",confidence)

            # Extrahiert die Klassen-ID des erkannten Objekts
            cls = int(box.cls[0])
            
            # Gibt den Klassennamen in der Konsole aus
            print("Class name/Klasse " + str(classID) + " -->", classNames[cls])

            # Definiert die Position für den Text (oben links der Bounding Box)
            org = [x1, y1]
            
            # Wählt eine Schriftart für den Text
            font = cv2.FONT_HERSHEY_SIMPLEX
            
            # Setzt die Schriftgröße
            fontScale = 1
            
            # Definiert die Textfarbe (Blau)
            color = (255, 255, 255)
            
            # Setzt die Textdicke
            thickness = 2

            # Fügt den Klassennamen als Text über der Bounding Box ein
            cv2.putText(img, classNames[cls], org, font, fontScale, color, thickness)

    # Zeigt das bearbeitete Bild mit den Erkennungen in einem Fenster an
    cv2.imshow('Your first Webcam', img)
    
    # Überprüft ob die 'q'-Taste gedrückt wurde, um die Schleife zu beenden
    if cv2.waitKey(1) == ord('q'):
        break

# Gibt die Webcam-Ressourcen frei
capt.release()

# Schließt alle OpenCV-Fenster
cv2.destroyAllWindows()

