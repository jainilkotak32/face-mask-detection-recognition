import cv2
import face_recognition
from PIL import Image
import numpy as np

class FaceExtractor:
    """Extract faces from images (top half only)"""

    def __init__(self, confidence_threshold=0.9):
        prototxtPath = "models/face_detection/deploy.prototxt"
        weightsPath = "models/face_detection/res10_300x300_ssd_iter_140000.caffemodel"
        self.model = cv2.dnn.readNet(prototxtPath, weightsPath)
        self.confidence_threshold = confidence_threshold

    @staticmethod
    def extract_top_half_face(box):
        """Extract top half of face bounding box"""
        startX, startY, endX, endY = box
        # Use only top half of face (eyes and nose region)
        new_endX = startX + int((endX - startX) * 0.50)
        return (startX, startY, new_endX, endY)

    def extract_faces_from_image(self, image_path_or_pil, top_half_only=True):
        """
        Extract face locations and encodings from an image.
        Args:
            image_path_or_pil: Path to image file or PIL Image object
            top_half_only: If True, encode only top half of face
        Returns:
            List of (face_image, encoding, box) tuples
        """
        if isinstance(image_path_or_pil, str):
            image = cv2.imread(image_path_or_pil)
        else:
            image = cv2.cvtColor(np.array(image_path_or_pil), cv2.COLOR_RGB2BGR)
        
        if image is None:
            return []
        
        (h, w) = image.shape[:2]
        blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), (104.0, 177.0, 123.0))
        self.model.setInput(blob)
        detections = self.model.forward()
        
        results = []
        for i in range(0, detections.shape[2]):
            det = detections[0, 0, i]
            confidence = det[2]
            if confidence > self.confidence_threshold:
                h, w = image.shape[:2]
                box = det[3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                (startX, startY) = (max(0, startX), max(0, startY))
                (endX, endY) = (min(w - 1, endX), min(h - 1, endY))
                full_box = (startY, endX, endY, startX)
                face_image = image[startY:endY, startX:endX]
                face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)

            
                if top_half_only:
                    # Use top half for encoding
                    box = FaceExtractor.extract_top_half_face(full_box)
                else:
                    box = full_box
                
                # Get encoding from (resized if needed)
                encodings = face_recognition.face_encodings(image, [box], model="large")
                
                if encodings:
                    enc = encodings[0]
                    results.append({
                        'face_image': face_image,
                        'encoding': enc,
                        'box': full_box,
                    })
        
        return results
