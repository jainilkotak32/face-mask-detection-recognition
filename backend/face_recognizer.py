import cv2
import numpy as np
import face_recognition
from backend.face_extractor import FaceExtractor
from backend.face_manager import FaceEncodingManager

class FaceRecognizer:
    def __init__(self, tolerance=0.5):
        self.face_extractor = FaceExtractor()
        self.face_manager = FaceEncodingManager()
        self.tolerance = tolerance

    def recognize_faces_in_frame(self, frame):
        """
        Recognize faces in a frame using FaceExtractor.
        """
        extracted_faces = self.face_extractor.extract_faces_from_image(frame, top_half_only=True)
        known_encs, known_names = self.face_manager.get_all_encodings()
        
        results = []
        for face_data in extracted_faces:
            box = face_data['box']
            encoding = face_data['encoding']
            
            if not known_encs:
                results.append({
                    'box': box,
                    'name': 'Unknown',
                    'distance': 0,
                    'face_image': face_data['face_image']
                })
            else:
                distances = face_recognition.face_distance(known_encs, encoding)
                min_dist = np.min(distances)
                min_idx = np.argmin(distances)
                
                if min_dist <= self.tolerance:
                    name = known_names[min_idx]
                else:
                    name = 'Unknown'
                
                results.append({
                    'box': box,
                    'name': name,
                    'distance': min_dist,
                    'face_image': face_data['face_image']
                })
        
        return results
