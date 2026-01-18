import os
import numpy as np
from pathlib import Path
import json

class FaceEncodingManager:
    def __init__(self, data_dir="backend/data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.data_dir / "metadata.json"
        self.known_faces = self._load_metadata()
    
    def _load_metadata(self):
        """Load metadata about stored faces"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_metadata(self):
        """Save metadata to disk"""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.known_faces, f, indent=2)
    
    def add_face(self, person_name, face_encoding):
        """Add a new face encoding for a person (stored as separate .npy file)"""
        person_dir = self.data_dir / person_name
        person_dir.mkdir(exist_ok=True)
        
        # Get next available index
        if person_name not in self.known_faces:
            self.known_faces[person_name] = []
        
        index = len(self.known_faces[person_name])
        npy_filename = f"{person_name}_{index}.npy"
        npy_path = person_dir / npy_filename
        
        # Save encoding
        np.save(npy_path, face_encoding)
        
        # Update metadata
        self.known_faces[person_name].append({
            "filename": npy_filename,
            "index": index
        })
        self._save_metadata()
        return True
    
    def get_all_encodings(self):
        """Get all known face encodings"""
        all_encs = []
        all_names = []
        
        for person_name, encodings_list in self.known_faces.items():
            for enc_info in encodings_list:
                person_dir = self.data_dir / person_name
                npy_path = person_dir / enc_info["filename"]
                
                if npy_path.exists():
                    enc = np.load(npy_path)
                    all_encs.append(enc)
                    all_names.append(person_name)
        
        return all_encs, all_names
    
    def get_person_encodings(self, person_name):
        """Get all encodings for a specific person"""
        if person_name not in self.known_faces:
            return []
        
        encodings = []
        person_dir = self.data_dir / person_name
        
        for enc_info in self.known_faces[person_name]:
            npy_path = person_dir / enc_info["filename"]
            if npy_path.exists():
                enc = np.load(npy_path)
                encodings.append(enc)
        
        return encodings
    
    def list_known_people(self):
        """List all known people"""
        return list(self.known_faces.keys())
    
    def delete_person(self, person_name):
        """Delete all encodings for a person"""
        if person_name in self.known_faces:
            # Delete directory
            person_dir = self.data_dir / person_name
            if person_dir.exists():
                import shutil
                shutil.rmtree(person_dir)
            
            del self.known_faces[person_name]
            self._save_metadata()
            return True
        return False
    
    def delete_specific_encoding(self, person_name, index):
        """Delete a specific encoding for a person"""
        if person_name not in self.known_faces or index >= len(self.known_faces[person_name]):
            return False
        
        person_dir = self.data_dir / person_name
        enc_info = self.known_faces[person_name][index]
        npy_path = person_dir / enc_info["filename"]
        
        if npy_path.exists():
            npy_path.unlink()
        
        self.known_faces[person_name].pop(index)
        
        if not self.known_faces[person_name]:
            del self.known_faces[person_name]
        
        self._save_metadata()
        return True
    
    def count_faces(self, person_name):
        """Count number of stored encodings for a person"""
        return len(self.known_faces.get(person_name, []))
