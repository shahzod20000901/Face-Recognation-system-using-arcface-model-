import cv2
import numpy as np
import insightface
from typing import List, Tuple, Optional, Dict
import os
import logging
from PIL import Image
import io
import base64
from app.core.gpu_config import gpu_config

logger = logging.getLogger(__name__)

class FaceService:
    def __init__(self):
        self.face_analyzer = None
        self.face_recognizer = None
        self.target_size = (112, 112)  # Standard size for face recognition
        
        # Initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize InsightFace models"""
        try:
            # Set model root to local models directory inside face_recognition_system
            import os
            current_dir = os.path.dirname(os.path.abspath(__file__))
            model_root = os.path.join(os.path.dirname(os.path.dirname(current_dir)), 'models')
            logger.info(f"Using model root: {model_root}")

            # Initialize with buffalo_l model (contains ArcFace w600k_r50)
            logger.info("Initializing InsightFace with buffalo_l model")
            self.face_analyzer = insightface.app.FaceAnalysis(name='buffalo_l', root=model_root)
            
            # Force CPU-only mode for stability on RTX 5070
            # GPU mode causes segfaults with repeated inference
            ctx_id = -1  # CPU only
            logger.info("InsightFace using CPU-only mode for stability")
            
            # Prepare with 640x640 det_size and lower threshold for better detection
            self.face_analyzer.prepare(ctx_id=ctx_id, det_size=(640, 640), det_thresh=0.3)
            
            logger.info("InsightFace models initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing InsightFace models: {e}")
            raise
    
    def detect_faces(self, image: np.ndarray) -> List[Dict]:
        """Detect faces in an image"""
        try:
            faces = self.face_analyzer.get(image)
            result = []
            for face in faces:
                face_data = {
                    'bbox': face.bbox.tolist(),
                    'det_score': face.det_score,
                    'landmark': face.landmark_2d_106.tolist() if hasattr(face, 'landmark_2d_106') else None,
                    'gender': face.gender if hasattr(face, 'gender') else None,
                    'age': face.age if hasattr(face, 'age') else None,
                    'embedding': face.embedding if hasattr(face, 'embedding') else None
                }
                result.append(face_data)
            return result
        except Exception as e:
            logger.error(f"Error detecting faces: {e}")
            return []
    
    def _is_pre_cropped_face(self, image: np.ndarray) -> bool:
        """Detect if image is pre-cropped aligned face (e.g., ms1m_112x112)"""
        height, width = image.shape[:2]
        # ms1m_112x112 and similar datasets have small, square, pre-aligned faces
        return height == 112 and width == 112
    
    def _extract_from_cropped_face(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract embedding directly from pre-cropped face image without detection"""
        try:
            import cv2
            
            # Ensure image is 112x112 (ArcFace input size)
            if image.shape[:2] != (112, 112):
                image = cv2.resize(image, (112, 112))
            
            # Method 1: Pad image to 640x640 to help detector find the face
            try:
                import gc
                # Create a larger canvas with the face in center (640x640 matches det_size)
                # This helps the detector which expects some context around the face
                target_size = 640
                padded = np.zeros((target_size, target_size, 3), dtype=np.uint8)
                y_offset = (target_size - 112) // 2
                x_offset = (target_size - 112) // 2
                padded[y_offset:y_offset+112, x_offset:x_offset+112] = image
                
                # Use default threshold (don't change it - causes segfault)
                faces = self.face_analyzer.get(padded)
                
                # Clean up padded image memory
                del padded
                gc.collect()
                
                if faces and len(faces) > 0:
                    face = faces[0]
                    if hasattr(face, 'embedding') and face.embedding is not None:
                        logger.info(f"Successfully extracted embedding using padded 640x640 method (det_score: {face.det_score:.3f})")
                        return face.embedding
            except Exception as e:
                logger.debug(f"Padded 640x640 method failed: {e}")
            
            # Method 2: Try recognition model directly if available
            try:
                if hasattr(self.face_analyzer, 'models') and 'recognition' in self.face_analyzer.models:
                    rec_model = self.face_analyzer.models['recognition']
                    
                    # The recognition model expects preprocessed input
                    # Try calling it with the image directly
                    if hasattr(rec_model, 'forward'):
                        import torch
                        # Convert to format expected by model
                        img_input = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        img_input = (img_input.astype(np.float32) - 127.5) / 127.5
                        # Add batch and channel dimensions
                        img_input = np.transpose(img_input, (2, 0, 1))  # HWC to CHW
                        img_input = np.expand_dims(img_input, axis=0)  # Add batch
                        
                        # Convert to tensor if using PyTorch backend
                        if hasattr(rec_model, 'session'):  # ONNX Runtime
                            embedding = rec_model.forward(img_input)
                            if embedding is not None:
                                logger.info(f"Successfully extracted embedding using rec_model.forward()")
                                return embedding
            except Exception as e:
                logger.debug(f"Direct recognition model method failed: {e}")
            
            logger.warning("All methods failed to extract embedding from cropped face")
            return None
            
        except Exception as e:
            logger.error(f"Error extracting from cropped face: {e}")
            return None
    
    def extract_embedding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract face embedding from image"""
        try:
            # Check if pre-cropped image first
            is_cropped = self._is_pre_cropped_face(image)
            
            # Detect faces first
            faces = self.detect_faces(image)
            
            # For pre-cropped images with no detection, try direct extraction
            if not faces and is_cropped:
                logger.info(f"No detection on pre-cropped {image.shape[1]}x{image.shape[0]} image - using direct extraction")
                embedding = self._extract_from_cropped_face(image)
                if embedding is not None:
                    return embedding / np.linalg.norm(embedding)
                return None
            
            if not faces:
                return None
            
            # Get best face (highest detection score)
            best_face = max(faces, key=lambda f: f['det_score'])
            
            # Use lenient threshold for all images to avoid missing detections
            if best_face['det_score'] < 0.3:
                # For pre-cropped images, try padded extraction as fallback
                if is_cropped:
                    logger.info(f"Low detection score on pre-cropped image ({best_face['det_score']:.3f}) - trying padded extraction")
                    embedding = self._extract_from_cropped_face(image)
                    if embedding is not None:
                        return embedding / np.linalg.norm(embedding)
                
                logger.warning(f"Low detection score: {best_face['det_score']:.3f} (threshold: 0.3)")
                return None
            
            # Return embedding
            embedding = best_face['embedding']
            if embedding is not None:
                # Normalize embedding
                embedding = embedding / np.linalg.norm(embedding)
                return embedding
            
            return None
        except Exception as e:
            logger.error(f"Error extracting embedding: {e}")
            return None
    
    def process_image_for_registration(self, image_data: bytes) -> Tuple[Optional[np.ndarray], bool]:
        """Process image for face registration"""
        try:
            # Convert bytes to numpy array
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                logger.error("Failed to decode image")
                return None, False
            
            # Detect faces with InsightFace first
            faces = self.detect_faces(image)
            
            # Check if this is a pre-cropped face image
            is_cropped = self._is_pre_cropped_face(image)
            
            if not faces and is_cropped:
                # For pre-cropped aligned faces (ms1m_112x112), detection may fail
                # Try to extract embedding directly using the recognition model
                logger.info(f"Detection failed on pre-cropped {image.shape[1]}x{image.shape[0]} image - trying direct embedding extraction")
                embedding = self._extract_from_cropped_face(image)
                if embedding is not None:
                    # Normalize embedding
                    embedding = embedding / np.linalg.norm(embedding)
                    return embedding, True
                else:
                    logger.error("Direct embedding extraction failed for pre-cropped image")
                    return None, False
            
            if not faces:
                logger.warning("InsightFace failed to detect faces - rejecting image for registration")
                logger.error("No face detected in image - cannot create embedding")
                return None, False
            
            # InsightFace detected faces - use original logic
            best_face = max(faces, key=lambda f: f['det_score'])
            
            # Use lenient threshold for all images
            if best_face['det_score'] < 0.3:
                # For pre-cropped images, try padded extraction as fallback
                if is_cropped:
                    logger.info(f"Low detection score ({best_face['det_score']:.3f}) - trying padded extraction")
                    embedding = self._extract_from_cropped_face(image)
                    if embedding is not None:
                        embedding = embedding / np.linalg.norm(embedding)
                        return embedding, True
                
                logger.warning(f"Low detection score: {best_face['det_score']:.3f} (threshold: 0.3)")
                return None, False
            
            # Extract embedding
            embedding = best_face['embedding']
            
            # Normalize embedding
            embedding = embedding / np.linalg.norm(embedding)
            
            return embedding, True
            
        except Exception as e:
            logger.error(f"Error processing image for registration: {e}")
            return None, False
    
    def average_embeddings(self, embeddings: List[np.ndarray]) -> np.ndarray:
        """Average multiple embeddings for better face recognition"""
        if not embeddings:
            raise ValueError("No embeddings provided")
        
        if len(embeddings) == 1:
            return embeddings[0]
        
        # Ensure all embeddings have the same shape
        # Reshape all embeddings to the same shape (flatten if needed)
        reshaped_embeddings = []
        for emb in embeddings:
            if len(emb.shape) > 1:
                # Flatten multi-dimensional embeddings
                reshaped_emb = emb.flatten()
            else:
                reshaped_emb = emb
            reshaped_embeddings.append(reshaped_emb)
        
        # Stack embeddings and compute mean
        stacked_embeddings = np.stack(reshaped_embeddings)
        avg_embedding = np.mean(stacked_embeddings, axis=0)
        
        # Normalize the averaged embedding
        avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
        
        logger.info(f"Averaged {len(embeddings)} embeddings into single embedding")
        return avg_embedding
    
    def process_image_for_recognition(self, image_data: bytes) -> Tuple[Optional[np.ndarray], bool]:
        """Process image for face recognition"""
        try:
            # Convert bytes to numpy array
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                logger.error("Failed to decode image")
                return None, False
            
            # Extract embedding
            embedding = self.extract_embedding(image)
            
            if embedding is None:
                return None, False
            
            return embedding, True
            
        except Exception as e:
            logger.error(f"Error processing image for recognition: {e}")
            return None, False
    
    def validate_image(self, image_data: bytes) -> Tuple[bool, str]:
        """Validate image for face registration"""
        try:
            # Convert bytes to numpy array
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return False, "Invalid image format"
            
            # Check image size
            height, width = image.shape[:2]
            
            # Special handling for pre-cropped aligned faces (ms1m_112x112 format)
            if height == 112 and width == 112:
                logger.info(f"Pre-cropped aligned face detected ({width}x{height}) - accepting for embedding extraction")
                return True, "Pre-cropped face image accepted"
            
            if height < 100 or width < 100:
                return False, "Image too small (minimum 100x100)"
            
            # Check file size (approximate)
            if len(image_data) > 750 * 1024:  # 750KB
                return False, "Image too large (maximum 750KB)"
            
            # Try face detection with more lenient approach
            try:
                # First try InsightFace
                faces = self.detect_faces(image)
                
                if faces and len(faces) > 0:
                    if len(faces) > 1:
                        return False, "Multiple faces detected. Only one person allowed per image."
                    logger.info(f"InsightFace detected {len(faces)} face(s)")
                    return True, "Image is valid"
            except Exception as e:
                logger.warning(f"InsightFace detection failed: {e}")
            
            # Fallback to OpenCV with very lenient parameters
            logger.warning("InsightFace failed to detect faces, trying OpenCV...")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Try multiple face detection approaches with very lenient parameters
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

            # Very lenient parameters
            opencv_faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.01, minNeighbors=1, minSize=(10, 10), maxSize=(1000, 1000)
            )

            # If no faces found, try even more lenient
            if len(opencv_faces) == 0:
                opencv_faces = face_cascade.detectMultiScale(
                    gray, scaleFactor=1.01, minNeighbors=1, minSize=(5, 5), maxSize=(1000, 1000)
                )

            # Try profile face detection
            if len(opencv_faces) == 0:
                profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
                opencv_faces = profile_cascade.detectMultiScale(
                    gray, scaleFactor=1.01, minNeighbors=1, minSize=(10, 10), maxSize=(1000, 1000)
                )

            # Try even more aggressive detection with different parameters
            if len(opencv_faces) == 0:
                opencv_faces = face_cascade.detectMultiScale(
                    gray, scaleFactor=1.05, minNeighbors=0, minSize=(1, 1), maxSize=(2000, 2000)
                )

            # Try with different cascade
            if len(opencv_faces) == 0:
                alt_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')
                opencv_faces = alt_cascade.detectMultiScale(
                    gray, scaleFactor=1.01, minNeighbors=1, minSize=(5, 5), maxSize=(1000, 1000)
                )

            # Last resort - accept any image that's not too small
            if len(opencv_faces) == 0:
                height, width = image.shape[:2]
                if height >= 50 and width >= 50:
                    logger.warning("No face detected, but accepting image for processing")
                    return True, "Image accepted for processing (no face detected)"
                else:
                    return False, "No face detected in image"

            if len(opencv_faces) > 1:
                return False, "Multiple faces detected. Only one person allowed per image."

            logger.info(f"OpenCV detected {len(opencv_faces)} face(s)")
            return True, "Image is valid (detected with OpenCV)"
            
        except Exception as e:
            logger.error(f"Error validating image: {e}")
            return False, f"Validation error: {str(e)}"


# Global face service instance
face_service = FaceService()
