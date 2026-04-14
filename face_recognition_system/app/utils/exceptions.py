from fastapi import HTTPException, status
from typing import Optional, Dict, Any


class FaceRecognitionException(Exception):
    """Base exception for face recognition system"""
    
    def __init__(self, message: str, status_code: int = 500, details: Optional[Dict[str, Any]] = None):
        self.message = message
        self.status_code = status_code
        self.details = details or {}
        super().__init__(self.message)


class DatabaseException(FaceRecognitionException):
    """Database related exceptions"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=500, details=details)


class ValidationException(FaceRecognitionException):
    """Validation related exceptions"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=400, details=details)


class FaceDetectionException(FaceRecognitionException):
    """Face detection related exceptions"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=400, details=details)


class FAISSException(FaceRecognitionException):
    """FAISS vector database exceptions"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=500, details=details)


class AuthenticationException(FaceRecognitionException):
    """Authentication related exceptions"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=401, details=details)


class AuthorizationException(FaceRecognitionException):
    """Authorization related exceptions"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=403, details=details)


class NotFoundException(FaceRecognitionException):
    """Resource not found exceptions"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=404, details=details)


class ImageProcessingException(FaceRecognitionException):
    """Image processing related exceptions"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=400, details=details)


class PersonAlreadyExistsException(FaceRecognitionException):
    """Person already exists exception"""
    
    def __init__(self, jshshir: str):
        message = f"Person with JSHSHIR {jshshir} already exists"
        super().__init__(message, status_code=409, details={"jshshir": jshshir})


class DepartmentHasPersonsException(FaceRecognitionException):
    """Department has persons exception"""
    
    def __init__(self, department_id: int, person_count: int):
        message = f"Department {department_id} has {person_count} persons. Cannot delete."
        super().__init__(message, status_code=400, details={"department_id": department_id, "person_count": person_count})


class DepartmentHasChildrenException(FaceRecognitionException):
    """Department has children exception"""
    
    def __init__(self, department_id: int, children_count: int):
        message = f"Department {department_id} has {children_count} sub-departments. Cannot delete."
        super().__init__(message, status_code=400, details={"department_id": department_id, "children_count": children_count})


class MaxImagesException(FaceRecognitionException):
    """Maximum images per person exceeded exception"""
    
    def __init__(self, current: int, maximum: int):
        message = f"Maximum {maximum} images allowed per person. Currently has {current}."
        super().__init__(message, status_code=400, details={"current": current, "maximum": maximum})


class MaxEmbeddingsException(FaceRecognitionException):
    """Maximum embeddings per person exceeded exception"""
    
    def __init__(self, current: int, maximum: int):
        message = f"Maximum {maximum} embeddings allowed per person. Currently has {current}."
        super().__init__(message, status_code=400, details={"current": current, "maximum": maximum})


class InvalidImageException(FaceRecognitionException):
    """Invalid image exception"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=400, details=details)


class NoFaceDetectedException(FaceRecognitionException):
    """No face detected exception"""
    
    def __init__(self, message: str = "No face detected in image"):
        super().__init__(message, status_code=400)


class ImageSizeExceededException(FaceRecognitionException):
    """Image size exceeded exception"""
    
    def __init__(self, size: int, max_size: int):
        message = f"Image size {size} bytes exceeds maximum {max_size} bytes"
        super().__init__(message, status_code=400, details={"size": size, "max_size": max_size})


def create_http_exception(exc: FaceRecognitionException) -> HTTPException:
    """Convert custom exception to HTTPException"""
    return HTTPException(
        status_code=exc.status_code,
        detail={
            "message": exc.message,
            "details": exc.details
        }
    )
