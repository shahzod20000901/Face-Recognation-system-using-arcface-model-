import logging
import sys
from datetime import datetime
import os


def setup_logging():
    """Setup comprehensive logging configuration"""
    
    # Create logs directory if it doesn't exist
    os.makedirs('logs', exist_ok=True)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
    )
    
    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler for general logs
    file_handler = logging.FileHandler('logs/app.log')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    
    # File handler for error logs
    error_handler = logging.FileHandler('logs/errors.log')
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)
    root_logger.addHandler(error_handler)
    
    # Suppress some noisy loggers
    logging.getLogger('uvicorn').setLevel(logging.WARNING)
    logging.getLogger('sqlalchemy.engine').setLevel(logging.WARNING)
    
    return root_logger


# Setup logging on import
logger = setup_logging()


class LoggerMixin:
    """Mixin class to add logging capabilities to other classes"""
    
    @property
    def logger(self):
        if not hasattr(self, '_logger'):
            self._logger = logging.getLogger(self.__class__.__name__)
        return self._logger


def log_function_call(func):
    """Decorator to log function calls"""
    def wrapper(*args, **kwargs):
        logger.info(f"Calling {func.__name__} with args: {args}, kwargs: {kwargs}")
        try:
            result = func(*args, **kwargs)
            logger.info(f"{func.__name__} completed successfully")
            return result
        except Exception as e:
            logger.error(f"{func.__name__} failed with error: {str(e)}")
            raise
    return wrapper


def log_api_request(request):
    """Log API request details"""
    logger.info(f"API Request: {request.method} {request.url}")
    logger.info(f"Headers: {dict(request.headers)}")
    if hasattr(request, 'query_params'):
        logger.info(f"Query params: {dict(request.query_params)}")


def log_api_response(response):
    """Log API response details"""
    logger.info(f"API Response: Status {response.status_code}")
    if hasattr(response, 'body'):
        logger.info(f"Response body: {response.body}")


def log_face_processing(image_size: int, face_count: int, processing_time: float):
    """Log face processing details"""
    logger.info(f"Face processing - Image size: {image_size} bytes, Faces detected: {face_count}, Time: {processing_time:.2f}s")


def log_faiss_operation(operation: str, vector_count: int, processing_time: float):
    """Log FAISS operations"""
    logger.info(f"FAISS {operation} - Vectors: {vector_count}, Time: {processing_time:.2f}s")


def log_database_operation(operation: str, table: str, record_count: int = None):
    """Log database operations"""
    if record_count:
        logger.info(f"DB {operation} on {table} - {record_count} records")
    else:
        logger.info(f"DB {operation} on {table}")


def log_authentication_attempt(username: str, success: bool, ip_address: str = None):
    """Log authentication attempts"""
    status = "SUCCESS" if success else "FAILED"
    log_msg = f"Auth attempt - User: {username}, Status: {status}"
    if ip_address:
        log_msg += f", IP: {ip_address}"
    
    if success:
        logger.info(log_msg)
    else:
        logger.warning(log_msg)


def log_error_with_context(error: Exception, context: dict = None):
    """Log errors with additional context"""
    error_info = {
        'error_type': type(error).__name__,
        'error_message': str(error),
        'timestamp': datetime.now().isoformat()
    }
    
    if context:
        error_info.update(context)
    
    logger.error(f"Error occurred: {error_info}", exc_info=True)
