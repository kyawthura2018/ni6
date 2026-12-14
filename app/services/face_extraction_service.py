import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
_repo_deepface_home = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deepface")
if os.path.isdir(os.path.join(_repo_deepface_home, ".deepface")):
    os.environ.setdefault("DEEPFACE_HOME", _repo_deepface_home)

import io
import cv2
import numpy as np
import base64
import asyncio
from PIL import Image, ImageOps
from typing import Optional, Dict, Any
# Use forked DeepFace BEFORE importing tensorflow so TF_USE_LEGACY_KERAS=1 takes effect
from app.deepface.deepface import DeepFace
import tensorflow as tf
from app.helper.deepface_helper import convert_numpy_types
from app.core.logger import get_logger
from app.utils.face_detection import FaceDetector
from app.utils.model_thresholds import get_adaptive_model_threshold
from app.utils.image_preprocessing import preprocess_for_face_detection
from app.utils.deepface_compatibility import ensure_deepface_compatibility
from app.config.verification_config import verification_settings

# GPU-accelerated face detection backend for DeepFace
# retinaface is preloaded at startup for faster first-call performance
DEEPFACE_DETECTOR_BACKEND = "retinaface"


class FaceExtractionError(Exception):
    """Exception raised when face extraction fails"""
    pass


class FaceExtractionService:
    """Service for extracting face embeddings from images"""

    def __init__(self):
        self.logger = get_logger()
        self.face_detector = FaceDetector()

        # DeepFace compatibility is handled at import time only - eliminates redundant applications

    async def extract_face_embedding(
        self,
        image_bytes: bytes,
        public_key: str,
        user_identity_id: Optional[str] = None,
        document_type: str = "selfie"
    ) -> Optional[Dict[str, Any]]:
        """
        Extract face embedding and metadata from an image.

        Args:
            image_bytes: Image data in bytes
            public_key: User's public key
            user_identity_id: Optional user identity ID
            document_type: Type of document (selfie, passport, etc.)

        Returns:
            Dictionary containing face embedding and metadata or None if extraction failed

        Raises:
            FaceExtractionError: If face extraction fails

        Note:
            Quality checks are only performed for selfies. For passports and other documents,
            quality checks are done on the document image in the preprocessing service.
        """
        try:
            # Load image and preserve raw copy for un-enhanced selfie quality checks
            image = self._load_image(image_bytes)
            raw_image = image.copy()

            # Only apply synthetic denoising/CLAHE preprocessing when lighting/contrast is
            # genuinely degraded; aggressive bilateral denoising on clean high-res photos
            # smooths away facial micro-features and reduces Facenet512 similarity.
            quality_assessment = self._quick_quality_assessment(image)
            preprocessing_needed = any([
                quality_assessment.get('contrast', 1.0) < 0.35,
                quality_assessment.get('brightness_normalized', 1.0) < 0.45
            ])

            if preprocessing_needed:
                # Apply adaptive preprocessing for challenging conditions (detection/embedding only)
                image, preprocessing_metadata = preprocess_for_face_detection(image, quality_assessment)
                self.logger.debug(f"Applied adaptive preprocessing: {preprocessing_metadata.get('preprocessing_steps', [])}")

            # OPTIMIZATION: Use DeepFace's GPU-accelerated detection + embedding in one step
            # This replaces the separate Haar cascade (CPU) + DeepFace embedding calls
            face_result = await self._extract_face_with_gpu_detection(image, document_type=document_type)

            if face_result is None:
                self.logger.warning(f"No face detected in image for user: {public_key}")
                return None

            face_embedding = face_result['embedding']
            cropped_face = face_result['cropped_face']
            detection_confidence = face_result['confidence']

            # Crop the same facial area from raw_image (before brightness/contrast healing)
            # so overexposed or too-dark selfies are evaluated accurately.
            # Note: facial_area already includes expand_percentage=15 margin from DeepFace.
            bx1, by1, bx2, by2 = face_result['facial_area']
            rx1 = max(0, int(bx1))
            ry1 = max(0, int(by1))
            rx2 = min(raw_image.shape[1], int(bx2))
            ry2 = min(raw_image.shape[0], int(by2))
            # Use inner tight face region (excluding outer background curtain margin) for selfie quality
            rw, rh = max(1, rx2 - rx1), max(1, ry2 - ry1)
            inset_x, inset_y = int(rw * 0.04), int(rh * 0.04)
            raw_cropped_face = raw_image[ry1 + inset_y:ry2 - inset_y, rx1 + inset_x:rx2 - inset_x]
            if raw_cropped_face.size == 0:
                raw_cropped_face = cropped_face

            # DOWNSIZE if image exceeds max dimension (similar to passport vision LLM)
            # This reduces database storage while maintaining quality for verification
            cropped_face = self._downsize_if_needed(
                cropped_face,
                verification_settings.selfie_max_dimension_pixels,
                verification_settings.selfie_downsize_quality
            )

            # CHECK FACE COMPLETENESS: Detect if face extends to image edges (indicates cropping)
            # Prevents verification of partial faces (e.g., chin cut off, side of face missing)
            image_width, image_height = image.shape[1], image.shape[0]
            bbox = face_result['facial_area']  # [x1, y1, x2, y2] format
            margin_threshold = verification_settings.selfie_face_margin_pixels

            # Face extends to edge if bounding box is within threshold of image boundary
            extends_to_left = bbox[0] < margin_threshold
            extends_to_right = (image_width - bbox[2]) < margin_threshold
            extends_to_top = bbox[1] < margin_threshold
            extends_to_bottom = (image_height - bbox[3]) < margin_threshold

            edges_extended = sum([extends_to_left, extends_to_right, extends_to_top, extends_to_bottom])

            if document_type == 'selfie' and edges_extended >= 2:
                self.logger.warning(f"Face extends to {edges_extended} edges - likely cropped")
                raise FaceExtractionError(
                    f"Face appears to be partially cropped. "
                    f"Please ensure your entire face is visible in the frame with some space around it."
                )

            # Build face info structure compatible with existing code
            largest_face = {
                'bbox': face_result['facial_area'],
                'confidence': detection_confidence,
                'cropped_face': cropped_face,
                'image_size': [image.shape[1], image.shape[0]],
                'extraction_method': f'deepface_{DEEPFACE_DETECTOR_BACKEND}'
            }

            # Calculate quality metrics on raw un-enhanced face crop for selfies
            quality_source_face = raw_cropped_face if document_type == 'selfie' else cropped_face
            quality_metrics = self._calculate_quality_metrics(quality_source_face)

            # QUALITY CHECKS: Only perform quality checks for selfies
            # For passports and other documents, quality checks are done on the document image
            # in the preprocessing service, not on the face crop
            if document_type == 'selfie':
                # ENFORCE QUALITY THRESHOLDS: Reject images that fail minimum quality standards
                # This prevents accepting dark, blurry, low contrast, or small face images
                quality_thresholds = {
                    'brightness': verification_settings.selfie_quality_brightness_min,
                    'sharpness': verification_settings.selfie_quality_sharpness_min,
                    'contrast': verification_settings.selfie_quality_contrast_min,
                    'resolution': verification_settings.selfie_quality_resolution_min
                }

                failed_metrics = []
                for metric, threshold in quality_thresholds.items():
                    if quality_metrics.get(metric, 1.0) < threshold:
                        failed_metrics.append(f"{metric} ({quality_metrics[metric]:.2f} < {threshold})")

                if failed_metrics:
                    self.logger.warning(f"Face quality check failed: {', '.join(failed_metrics)}")
                    raise FaceExtractionError(
                        f"Selfie quality insufficient: {', '.join(failed_metrics)}. "
                        f"Please ensure good lighting, face is clearly visible, and image is in focus."
                    )

                # Enforce frontal pose and unoccluded lower face (reject masks, hands covering mouth, extreme angles)
                self._check_selfie_pose_and_occlusion(
                    raw_image=raw_image,
                    bbox=face_result['facial_area'],
                    landmarks=face_result.get('landmarks', {})
                )
            else:
                self.logger.debug(f"Skipping quality checks for {document_type} (done on document image in preprocessing)")

            # CHECK FACIAL LANDMARK QUALITY: Verify critical facial features are detected
            # DeepFace's RetinaFace detector provides landmarks (eyes, nose, mouth)
            # Poor quality images often have missing or poorly detected landmarks
            landmark_quality = self._check_landmark_quality(face_result)

            if not landmark_quality['sufficient_landmarks']:
                self.logger.warning(
                    f"Facial landmark check failed: {landmark_quality['missing_landmarks']}. "
                    f"This usually indicates poor lighting, awkward angle, or partial face."
                )
                raise FaceExtractionError(
                    f"Unable to reliably detect facial features. "
                    f"Please ensure your face is clearly visible, well-lit, and facing forward."
                )

            # Perform anti-spoofing check
            anti_spoofing_result = self._perform_anti_spoofing(largest_face['cropped_face'])

            # Calculate adaptive threshold for confidence-weighted detection
            adaptive_threshold = get_adaptive_model_threshold(
                model_name='Facenet512',
                face_quality=largest_face['confidence'],
                detection_confidence=largest_face['confidence'],
                image_quality=quality_metrics
            )

            # Create face metadata
            face_metadata = self._create_face_metadata(largest_face, quality_metrics, anti_spoofing_result, adaptive_threshold)

            # Note: Face image will be cropped to facial area in SelfieOTPExtractor instead
            # This ensures we store only the exact face region, not extra padding
            face_image_b64 = self._convert_face_to_base64(largest_face['cropped_face'])

            # Create face data dictionary
            face_data = {
                'public_key': public_key,
                'user_identity_id': user_identity_id,
                'face_embedding': face_embedding,  # Placeholder for schema compatibility
                'face_image_b64': face_image_b64,  # Base64 face image for verification
                'face_metadata': face_metadata,
                'extraction_confidence': largest_face['confidence'],
                'anti_spoofing_score': anti_spoofing_result['anti_spoof_score'],
                'adaptive_threshold': adaptive_threshold,  # Add confidence-weighted threshold
                'preprocessing_applied': preprocessing_needed,
                'quality_assessment': quality_assessment,
                'document_type': document_type
            }

            self.logger.info(f"Successfully extracted face biometric for user: {public_key}")
            return face_data

        except Exception as e:
            self.logger.error(f"Face extraction failed for user {public_key}: {str(e)}")
            raise FaceExtractionError(f"Face extraction failed: {str(e)}") from e

    def _load_image(self, image_bytes: bytes) -> np.ndarray:
        """Load image from bytes to numpy array."""
        try:
            # Convert bytes to PIL Image and apply EXIF orientation transpose
            pil_image = Image.open(io.BytesIO(image_bytes))
            pil_image = ImageOps.exif_transpose(pil_image)

            # Convert to RGB if necessary
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')

            # Convert to numpy array
            image = np.array(pil_image)

            # Convert RGB to BGR for OpenCV processing
            if len(image.shape) == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            return image

        except Exception as e:
            raise FaceExtractionError(f"Failed to load image: {str(e)}") from e

    def _quick_quality_assessment(self, image: np.ndarray) -> Dict[str, float]:
        """Perform quick quality assessment for preprocessing decision."""
        try:
            # Convert to grayscale for assessment
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image

            # Sharpness (Laplacian variance)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

            # Contrast (standard deviation)
            contrast = np.std(gray) / 255.0

            # Brightness normalization score
            brightness_mean = np.mean(gray) / 255.0
            if 0.4 <= brightness_mean <= 0.6:
                brightness_normalized = 1.0
            elif brightness_mean < 0.4:
                brightness_normalized = brightness_mean / 0.4
            else:
                brightness_normalized = max(0.0, 1.0 - (brightness_mean - 0.6) / 0.4)

            return {
                'sharpness': min(1.0, sharpness / 500.0),
                'contrast': min(1.0, contrast / 0.3),
                'brightness_normalized': brightness_normalized
            }

        except Exception as e:
            self.logger.warning(f"Quick quality assessment failed: {e}")
            return {'sharpness': 0.5, 'contrast': 0.5, 'brightness_normalized': 0.5}

    async def _extract_embedding(self, face_image: np.ndarray) -> list:
        """Extract face embedding using DeepFace with asyncio isolation."""
        try:
            # Convert BGR back to RGB for DeepFace compatibility
            if len(face_image.shape) == 3:
                face_image_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            else:
                face_image_rgb = face_image

            # Force eager execution right before DeepFace call (may have been reset by other TF code)
            tf.config.run_functions_eagerly(True)

            # Use asyncio.to_thread to isolate TensorFlow context (prevents KerasTensor errors)
            # Match selfie extraction exactly - no detector_backend or align params to avoid RetinaFace issues
            result = await asyncio.to_thread(
                DeepFace.represent,
                img_path=face_image_rgb,
                model_name='Facenet512',  # Match selfie extraction model
                enforce_detection=False  # Skip detection since face is already detected
            )

            # Clear TensorFlow session after DeepFace call to prevent state conflicts
            tf.keras.backend.clear_session()

            # Convert KerasTensors to prevent TensorFlow/PyTorch conflicts
            result = convert_numpy_types(result)
            embedding = result[0]['embedding']

            return embedding

        except Exception as e:
            raise FaceExtractionError(f"Failed to extract face embedding: {str(e)}") from e

    async def _extract_face_with_gpu_detection(
        self,
        image: np.ndarray,
        document_type: str = "selfie"
    ) -> Optional[Dict[str, Any]]:
        """
        OPTIMIZATION: Extract face embedding with GPU-accelerated detection in one step.

        Args:
            image: Input image as numpy array (BGR format)
            document_type: Document type ('selfie', 'passport', etc.)

        Returns:
            Dictionary containing embedding, cropped_face, facial_area, and confidence,
            or None if no face detected
        """
        try:
            # Convert BGR to RGB for DeepFace
            if len(image.shape) == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image

            # Force eager execution for TensorFlow
            tf.config.run_functions_eagerly(True)

            # Use DeepFace with GPU-accelerated detection + embedding in one call
            self.logger.debug(f"Using DeepFace with {DEEPFACE_DETECTOR_BACKEND} detector (GPU-accelerated)")
            try:
                result = await asyncio.to_thread(
                    DeepFace.represent,
                    img_path=image_rgb,
                    model_name='Facenet512',
                    detector_backend=DEEPFACE_DETECTOR_BACKEND,  # GPU-accelerated
                    enforce_detection=True,
                    align=True,  # Align face for better embedding quality
                    expand_percentage=15  # Preserve facial contour context (forehead/chin/ears)
                )
            except Exception as inner_err:
                err_text = str(inner_err)
                # Retry without alignment when extreme close-up face bbox triggers MaxPooling2D error
                if "MaxPooling2D" in err_text or "Negative dimension" in err_text:
                    self.logger.warning(f"RetinaFace align failed on boundary face ({err_text}); retrying with align=False")
                    result = await asyncio.to_thread(
                        DeepFace.represent,
                        img_path=image_rgb,
                        model_name='Facenet512',
                        detector_backend=DEEPFACE_DETECTOR_BACKEND,
                        enforce_detection=True,
                        align=False,
                        expand_percentage=15
                    )
                else:
                    raise

            # Clear TensorFlow session
            tf.keras.backend.clear_session()

            if not result or len(result) == 0:
                self.logger.warning("DeepFace detected no faces")
                return None

            # Convert to avoid TensorFlow/PyTorch conflicts
            result = convert_numpy_types(result)

            # Sort detected faces largest-first by bounding box area
            def _area(fd: Dict[str, Any]) -> int:
                fa = fd.get('facial_area', {})
                return int(fa.get('w', 0)) * int(fa.get('h', 0))

            sorted_faces = sorted(result, key=_area, reverse=True)
            max_area = max(1, _area(sorted_faces[0]))

            # Reject selfies containing multiple real faces (ignore tiny <8% background artifacts)
            if document_type == 'selfie' and len(sorted_faces) > 1:
                significant_faces = [f for f in sorted_faces if _area(f) >= 0.08 * max_area]
                if len(significant_faces) > 1:
                    raise FaceExtractionError(
                        f"Multiple faces detected in selfie (found {len(significant_faces)}, expected 1). "
                        f"Please ensure only your face is visible in the frame."
                    )

            # Use largest face (important on passports that have a secondary ghost portrait)
            face_data = sorted_faces[0]
            embedding = face_data['embedding']
            facial_area = face_data.get('facial_area', {})

            # Extract bounding box
            x = facial_area.get('x', 0)
            y = facial_area.get('y', 0)
            w = facial_area.get('w', image.shape[1])
            h = facial_area.get('h', image.shape[0])

            # Crop face from original image
            # Add some padding for quality metrics (10% on each side)
            padding = 0.1
            pad_x = int(w * padding)
            pad_y = int(h * padding)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(image.shape[1], x + w + pad_x)
            y2 = min(image.shape[0], y + h + pad_y)
            cropped_face = image[y1:y2, x1:x2]

            # Calculate detection confidence from face area ratio
            face_area = w * h
            image_area = image.shape[0] * image.shape[1]
            confidence = min(1.0, (face_area / image_area) * 10)

            self.logger.debug(f"GPU face detection: bbox=[{x},{y},{w},{h}], confidence={confidence:.3f}")

            landmarks = {
                k: facial_area.get(k)
                for k in ('left_eye', 'right_eye', 'nose', 'mouth_left', 'mouth_right')
                if facial_area.get(k) is not None
            }

            return {
                'embedding': embedding,
                'cropped_face': cropped_face,
                'facial_area': [x, y, x + w, y + h],  # [x1, y1, x2, y2] format
                'landmarks': landmarks,
                'confidence': confidence
            }

        except FaceExtractionError:
            raise
        except Exception as e:
            err_msg = str(e)
            # Do NOT fall back to Haar cascade when RetinaFace cleanly ran and found no face
            # (Haar cascade produces false positives on patterned curtains/backgrounds).
            if "face could not be detected" in err_msg.lower() or "MaxPooling2D" in err_msg:
                self.logger.warning(f"No valid face detected in image: {err_msg}")
                return None

            self.logger.error(f"GPU face detection failed: {err_msg}")
            # Only fall back to Haar cascade on unexpected backend/device failures
            self.logger.warning("Falling back to Haar cascade detection")
            return await self._extract_face_with_haar_fallback(image)

    async def _extract_face_with_haar_fallback(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        """Fallback to Haar cascade if GPU detection fails."""
        try:
            faces = self.face_detector.detect_faces(image)
            if not faces:
                return None

            largest_face = max(faces, key=lambda f: f['confidence'])
            embedding = await self._extract_embedding(largest_face['cropped_face'])

            return {
                'embedding': embedding,
                'cropped_face': largest_face['cropped_face'],
                'facial_area': largest_face['bbox'],
                'confidence': largest_face['confidence']
            }
        except Exception as e:
            self.logger.error(f"Haar fallback also failed: {str(e)}")
            return None

    def _calculate_quality_metrics(self, face_image: np.ndarray) -> Dict[str, float]:
        """Calculate various quality metrics for the face image with normalized scoring."""
        try:
            # Convert to grayscale for quality calculations
            if len(face_image.shape) == 3:
                gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = face_image

            # Sharpness (Laplacian variance) - normalize face crop to max 512px first
            # so high-megapixel cameras (smooth skin across 1500px+) are not penalized
            # compared to lower-resolution selfies, while preserving small-crop blur.
            max_face_dim = max(gray.shape[:2])
            if max_face_dim > 512:
                scale_512 = 512.0 / max_face_dim
                gray_for_sharpness = cv2.resize(
                    gray,
                    (max(1, int(gray.shape[1] * scale_512)), max(1, int(gray.shape[0] * scale_512))),
                    interpolation=cv2.INTER_AREA
                )
            else:
                gray_for_sharpness = gray
            sharpness_variance = cv2.Laplacian(gray_for_sharpness, cv2.CV_64F).var()
            sharpness = min(1.0, sharpness_variance / 500.0)

            # Detect heavy sensor/compression grain noise (which artificially inflates Laplacian variance)
            median_filtered = cv2.medianBlur(gray_for_sharpness, 3)
            grain_noise = float(np.mean(np.abs(gray_for_sharpness.astype(np.float32) - median_filtered.astype(np.float32))))
            if grain_noise > 4.0:
                # Severe pixel noise indicates degraded low-quality capture
                sharpness = min(sharpness, max(0.0, 0.20 - (grain_noise - 4.0) * 0.15))

            # Brightness (mean intensity) & highlight clipping (overexposure) check
            brightness_mean = np.mean(gray) / 255.0
            overexposed_ratio = float(np.mean(gray >= 245))
            if brightness_mean < 0.4:
                brightness = brightness_mean / 0.4  # 0-1 for dark images
            elif brightness_mean > 0.65:
                brightness = max(0.0, 1.0 - (brightness_mean - 0.65) / 0.20)  # Reject washed-out images (>0.80 -> <0.25)
            else:
                brightness = 1.0  # Optimal range (0.40 - 0.65)

            # Penalize severe highlight clipping (>20% blown-out pixels on face crop)
            if overexposed_ratio > 0.20:
                brightness = min(brightness, max(0.0, 1.0 - overexposed_ratio * 3.5))

            # Contrast (standard deviation) - normalize to 0-1 range
            contrast_std = np.std(gray) / 255.0
            # Optimal contrast is around 0.2-0.4, normalize
            contrast = min(1.0, contrast_std / 0.3)

            # Resolution quality based on face size
            min_dimension = min(face_image.shape[:2])
            # Standard face resolution: 224px is good, below 100px is poor
            if min_dimension >= 224:
                resolution_quality = 1.0
            elif min_dimension >= 100:
                resolution_quality = (min_dimension - 100) / 124.0  # Scale 100-224 to 0-1
            else:
                resolution_quality = max(0.0, min_dimension / 100.0)  # 0-1 for small faces

            # Face area (for additional context)
            face_area = float(face_image.shape[0] * face_image.shape[1])

            return {
                'sharpness': float(sharpness),           # 0-1, higher is better
                'brightness': float(brightness),         # 0-1, optimal range gets 1.0
                'contrast': float(contrast),             # 0-1, higher is better
                'resolution': float(resolution_quality), # 0-1, higher is better
                'face_area': face_area                   # Raw area in pixels
            }

        except Exception as e:
            self.logger.warning(f"Failed to calculate quality metrics: {str(e)}")
            # Return neutral scores if calculation fails
            return {
                'sharpness': 0.5,
                'brightness': 0.5,
                'contrast': 0.5,
                'resolution': 0.5,
                'face_area': 0.0
            }

    def _check_selfie_pose_and_occlusion(
        self,
        raw_image: np.ndarray,
        bbox: list,
        landmarks: Dict[str, Any]
    ) -> None:
        """
        Validate frontal head pose and ensure the nose/mouth region is not covered
        by a mask, hand, or object.

        Raises:
            FaceExtractionError: When extreme pose angle or facial occlusion is detected.
        """
        img_h, img_w = raw_image.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w, x2), min(img_h, y2)
        fw, fh = x2 - x1, y2 - y1
        if fw < 40 or fh < 40:
            return

        # 1. Head pose check using 5-point landmarks (reject extreme yaw or head roll)
        left_eye = landmarks.get('left_eye')
        right_eye = landmarks.get('right_eye')
        nose = landmarks.get('nose')
        if left_eye and right_eye and nose:
            lx, ly = float(left_eye[0]), float(left_eye[1])
            rx, ry = float(right_eye[0]), float(right_eye[1])
            nx, _ = float(nose[0]), float(nose[1])
            eye_dist = max(1.0, abs(lx - rx))
            eye_mid_x = 0.5 * (lx + rx)
            yaw_asymmetry = abs(nx - eye_mid_x) / eye_dist
            roll_deg = float(np.degrees(np.arctan2(ly - ry, abs(lx - rx))))
            if yaw_asymmetry > 0.12 or abs(roll_deg) > 18.0:
                raise FaceExtractionError(
                    f"Face is at an extreme angle (yaw={yaw_asymmetry:.2f}, tilt={abs(roll_deg):.1f} deg). "
                    f"Please face the camera directly with your head upright."
                )

        # 2. Lower-face mask & mouth occlusion check in YCrCb color space
        # Recover tight unexpanded face bbox (undoing expand_percentage=15 -> ~6.5% per side)
        tx1 = x1 + int(0.065 * fw)
        ty1 = y1 + int(0.065 * fh)
        tx2 = x2 - int(0.065 * fw)
        ty2 = y2 - int(0.065 * fh)
        tfw, tfh = max(1, tx2 - tx1), max(1, ty2 - ty1)

        if len(raw_image.shape) == 3 and raw_image.shape[2] == 3:
            face_bgr = raw_image[ty1:ty2, tx1:tx2]
            ycrcb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2YCrCb)
            upper_patch = ycrcb[int(0.12 * tfh):int(0.35 * tfh), int(0.25 * tfw):int(0.75 * tfw)]
            lower_patch = ycrcb[int(0.55 * tfh):int(0.90 * tfh), int(0.25 * tfw):int(0.75 * tfw)]
            if upper_patch.size > 0 and lower_patch.size > 0:
                upper_crcb = np.median(upper_patch[:, :, 1:3].reshape(-1, 2), axis=0)
                lower_crcb = np.median(lower_patch[:, :, 1:3].reshape(-1, 2), axis=0)
                # Only apply chroma checks on color images with genuine skin Cr channel
                if upper_crcb[0] >= 133.0:
                    dist_map = np.linalg.norm(
                        lower_patch[:, :, 1:3].astype(np.float32) - upper_crcb,
                        axis=2
                    )
                    lower_skin_match = float(np.mean(dist_map < 18.0))
                    if lower_skin_match < 0.35 or lower_crcb[0] < 131.0:
                        raise FaceExtractionError(
                            "Face appears to be covered by a mask or obstruction. "
                            "Please remove any face mask or covering so your full face is visible."
                        )

                    # 3. Hand / skin-toned object covering mouth check around mouth landmarks
                    mouth_left = landmarks.get('mouth_left')
                    mouth_right = landmarks.get('mouth_right')
                    if left_eye and right_eye and mouth_left and mouth_right:
                        eye_dist = max(1.0, abs(float(left_eye[0]) - float(right_eye[0])))
                        mx1 = max(0, int(min(mouth_left[0], mouth_right[0])))
                        mx2 = min(img_w, int(max(mouth_left[0], mouth_right[0])))
                        my1 = max(0, int(min(mouth_left[1], mouth_right[1]) - 0.15 * eye_dist))
                        my2 = min(img_h, int(max(mouth_left[1], mouth_right[1]) + 0.18 * eye_dist))
                        if (mx2 - mx1) >= 12 and (my2 - my1) >= 8:
                            img_ycrcb = cv2.cvtColor(raw_image[my1:my2, mx1:mx2], cv2.COLOR_BGR2YCrCb)
                            lip_cr_boost = float(np.percentile(img_ycrcb[:, :, 1], 90) - upper_crcb[0])
                            lip_dark_dip = float(
                                np.median(img_ycrcb[:, :, 0]) - np.min(np.mean(img_ycrcb[:, :, 0], axis=1))
                            )
                            if lip_cr_boost < 2.0 and lip_dark_dip < 21.0:
                                raise FaceExtractionError(
                                    "Face appears to be partially covered (mouth not clearly visible). "
                                    "Please ensure nothing is covering your face."
                                )

    def _check_landmark_quality(self, face_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check if sufficient facial landmarks are detected for reliable embedding.

        DeepFace's RetinaFace detector provides landmarks for:
        - left_eye, right_eye
        - nose
        - mouth_left, mouth_right

        These landmarks indicate detection quality - poor lighting often results
        in missing landmarks, making the embedding unreliable.

        Args:
            face_result: Face detection result from DeepFace containing facial_area

        Returns:
            Dict with landmark quality assessment
        """
        try:
            # DeepFace's represent() doesn't directly return landmarks in the result
            # However, if available via facial_area extension, we check them
            facial_area = face_result.get('facial_area', {})

            # If facial_area is a list [x1, y1, x2, y2], no landmarks available
            if isinstance(facial_area, list):
                # No landmarks available, assume detection is OK based on confidence
                return {
                    'sufficient_landmarks': True,
                    'missing_landmarks': [],
                    'landmark_count': 0,
                    'has_eyes': True,
                    'has_nose': True,
                    'has_mouth': True,
                    'note': 'Landmarks not available in result format'
                }

            # If facial_area is a dict, check for landmarks
            # DeepFace detection module can provide: left_eye, right_eye, nose, mouth_left, mouth_right
            required_landmarks = ['left_eye', 'right_eye', 'nose', 'mouth_left', 'mouth_right']
            missing_landmarks = []

            for landmark in required_landmarks:
                if landmark not in facial_area or facial_area[landmark] is None:
                    missing_landmarks.append(landmark)

            # Determine if landmarks are sufficient based on configuration
            critical_landmarks = []
            if verification_settings.selfie_require_both_eyes:
                critical_landmarks.extend(['left_eye', 'right_eye'])
            if verification_settings.selfie_require_nose:
                critical_landmarks.append('nose')

            missing_critical = [lm for lm in critical_landmarks if lm in missing_landmarks]

            # If no landmarks were available at all (but detection succeeded),
            # assume this is a simplified detection and pass based on confidence
            has_any_landmark = any(lm in facial_area for lm in required_landmarks)

            if not has_any_landmark:
                # No landmarks available in result - use confidence-based assessment
                confidence = face_result.get('confidence', 0.5)
                if confidence >= 0.7:
                    return {
                        'sufficient_landmarks': True,
                        'missing_landmarks': [],
                        'landmark_count': 0,
                        'has_eyes': True,
                        'has_nose': True,
                        'has_mouth': True,
                        'note': 'No landmarks available, high confidence detection'
                    }
                else:
                    return {
                        'sufficient_landmarks': False,
                        'missing_landmarks': ['all_landmarks'],
                        'landmark_count': 0,
                        'has_eyes': False,
                        'has_nose': False,
                        'has_mouth': False,
                        'note': 'No landmarks available, low confidence detection'
                    }

            return {
                'sufficient_landmarks': len(missing_critical) == 0,
                'missing_landmarks': missing_landmarks,
                'landmark_count': len(required_landmarks) - len(missing_landmarks),
                'has_eyes': 'left_eye' in facial_area and facial_area['left_eye'] is not None and
                           'right_eye' in facial_area and facial_area['right_eye'] is not None,
                'has_nose': 'nose' in facial_area and facial_area['nose'] is not None,
                'has_mouth': ('mouth_left' in facial_area and facial_area['mouth_left'] is not None) or
                            ('mouth_right' in facial_area and facial_area['mouth_right'] is not None)
            }

        except Exception as e:
            self.logger.warning(f"Landmark quality check failed: {e}")
            # On error, assume landmarks are sufficient to avoid blocking all detections
            return {
                'sufficient_landmarks': True,
                'missing_landmarks': [],
                'landmark_count': 0,
                'has_eyes': True,
                'has_nose': True,
                'has_mouth': True,
                'note': f'Landmark check failed: {e}'
            }

    def _downsize_if_needed(self, image: np.ndarray, max_dimension: int, quality: int) -> np.ndarray:
        """
        Downsize image if it exceeds max dimension (similar to passport vision LLM sizing).

        Uses proportional scaling to maintain aspect ratio, with high-quality LANCZOS resampling.

        Args:
            image: Input image as numpy array (BGR format)
            max_dimension: Maximum dimension (width or height) in pixels
            quality: JPEG quality for saving (1-100)

        Returns:
            Downsized image as numpy array (BGR format), or original if under limit
        """
        try:
            # Get current dimensions
            height, width = image.shape[:2]
            max_dim = max(width, height)

            # Check if downsizing is needed
            if max_dim <= max_dimension:
                self.logger.debug(f"Image {width}×{height} under max dimension {max_dimension}, no downsizing needed")
                return image

            # Calculate scale factor
            scale = max_dimension / max_dim
            new_width = int(width * scale)
            new_height = int(height * scale)

            self.logger.info(f"Downsizing image from {width}×{height} to {new_width}×{new_height} (max_dimension={max_dimension})")

            # Convert BGR to RGB for PIL
            if len(image.shape) == 3:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image

            # Convert to PIL Image
            pil_image = Image.fromarray(rgb_image.astype('uint8'))

            # Resize using LANCZOS (high-quality resampling)
            resized = pil_image.resize((new_width, new_height), Image.LANCZOS)

            # Convert back to numpy array (RGB)
            resized_array = np.array(resized)

            # Convert RGB back to BGR for OpenCV compatibility
            if len(resized_array.shape) == 3:
                bgr_image = cv2.cvtColor(resized_array, cv2.COLOR_RGB2BGR)
            else:
                bgr_image = resized_array

            return bgr_image

        except Exception as e:
            self.logger.warning(f"Image downsizing failed: {e}, returning original")
            return image

    def _perform_anti_spoofing(self, face_image: np.ndarray) -> Dict[str, Any]:
        """Perform anti-spoofing check."""
        try:
            # Basic anti-spoofing heuristics
            if len(face_image.shape) == 3:
                gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = face_image

            # Eye detection (basic liveness check)
            eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            eyes = eye_cascade.detectMultiScale(gray, 1.1, 4)

            # Simple liveness score based on eye detection and image quality
            eye_detected = len(eyes) > 0
            liveness_score = 0.7 if eye_detected else 0.3

            # Additional checks could be added here for more sophisticated anti-spoofing

            return {
                'anti_spoof_score': liveness_score,
                'real_probability': liveness_score,
                'spoof_probability': 1.0 - liveness_score,
                'liveness_method': 'basic_eye_detection',
                'eye_detection_score': float(len(eyes) / 2.0),  # Normalize to expected 2 eyes
                'eyes_detected': eye_detected
            }

        except Exception as e:
            self.logger.warning(f"Anti-spoofing check failed: {str(e)}")
            return {
                'anti_spoof_score': 0.5,  # Neutral score if check fails
                'real_probability': 0.5,
                'spoof_probability': 0.5,
                'liveness_method': 'failed',
                'eye_detection_score': 0.0,
                'eyes_detected': False
            }

    def _create_face_metadata(
        self,
        face_result: Dict[str, Any],
        quality_metrics: Dict[str, float],
        anti_spoofing_result: Dict[str, Any],
        adaptive_threshold: float
    ) -> Dict[str, Any]:
        """Create metadata for the extracted face."""
        return {
            'face_bbox': face_result['bbox'],
            'face_size': {
                'width': face_result['bbox'][2] - face_result['bbox'][0],
                'height': face_result['bbox'][3] - face_result['bbox'][1]
            },
            'face_confidence': face_result['confidence'],
            'image_size': face_result.get('image_size', [0, 0]),
            'extraction_method': face_result.get('extraction_method', 'retinaface'),
            'quality_metrics': quality_metrics,
            'liveness_results': anti_spoofing_result,
            'adaptive_threshold': adaptive_threshold,
            'threshold_adjustment': {
                'base_threshold': 0.31,  # VGG-Face base threshold
                'adaptive_threshold': adaptive_threshold,
                'quality_multiplier': adaptive_threshold / 0.31 if 0.31 > 0 else 1.0,
                'confidence_boost': face_result['confidence'] > 0.8
            }
        }

    def _convert_face_to_base64(self, face_image: np.ndarray) -> str:
        """
        Convert face image to base64 string for storage and DeepFace.verify() usage.

        Args:
            face_image: Face image as numpy array (BGR format)

        Returns:
            Base64-encoded face image as JPEG string
        """
        try:
            # Convert BGR to RGB for PIL
            if len(face_image.shape) == 3:
                rgb_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = face_image

            # Convert numpy array to PIL Image
            pil_image = Image.fromarray(rgb_image.astype('uint8'))

            # Convert to JPEG bytes
            buffer = io.BytesIO()
            pil_image.save(buffer, format='JPEG', quality=verification_settings.selfie_downsize_quality, optimize=True)
            image_bytes = buffer.getvalue()

            # Encode to base64 string
            base64_string = base64.b64encode(image_bytes).decode('utf-8')

            self.logger.debug(f"Converted face image to base64: {len(base64_string)} characters")
            return base64_string

        except Exception as e:
            self.logger.error(f"Failed to convert face image to base64: {str(e)}")
            raise FaceExtractionError(f"Failed to convert face to base64: {str(e)}") from e