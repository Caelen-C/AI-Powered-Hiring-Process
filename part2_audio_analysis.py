#!/usr/bin/env python3
"""
Audio Confidence Assessment System
Analyzes audio from video files to assess speaker confidence levels
"""

import os
import numpy as np
import librosa
import speech_recognition as sr
from pydub import AudioSegment
import webrtcvad
import tempfile
import json
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import logging
import soundfile as sf
import contextlib
import whisper


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class AudioFeatures:
    """Container for extracted audio features"""
    speech_rate: float
    pause_ratio: float
    avg_pause_duration: float
    volume_consistency: float
    pitch_mean: float
    pitch_std: float
    spectral_centroid_mean: float
    spectral_rolloff_mean: float
    mfcc_features: List[float]
    energy_variance: float
    zero_crossing_rate: float
    filler_word_count: int
    total_words: int
    speaking_time_ratio: float

class AudioProcessor:
    """Handles audio extraction and preprocessing"""
    
    def __init__(self):
        self.vad = webrtcvad.Vad(2)  # Aggressiveness level 2
        self.recognizer = sr.Recognizer()

        self.min_signal_to_noise_ratio = 3.0
        self.min_rms_threshold = 1e-6
        
    def extract_audio_from_webm(self, webm_path: str) -> str:
        """Extract audio from WebM file and return path to WAV file"""
        temp_file = None
        try:
            # audio = AudioSegment.from_file(webm_path, format="webm")
            audio = AudioSegment.from_file(webm_path, format="webm")
            
            # Convert to mono and 16kHz for better processing
            audio = audio.set_channels(1).set_frame_rate(16000)
            
            # Create temporary WAV file
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
            temp_file.close()  # Close the file handle immediately
            
            # Export audio to the temporary file
            audio.export(temp_file.name, format="wav")
            
            return temp_file.name
                
        except Exception as e:
             # Clean up on error
            if temp_file and os.path.exists(temp_file.name):
                try:
                    os.unlink(temp_file.name)
                except:
                    pass
            logger.error(f"Error extracting audio: {e}")
            raise

    def safe_temp_file_operation(self, y_clean: np.ndarray, sr: int, operation_func):
        """Safely create temporary file for operations that need file access"""
        temp_file = None
        try:
            # Create temporary file
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
            temp_file.close()  # Close file handle immediately
            
            # Write audio data
            sf.write(temp_file.name, y_clean, sr)
            
            # Perform the operation
            result = operation_func(temp_file.name)
            
            return result
            
        finally:
            # Always clean up
            if temp_file and os.path.exists(temp_file.name):
                try:
                    os.unlink(temp_file.name)
                except Exception as cleanup_error:
                    logger.warning(f"Could not clean up temp file: {cleanup_error}")

    def normalize_audio_levels(self, y: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
        """Normalize audio to consistent RMS level while preserving dynamic range"""
        current_rms = np.sqrt(np.mean(y**2))
        
        if current_rms < self.min_rms_threshold:
            return y
        
        normalization_factor = target_rms / current_rms
        max_amplification = 10.0
        normalization_factor = min(normalization_factor, max_amplification)
        
        y_normalized = y * normalization_factor
        y_normalized = np.tanh(y_normalized * 0.9) / np.tanh(0.9)
        
        return y_normalized
    
    def adaptive_silence_detection(self, y: np.ndarray) -> dict:
        """Adaptive silence detection based on signal characteristics"""
        rms_energy = np.sqrt(np.mean(y**2))
        
        frame_length = 2048
        hop_length = 512
        rms_frames = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
        noise_floor = np.percentile(rms_frames, 10)
        
        dynamic_range = np.max(rms_frames) / (noise_floor + 1e-10)
        signal_threshold = noise_floor * self.min_signal_to_noise_ratio
        
        is_true_silence = rms_energy < self.min_rms_threshold
        is_very_quiet = rms_energy < signal_threshold and not is_true_silence
        has_speech_like_dynamics = dynamic_range > 2.0
        
        return {
            'is_true_silence': is_true_silence,
            'is_very_quiet': is_very_quiet,
            'rms_energy': rms_energy,
            'noise_floor': noise_floor,
            'dynamic_range': dynamic_range,
            'signal_threshold': signal_threshold,
            'has_speech_dynamics': has_speech_like_dynamics
        }

    def reduce_noise(self, audio_data: np.ndarray, sr: int) -> np.ndarray:
        """Simple noise reduction using spectral gating"""
        # Compute magnitude spectrum
        stft = librosa.stft(audio_data)
        magnitude = np.abs(stft)
        
        # Estimate noise floor from quiet segments
        noise_floor = np.percentile(magnitude, 20, axis=1, keepdims=True)
        
        # Apply spectral gating
        mask = magnitude > (noise_floor * 2)
        stft_clean = stft * mask
        
        # Reconstruct audio
        return librosa.istft(stft_clean)
    
    def detect_speech_segments(self, audio_path: str) -> List[Tuple[float, float]]:
        """Detect speech segments using VAD with proper file handling"""
        try:
            audio = AudioSegment.from_wav(audio_path)
            
            # Convert to required format for WebRTC VAD
            audio_16k = audio.set_channels(1).set_frame_rate(16000).set_sample_width(2)
            
            frame_duration = 30  # ms
            frame_size = int(16000 * frame_duration / 1000)  # samples per frame
            
            speech_segments = []
            current_start = None
            
            for i in range(0, len(audio_16k.raw_data), frame_size * 2):  # 2 bytes per sample
                frame = audio_16k.raw_data[i:i + frame_size * 2]
                
                if len(frame) < frame_size * 2:
                    break
                    
                try:
                    is_speech = self.vad.is_speech(frame, 16000)
                    timestamp = i / (16000 * 2)  # Convert to seconds
                    
                    if is_speech and current_start is None:
                        current_start = timestamp
                    elif not is_speech and current_start is not None:
                        speech_segments.append((current_start, timestamp))
                        current_start = None
                except Exception as vad_error:
                    # Continue processing even if VAD fails on some frames
                    continue
            
            # Handle case where speech continues to end
            if current_start is not None:
                speech_segments.append((current_start, len(audio_16k) / 1000))
            
            return speech_segments
            
        except Exception as e:
            logger.warning(f"Error in speech detection: {e}")
            return []
        
    def transcribe_audio(self, audio_path):
        model = whisper.load_model("small.en")
        result = model.transcribe(audio_path)
        return result["text"]

class FeatureExtractor:
    """Extracts audio features for confidence assessment"""
    
    def __init__(self):
        self.filler_words = ['um', 'uh', 'er', 'ah', 'like', 'you know', 'so', 'well']
        self.audio_processor = AudioProcessor()
        self.quality_thresholds = {
            'min_duration': 3.0,
            'min_speech_ratio': 0.15,
            'min_dynamic_range': 1.5
        }
        self.silence_threshold = 0.001  # Keep for backward compatibility
        
    def extract_features(self, audio_path: str) -> AudioFeatures:
        """Extract features with improved volume handling"""
        try:
            # Load audio
            y, sr = librosa.load(audio_path, sr=16000)
            audio_duration = len(y) / sr
            
            # Analyze original audio characteristics
            audio_analysis = self.audio_processor.adaptive_silence_detection(y)
            
            logger.info(f"Original RMS: {audio_analysis['rms_energy']:.6f}, Dynamic Range: {audio_analysis['dynamic_range']:.2f}")
            
            # Normalize audio for feature extraction
            y_normalized = self.audio_processor.normalize_audio_levels(y)
            
            # Apply noise reduction to normalized audio
            y_clean = self.audio_processor.reduce_noise(y_normalized, sr)
            
            # Get speech segments from normalized audio
            speech_segments = self.audio_processor.safe_temp_file_operation(
                y_clean, sr, self.audio_processor.detect_speech_segments
            )
            
            total_speech_time = sum(end - start for start, end in speech_segments)
            
            # Enhanced quality categorization
            audio_category = self._enhanced_quality_assessment(
                audio_duration, audio_analysis, speech_segments, total_speech_time
            )
            
            logger.info(f"Audio category: {audio_category}")
            
            # Store audio metadata for later use in confidence scoring
            audio_metadata = {
                'category': audio_category,
                'was_very_quiet': audio_analysis['is_very_quiet'],
                'original_rms': audio_analysis['rms_energy'],
                'dynamic_range': audio_analysis['dynamic_range']
            }
            
            # Process based on category
            if audio_category == 'true_silence':
                features = self._extract_silence_features(y_clean, sr, audio_duration)
            elif audio_category == 'very_quiet_but_valid':
                features = self._extract_quiet_audio_features(y_clean, sr, audio_duration, speech_segments, audio_analysis)
            elif audio_category in ['poor_quality', 'too_short']:
                features = self._extract_degraded_features(y_clean, sr, audio_duration, speech_segments)
            else:
                features = self._extract_full_features(y_clean, sr, audio_duration, speech_segments, audio_path)
            
            # Add metadata to features for confidence model
            features._audio_metadata = audio_metadata
            
            return features
                
        except Exception as e:
            logger.error(f"Error extracting features: {e}")
            raise
    
    def _enhanced_quality_assessment(self, duration: float, audio_analysis: dict, 
                                   speech_segments: List[Tuple[float, float]], 
                                   total_speech_time: float) -> str:
        """Enhanced quality assessment with volume awareness"""
        
        if audio_analysis['is_true_silence']:
            return 'true_silence'
        
        if duration < self.quality_thresholds['min_duration']:
            if audio_analysis['has_speech_dynamics'] and total_speech_time > 1.0:
                return 'short_but_valid'
            return 'too_short'
        
        if audio_analysis['is_very_quiet']:
            if (audio_analysis['has_speech_dynamics'] and 
                total_speech_time > duration * 0.1):
                return 'very_quiet_but_valid'
            else:
                return 'poor_quality'
        
        if not speech_segments or total_speech_time < duration * self.quality_thresholds['min_speech_ratio']:
            return 'poor_quality'
        
        return 'good_quality'
    
    def _extract_silence_features(self, y: np.ndarray, sr: int, duration: float) -> AudioFeatures:
        """Extract features for truly silent audio"""
        logger.warning("True silence detected - applying maximum penalties")
        
        spectral_centroid_mean, spectral_rolloff_mean = self._calculate_spectral_features(y, sr)
        mfcc_features = self._extract_mfcc_features(y, sr)
        
        return AudioFeatures(
            speech_rate=0.0,
            pause_ratio=1.0,
            avg_pause_duration=duration,
            volume_consistency=0.0,
            pitch_mean=0.0,
            pitch_std=0.0,
            spectral_centroid_mean=spectral_centroid_mean,
            spectral_rolloff_mean=spectral_rolloff_mean,
            mfcc_features=mfcc_features,
            energy_variance=0.0,
            zero_crossing_rate=self._calculate_zcr(y),
            filler_word_count=0,
            total_words=0,
            speaking_time_ratio=0.0
        )
    
    def _extract_quiet_audio_features(self, y: np.ndarray, sr: int, duration: float, 
                                    speech_segments: List[Tuple[float, float]], 
                                    audio_analysis: dict) -> AudioFeatures:
        """Extract features for quiet but valid audio with appropriate adjustments"""
        
        logger.info("Processing quiet but valid audio")
        
        volume_consistency = self._calculate_volume_consistency(y)
        if volume_consistency < 0.3:
            volume_consistency = min(0.5, volume_consistency * 1.5)
        
        pitch_mean, pitch_std = self._calculate_pitch_stats(y, sr)
        spectral_centroid_mean, spectral_rolloff_mean = self._calculate_spectral_features(y, sr)
        mfcc_features = self._extract_mfcc_features(y, sr)
        energy_variance = self._calculate_energy_variance(y)
        zcr = self._calculate_zcr(y)
        
        return AudioFeatures(
            speech_rate=0.0,  # Skip transcription for quiet audio
            pause_ratio=self._calculate_pause_ratio(speech_segments, duration),
            avg_pause_duration=self._calculate_avg_pause_duration(speech_segments),
            volume_consistency=volume_consistency,
            pitch_mean=pitch_mean,
            pitch_std=pitch_std,
            spectral_centroid_mean=spectral_centroid_mean,
            spectral_rolloff_mean=spectral_rolloff_mean,
            mfcc_features=mfcc_features,
            energy_variance=energy_variance,
            zero_crossing_rate=zcr,
            filler_word_count=0,
            total_words=0,
            speaking_time_ratio=self._calculate_speaking_time_ratio(speech_segments, duration)
        )
    
    def _extract_penalized_features(self, y: np.ndarray, sr: int, duration: float, category: str) -> AudioFeatures:
        """Extract features for problematic audio with confidence penalties"""
        logger.warning(f"Audio categorized as '{category}' - applying confidence penalties")
        
        # Calculate basic acoustic features but with penalty indicators
        volume_consistency = max(0.1, self._calculate_volume_consistency(y))  # Cap at low value
        pitch_mean, pitch_std = self._calculate_pitch_stats(y, sr)
        
        # For silent or no-speech audio, set pitch to indicate problems
        if category in ['silent', 'no_speech']:
            pitch_mean = 0.0
            pitch_std = 0.0
            volume_consistency = 0.0
        
        spectral_centroid_mean, spectral_rolloff_mean = self._calculate_spectral_features(y, sr)
        mfcc_features = self._extract_mfcc_features(y, sr)
        energy_variance = self._calculate_energy_variance(y)
        zcr = self._calculate_zcr(y)
        
        return AudioFeatures(
            speech_rate=0.0,  # No measurable speech rate
            pause_ratio=1.0 if category == 'silent' else 0.8,  # High pause ratio penalty
            avg_pause_duration=duration,  # Entire duration is a "pause"
            volume_consistency=volume_consistency,
            pitch_mean=pitch_mean,
            pitch_std=pitch_std,
            spectral_centroid_mean=spectral_centroid_mean,
            spectral_rolloff_mean=spectral_rolloff_mean,
            mfcc_features=mfcc_features,
            energy_variance=energy_variance,
            zero_crossing_rate=zcr,
            filler_word_count=0,
            total_words=0,
            speaking_time_ratio=0.0  # No speaking time
        )
    
    def _extract_degraded_features(self, y: np.ndarray, sr: int, duration: float, 
                                 speech_segments: List[Tuple[float, float]]) -> AudioFeatures:
        """Extract features for poor quality audio with moderate penalties"""
        logger.warning("Poor quality audio detected - speech detection may have failed")
        
        volume_consistency = self._calculate_volume_consistency(y)
        pitch_mean, pitch_std = self._calculate_pitch_stats(y, sr)
        spectral_centroid_mean, spectral_rolloff_mean = self._calculate_spectral_features(y, sr)
        mfcc_features = self._extract_mfcc_features(y, sr)
        energy_variance = self._calculate_energy_variance(y)
        zcr = self._calculate_zcr(y)
        
        total_speech_time = sum(end - start for start, end in speech_segments)
        
        return AudioFeatures(
            speech_rate=0.0,  # Cannot calculate reliably
            pause_ratio=min(0.8, self._calculate_pause_ratio(speech_segments, duration)),
            avg_pause_duration=self._calculate_avg_pause_duration(speech_segments),
            volume_consistency=volume_consistency,
            pitch_mean=pitch_mean,
            pitch_std=pitch_std,
            spectral_centroid_mean=spectral_centroid_mean,
            spectral_rolloff_mean=spectral_rolloff_mean,
            mfcc_features=mfcc_features,
            energy_variance=energy_variance,
            zero_crossing_rate=zcr,
            filler_word_count=0,  # Skip unreliable transcription
            total_words=0,
            speaking_time_ratio=max(0.2, total_speech_time / duration)  # Penalty but not zero
        )
    
    def _extract_full_features(self, y: np.ndarray, sr: int, duration: float, 
                             speech_segments: List[Tuple[float, float]], audio_path: str) -> AudioFeatures:
        """Extract full features for good quality audio"""
        return AudioFeatures(
            speech_rate=self._calculate_speech_rate(audio_path, speech_segments),
            pause_ratio=self._calculate_pause_ratio(speech_segments, duration),
            avg_pause_duration=self._calculate_avg_pause_duration(speech_segments),
            volume_consistency=self._calculate_volume_consistency(y),
            pitch_mean=self._calculate_pitch_stats(y, sr)[0],
            pitch_std=self._calculate_pitch_stats(y, sr)[1],
            spectral_centroid_mean=self._calculate_spectral_features(y, sr)[0],
            spectral_rolloff_mean=self._calculate_spectral_features(y, sr)[1],
            mfcc_features=self._extract_mfcc_features(y, sr),
            energy_variance=self._calculate_energy_variance(y),
            zero_crossing_rate=self._calculate_zcr(y),
            filler_word_count=self._count_filler_words(audio_path),
            total_words=self._count_total_words(audio_path),
            speaking_time_ratio=self._calculate_speaking_time_ratio(speech_segments, duration)
        )
    
    def _extract_minimal_features(self, y: np.ndarray, sr: int, duration: float) -> AudioFeatures:
        """Extract basic features for very short audio clips"""
        logger.info("Using minimal feature extraction for short audio")
        
        # Basic acoustic features only
        volume_consistency = self._calculate_volume_consistency(y)
        pitch_mean, pitch_std = self._calculate_pitch_stats(y, sr)
        spectral_centroid_mean, spectral_rolloff_mean = self._calculate_spectral_features(y, sr)
        mfcc_features = self._extract_mfcc_features(y, sr)
        energy_variance = self._calculate_energy_variance(y)
        zcr = self._calculate_zcr(y)
        
        return AudioFeatures(
            speech_rate=0.0,  # Cannot calculate reliably for short clips
            pause_ratio=0.0,
            avg_pause_duration=0.0,
            volume_consistency=volume_consistency,
            pitch_mean=pitch_mean,
            pitch_std=pitch_std,
            spectral_centroid_mean=spectral_centroid_mean,
            spectral_rolloff_mean=spectral_rolloff_mean,
            mfcc_features=mfcc_features,
            energy_variance=energy_variance,
            zero_crossing_rate=zcr,
            filler_word_count=0,  # Skip transcription for short clips
            total_words=0,
            speaking_time_ratio=1.0  # Assume continuous speech
        )
    
    def _extract_fallback_features(self, y: np.ndarray, sr: int, duration: float) -> AudioFeatures:
        """Extract features when speech detection fails"""
        logger.info("Using fallback feature extraction - no speech segments detected")
        
        # Assume entire audio is speech for feature calculation
        volume_consistency = self._calculate_volume_consistency(y)
        pitch_mean, pitch_std = self._calculate_pitch_stats(y, sr)
        spectral_centroid_mean, spectral_rolloff_mean = self._calculate_spectral_features(y, sr)
        mfcc_features = self._extract_mfcc_features(y, sr)
        energy_variance = self._calculate_energy_variance(y)
        zcr = self._calculate_zcr(y)
        
        return AudioFeatures(
            speech_rate=0.0,  # Cannot calculate without speech segments
            pause_ratio=0.0,  # No pauses detected
            avg_pause_duration=0.0,
            volume_consistency=volume_consistency,
            pitch_mean=pitch_mean,
            pitch_std=pitch_std,
            spectral_centroid_mean=spectral_centroid_mean,
            spectral_rolloff_mean=spectral_rolloff_mean,
            mfcc_features=mfcc_features,
            energy_variance=energy_variance,
            zero_crossing_rate=zcr,
            filler_word_count=0,  # Skip unreliable transcription
            total_words=0,
            speaking_time_ratio=0.5  # Conservative estimate
        )
    
    def _calculate_speech_rate(self, audio_path: str, speech_segments: List[Tuple[float, float]]) -> float:
        """Calculate words per minute with error handling"""
        try:
            total_words = self._count_total_words(audio_path)
            total_speech_time = sum(end - start for start, end in speech_segments) / 60  # minutes
            
            if total_speech_time > 0:
                return total_words / total_speech_time
            return 0.0
        except Exception as e:
            logger.warning(f"Error calculating speech rate: {e}")
            return 0.0
    
    def _calculate_pause_ratio(self, speech_segments: List[Tuple[float, float]], total_duration: float) -> float:
        """Calculate ratio of pause time to total time"""
        total_speech_time = sum(end - start for start, end in speech_segments)
        pause_time = total_duration - total_speech_time
        return pause_time / total_duration if total_duration > 0 else 0.0
    
    def _calculate_avg_pause_duration(self, speech_segments: List[Tuple[float, float]]) -> float:
        """Calculate average pause duration"""
        if len(speech_segments) <= 1:
            return 0.0
        
        pauses = []
        for i in range(len(speech_segments) - 1):
            pause_duration = speech_segments[i + 1][0] - speech_segments[i][1]
            if pause_duration > 0:
                pauses.append(pause_duration)
        
        return np.mean(pauses) if pauses else 0.0
    
    def _calculate_volume_consistency(self, y: np.ndarray) -> float:
        """Calculate volume consistency (lower std = more consistent)"""
        # Calculate RMS energy in frames
        frame_length = 2048
        hop_length = 512
        rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
        
        # Return inverse of coefficient of variation
        if np.mean(rms) > 0:
            cv = np.std(rms) / np.mean(rms)
            return 1 / (1 + cv)  # Higher score for more consistent volume
        return 0.0
    
    def _calculate_pitch_stats(self, y: np.ndarray, sr: int) -> Tuple[float, float]:
        """Calculate pitch mean and standard deviation"""
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_values = []
        
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)
        
        if pitch_values:
            return np.mean(pitch_values), np.std(pitch_values)
        return 0.0, 0.0
    
    def _calculate_spectral_features(self, y: np.ndarray, sr: int) -> Tuple[float, float]:
        """Calculate spectral features"""
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        
        return np.mean(spectral_centroids), np.mean(spectral_rolloff)
    
    def _extract_mfcc_features(self, y: np.ndarray, sr: int) -> List[float]:
        """Extract MFCC features"""
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        return np.mean(mfccs, axis=1).tolist()
    
    def _calculate_energy_variance(self, y: np.ndarray) -> float:
        """Calculate energy variance"""
        frame_length = 2048
        hop_length = 512
        energy = np.array([
            sum(abs(y[i:i+frame_length]**2))
            for i in range(0, len(y), hop_length)
        ])
        return np.var(energy)
    
    def _calculate_zcr(self, y: np.ndarray) -> float:
        """Calculate zero crossing rate"""
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        return np.mean(zcr)
    
    def _count_filler_words(self, audio_path: str) -> int:
        """Count filler words with improved error handling"""
        try:
            # Check audio duration first
            y, sample_rate = librosa.load(audio_path, sr=16000)
            if len(y) / sample_rate < 2.0:  # Skip transcription for very short clips
                return 0
                
            with sr.AudioFile(audio_path) as source:
                # Adjust for noise with shorter duration to avoid timeout
                recognizer = sr.Recognizer()
                recognizer.adjust_for_ambient_noise(source, duration=0.2)
                
                audio_data = recognizer.record(source)
                text = recognizer.recognize_google(audio_data, show_all=False).lower()
                
                count = 0
                for filler in self.filler_words:
                    count += text.count(filler)
                return count
        except sr.UnknownValueError:
            logger.warning("Could not understand audio for filler word detection")
            return 0
        except sr.RequestError as e:
            logger.warning(f"Speech recognition service error: {e}")
            return 0
        except Exception as e:
            logger.warning(f"Error in filler word detection: {e}")
            return 0
    
    def _count_total_words(self, audio_path: str) -> int:
        """Count filler words with improved error handling"""
        try:
            # Check audio duration first
            y, sample_rate = librosa.load(audio_path, sr=16000)
            if len(y) / sample_rate < 2.0:  # Skip transcription for very short clips
                return 0
                
            with sr.AudioFile(audio_path) as source:
                # Adjust for noise with shorter duration to avoid timeout
                recognizer = sr.Recognizer()
                recognizer.adjust_for_ambient_noise(source, duration=0.2)
                
                audio_data = recognizer.record(source)
                text = recognizer.recognize_google(audio_data, show_all=False).lower()
                
                count = 0
                for filler in self.filler_words:
                    count += text.count(filler)
                return count
        except sr.UnknownValueError:
            logger.warning("Could not understand audio for filler word detection")
            return 0
        except sr.RequestError as e:
            logger.warning(f"Speech recognition service error: {e}")
            return 0
        except Exception as e:
            logger.warning(f"Error in filler word detection: {e}")
            return 0
    
    def _calculate_speaking_time_ratio(self, speech_segments: List[Tuple[float, float]], total_duration: float) -> float:
        """Calculate ratio of speaking time to total time"""
        total_speech_time = sum(end - start for start, end in speech_segments)
        return total_speech_time / total_duration if total_duration > 0 else 0.0

class ConfidenceModel:
    """Machine learning model for confidence assessment"""
    
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def features_to_array(self, features: AudioFeatures) -> np.ndarray:
        """Convert AudioFeatures to numpy array"""
        feature_array = [
            features.speech_rate,
            features.pause_ratio,
            features.avg_pause_duration,
            features.volume_consistency,
            features.pitch_mean,
            features.pitch_std,
            features.spectral_centroid_mean,
            features.spectral_rolloff_mean,
            features.energy_variance,
            features.zero_crossing_rate,
            features.filler_word_count,
            features.total_words,
            features.speaking_time_ratio
        ] + features.mfcc_features
        
        return np.array(feature_array).reshape(1, -1)
    
    def train(self, features_list: List[AudioFeatures], confidence_scores: List[float]):
        """Train the confidence model"""
        X = np.vstack([self.features_to_array(f).flatten() for f in features_list])
        y = np.array(confidence_scores)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled, y)
        self.is_trained = True
        
        # Print training metrics
        y_pred = self.model.predict(X_scaled)
        logger.info(f"Training R²: {r2_score(y, y_pred):.3f}")
        logger.info(f"Training RMSE: {np.sqrt(mean_squared_error(y, y_pred)):.3f}")
    
    def predict(self, features: AudioFeatures) -> Dict:
        """Predict confidence score with edge case penalties"""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        X = self.features_to_array(features)
        X_scaled = self.scaler.transform(X)
        
        confidence_score = self.model.predict(X_scaled)[0]

        # Get audio metadata if available
        audio_metadata = getattr(features, '_audio_metadata', {})
        
        # Apply penalties for edge cases
        confidence_score = self._apply_enhanced_penalties(confidence_score, features, audio_metadata)        
        # Clamp to 0-100
        confidence_score = max(0, min(100, confidence_score))
        
        # Generate analysis
        analysis = self._generate_analysis(features, audio_metadata)
        
        return {
            'confidence_score': round(confidence_score, 1),
            'analysis': analysis,
            'raw_features': features.__dict__,
            'penalties_applied': self._get_applied_penalties(features),
            'audio_quality': audio_metadata.get('category', 'unknown')
        }
    
    def _apply_enhanced_penalties(self, base_score: float, features: AudioFeatures, 
                                audio_metadata: dict) -> float:
        """Enhanced penalty system that considers audio quality context"""
        penalties = []
        was_very_quiet = audio_metadata.get('was_very_quiet', False)
        category = audio_metadata.get('category', 'unknown')
        
        # True silence gets maximum penalty
        if category == 'true_silence':
            base_score *= 0.05  # 95% penalty
            penalties.append("True silence detected (-95%)")
        
        # Quiet but valid audio gets gentler treatment
        elif category == 'very_quiet_but_valid':
            base_score *= 0.85  # 15% penalty
            penalties.append("Quiet audio detected (-15%)")
        
        # Standard penalties adjusted for context
        elif features.speaking_time_ratio == 0.0:
            penalty = 0.1 if was_very_quiet else 0.05
            base_score *= penalty
            penalties.append(f"No speech detected (-{(1-penalty)*100:.0f}%)")
        
        elif features.speaking_time_ratio < 0.3:
            penalty = 0.5 if was_very_quiet else 0.3
            base_score *= penalty
            penalties.append(f"Low speech activity (-{(1-penalty)*100:.0f}%)")
        
        # High pause ratio penalties
        if features.pause_ratio >= 0.8:
            penalty = 0.6 if was_very_quiet else 0.4
            base_score *= penalty
            penalties.append(f"Excessive silence (-{(1-penalty)*100:.0f}%)")
        elif features.pause_ratio > 0.6:
            base_score *= 0.8
            penalties.append("Many pauses (-20%)")
        
        # Volume consistency penalties adjusted for context
        if features.volume_consistency < 0.2:
            penalty = 0.9 if was_very_quiet else 0.8
            base_score *= penalty
            penalties.append(f"Volume issues (-{(1-penalty)*100:.0f}%)")
        
        self._last_penalties = penalties
        return base_score
    
    def _get_applied_penalties(self, features: AudioFeatures) -> List[str]:
        """Get list of penalties applied to the score"""
        return getattr(self, '_last_penalties', [])
    
    def _generate_analysis(self, features: AudioFeatures,  audio_metadata: dict) -> Dict[str, str]:
        """Generate human-readable analysis with edge case penalties"""
        analysis = {}
        category = audio_metadata.get('category', 'unknown')
        original_rms = audio_metadata.get('original_rms', 0)
        
        # Check for problematic audio conditions
        is_problematic = (features.speaking_time_ratio == 0.0 or 
                         features.pause_ratio >= 0.8 or
                         (features.speech_rate == 0 and features.total_words == 0))
        
        if is_problematic:
            if features.speaking_time_ratio == 0.0:
                analysis['warning'] = "No speech detected - this significantly impacts confidence scoring"
            elif features.pause_ratio >= 0.8:
                analysis['warning'] = "Mostly silence detected - very low speech activity"
            
            # Provide minimal analysis for problematic audio
            if features.volume_consistency > 0:
                analysis['audio_quality'] = "Some audio detected but minimal speech content"
            else:
                analysis['audio_quality'] = "Silent or nearly silent audio"
            
            return analysis

        # Normal analysis for good quality audio
        # Speech rate analysis
        if features.speech_rate > 0:
            if features.speech_rate > 180:
                analysis['speech_rate'] = "Speaking quite fast, which may indicate nervousness"
            elif features.speech_rate < 120:
                analysis['speech_rate'] = "Speaking slowly, which could indicate hesitation"
            else:
                analysis['speech_rate'] = "Speaking at a natural pace"
        else:
            analysis['speech_rate'] = "Could not measure speech rate reliably"
        
        # Pause analysis
        if features.pause_ratio > 0:
            if features.pause_ratio > 0.4:
                analysis['pauses'] = "Frequent pauses detected, possibly indicating uncertainty"
            elif features.avg_pause_duration > 2.0:
                analysis['pauses'] = "Long pauses between sentences"
            else:
                analysis['pauses'] = "Natural pause patterns"
        
        # Volume consistency (always available)
        if features.volume_consistency < 0.3:
            analysis['volume'] = "Very inconsistent volume levels - possible technical issues"
        elif features.volume_consistency < 0.5:
            analysis['volume'] = "Inconsistent volume levels detected"
        else:
            analysis['volume'] = "Consistent volume throughout"
        
        # Filler words analysis
        if features.total_words > 0:
            filler_ratio = features.filler_word_count / features.total_words
            if filler_ratio > 0.1:
                analysis['fluency'] = f"High use of filler words ({features.filler_word_count} detected)"
            else:
                analysis['fluency'] = "Fluent speech with minimal filler words"
        else:
            analysis['fluency'] = "Could not analyze speech fluency"
        
        # Speaking time ratio with penalties
        if features.speaking_time_ratio < 0.3:
            analysis['engagement'] = "Very low speaking engagement - mostly silent"
        elif features.speaking_time_ratio < 0.6:
            analysis['engagement'] = "Low speaking time ratio, many silent periods"
        else:
            analysis['engagement'] = "Good speaking engagement"
        
        # Pitch analysis
        if features.pitch_std > 0:
            if features.pitch_std < 20:
                analysis['voice_variation'] = "Monotone delivery detected"
            elif features.pitch_std > 80:
                analysis['voice_variation'] = "Highly variable pitch - possible nervousness"
            else:
                analysis['voice_variation'] = "Natural voice variation"
        else:
            analysis['voice_variation'] = "Could not analyze voice variation"
        
        return analysis
    
    def save_model(self, filepath: str):
        """Save trained model to file"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'is_trained': self.is_trained
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filepath: str):
        """Load trained model from file"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.is_trained = model_data['is_trained']

class ConfidenceAssessmentSystem:
    """Main system for confidence assessment"""
    
    def __init__(self):
        self.audio_processor = AudioProcessor()
        self.feature_extractor = FeatureExtractor()
        self.model = ConfidenceModel()
    
    def train_system(self, video_paths: List[str], confidence_labels: List[float]):
        """Train the system with labeled data"""
        logger.info(f"Training system with {len(video_paths)} samples...")
        
        features_list = []
        valid_labels = []
        
        for video_path, label in zip(video_paths, confidence_labels):
            try:
                # Extract audio from video
                audio_path = self.audio_processor.extract_audio_from_webm(video_path)
                
                # Extract features
                features = self.feature_extractor.extract_features(audio_path)
                features_list.append(features)
                valid_labels.append(label)
                
                # Clean up temporary file
                os.unlink(audio_path)
                
                logger.info(f"Processed {os.path.basename(video_path)}")
                
            except Exception as e:
                logger.error(f"Error processing {video_path}: {e}")
                continue
        
        if features_list:
            self.model.train(features_list, valid_labels)
            logger.info("Training completed successfully!")
        else:
            raise ValueError("No valid samples for training")
    
    def assess_confidence(self, video_path: str) -> Dict:
        """Assess confidence from video file"""
        try:
            # Extract audio from video
            audio_path = self.audio_processor.extract_audio_from_webm(video_path)

            transcription = self.audio_processor.transcribe_audio(audio_path)
            
            # Extract features
            features = self.feature_extractor.extract_features(audio_path)
            
            # Predict confidence
            result = self.model.predict(features)
            
            # Clean up temporary file
            os.unlink(audio_path)
            
            return result, transcription
            
        except Exception as e:
            logger.error(f"Error assessing confidence: {e}")
            raise
    
    def save_system(self, model_path: str):
        """Save trained system"""
        self.model.save_model(model_path)
        print(f'Model saved to {model_path}')
    
    def load_system(self, model_path: str):
        """Load trained system"""
        self.model.load_model(model_path)
        print(f'Model loaded from {model_path}')

# Example usage and testing
def main():
    """Example usage of the confidence assessment system"""
    
    # Initialize system
    system = ConfidenceAssessmentSystem()

    test_videos = [
        r"C:\Users\CaelenChin\Desktop\Leo_POC\slowed_down.mp4",
        r"C:\Users\CaelenChin\Desktop\Leo_POC\test2.mp4",
        r"C:\Users\CaelenChin\Desktop\Leo_POC\test_bad.mp4",
        r"C:\Users\CaelenChin\Desktop\Leo_POC\monotonous.mp4",
        r"C:\Users\CaelenChin\Desktop\Leo_POC\high_confidence2.0.mp4",
        r"C:\Users\CaelenChin\Desktop\Leo_POC\high_confidence.mp4",

        r"C:\Users\CaelenChin\Pictures\Camera Roll\Cindy_Singlish.mp4",
        r"C:\Users\CaelenChin\Pictures\Camera Roll\Cindy_rapping.mp4",
        r"C:\Users\CaelenChin\Pictures\Camera Roll\cindy_monotonous.mp4",
        r"C:\Users\CaelenChin\Pictures\Camera Roll\cindy_best_effort.mp4",
        r"C:\Users\CaelenChin\Pictures\Camera Roll\cindy_average_confidence.mp4",

        r"C:\Users\CaelenChin\Pictures\Camera Roll\eddie_monotonous.mp4",
        r"C:\Users\CaelenChin\Pictures\Camera Roll\eddie_slowed.mp4",
        r"C:\Users\CaelenChin\Pictures\Camera Roll\eddie_sped_up.mp4",
        r"C:\Users\CaelenChin\Pictures\Camera Roll\eddie_low_confidence.mp4",
        r"C:\Users\CaelenChin\Pictures\Camera Roll\eddie_high_confidence.mp4",

        r"C:\Users\CaelenChin\Pictures\Camera Roll\kelvin_high_confidence.mp4",
        r"C:\Users\CaelenChin\Pictures\Camera Roll\kelvin_low_confidence.mp4",
        r"C:\Users\CaelenChin\Pictures\Camera Roll\kelvin_monotonous.mp4",
        r"C:\Users\CaelenChin\Pictures\Camera Roll\kelvin_slowed.mp4",
        r"C:\Users\CaelenChin\Pictures\Camera Roll\kelvin_sped_up.mp4",
        r"C:\Users\CaelenChin\Pictures\Camera Roll\kelvin_average.mp4",
    ]

    confidence_label = [
        35, 75, 50, 40, 60, 80, 65, 45, 35, 55, 70, 60, 45, 35, 30, 55, 60, 25, 25, 15, 30, 70
    ]

    system.train_system(test_videos, confidence_label)

    system.save_system('model_3.pkl')

    result, transcription = system.assess_confidence(r"C:\Users\CaelenChin\Desktop\Leo_POC\high_confidence.mp4")
    print(f"Confidence Score: {result['confidence_score']}/100")
    print("Analysis:", result['analysis'])
    print("Transcription:", {transcription})
    
    # Example training data (replace with your actual data)
    # video_paths = ['video1.webm', 'video2.webm', ...]  # Your 20 labeled videos
    # confidence_labels = [75, 45, 90, ...]  # Corresponding confidence scores (0-100)
    
    # Train the system
    # system.train_system(video_paths, confidence_labels)
    
    # Save trained model
    # system.save_system('confidence_model.pkl')
    
    # Load model for prediction
    # system.load_system('confidence_model.pkl')
    
    # Assess confidence for new video
    # result = system.assess_confidence('new_video.webm')
    # print(json.dumps(result, indent=2))
    
    print("Confidence Assessment System initialized successfully!")
    print("To use:")
    print("1. Prepare your labeled training data")
    print("2. Call system.train_system(video_paths, labels)")
    print("3. Save the model with system.save_system()")
    print("4. Use system.assess_confidence() for new videos")

def test_model():
    system = ConfidenceAssessmentSystem()

    system.load_system("model_2.pkl")

    result, transcription = system.assess_confidence(r"static\uploads\interview.webm")
    print(f"Confidence Score: {result['confidence_score']}/100")
    print("Analysis:", result['analysis'])
    print("Transcription:", {transcription})


if __name__ == "__main__":
    test_model()