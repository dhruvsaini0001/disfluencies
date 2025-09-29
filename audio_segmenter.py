"""
Audio Segmentation Script for Speech Disfluency Dataset
Clips audio segments based on timestamps and disfluency detection results
"""

import os
import pandas as pd
from pydub import AudioSegment
from pydub.utils import which
import librosa
import soundfile as sf
from typing import List, Dict, Tuple
import json
from pathlib import Path

class AudioSegmenter:
    def __init__(self, audio_format: str = "wav", sample_rate: int = 16000):
        """
        Initialize the audio segmenter.
        
        Args:
            audio_format: Output format for clipped audio files
            sample_rate: Target sample rate for output files
        """
        self.audio_format = audio_format
        self.sample_rate = sample_rate
        self.setup_ffmpeg()
    
    def setup_ffmpeg(self):
        """Setup FFmpeg for pydub (if available)."""
        ffmpeg_path = which("ffmpeg")
        if ffmpeg_path:
            AudioSegment.converter = ffmpeg_path
            print(f"FFmpeg found at: {ffmpeg_path}")
        else:
            print("Warning: FFmpeg not found. Some audio formats may not be supported.")
    
    def load_audio(self, audio_path: str) -> Tuple[AudioSegment, Dict]:
        """
        Load audio file and return AudioSegment object with metadata.
        
        Args:
            audio_path: Path to the audio file
            
        Returns:
            Tuple of (AudioSegment object, metadata dict)
        """
        try:
            # Try with pydub first
            audio = AudioSegment.from_file(audio_path)
            metadata = {
                'duration': len(audio) / 1000.0,  # Convert to seconds
                'sample_rate': audio.frame_rate,
                'channels': audio.channels,
                'format': audio_path.split('.')[-1]
            }
            return audio, metadata
            
        except Exception as e:
            print(f"Error loading {audio_path} with pydub: {e}")
            
            # Fallback to librosa
            try:
                y, sr = librosa.load(audio_path, sr=None)
                duration = len(y) / sr
                
                # Convert to pydub AudioSegment
                # Scale to 16-bit integers
                y_int = (y * 32767).astype('int16')
                audio = AudioSegment(
                    y_int.tobytes(),
                    frame_rate=sr,
                    sample_width=2,  # 16-bit
                    channels=1
                )
                
                metadata = {
                    'duration': duration,
                    'sample_rate': sr,
                    'channels': 1,
                    'format': audio_path.split('.')[-1]
                }
                return audio, metadata
                
            except Exception as e2:
                print(f"Error loading {audio_path} with librosa: {e2}")
                raise
    
    def clip_audio_segment(self, audio: AudioSegment, start_time: float, 
                          end_time: float, buffer_ms: int = 100) -> AudioSegment:
        """
        Clip a segment from the audio.
        
        Args:
            audio: AudioSegment object
            start_time: Start time in seconds
            end_time: End time in seconds
            buffer_ms: Buffer time in milliseconds to add before/after
            
        Returns:
            Clipped AudioSegment
        """
        # Convert to milliseconds
        start_ms = max(0, int(start_time * 1000) - buffer_ms)
        end_ms = min(len(audio), int(end_time * 1000) + buffer_ms)
        
        # Clip the segment
        segment = audio[start_ms:end_ms]
        
        # Normalize to target sample rate if needed
        if segment.frame_rate != self.sample_rate:
            segment = segment.set_frame_rate(self.sample_rate)
        
        return segment
    
    def save_audio_segment(self, segment: AudioSegment, output_path: str) -> bool:
        """
        Save audio segment to file.
        
        Args:
            segment: AudioSegment to save
            output_path: Output file path
            
        Returns:
            Success status
        """
        try:
            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Export with appropriate format
            segment.export(output_path, format=self.audio_format)
            return True
            
        except Exception as e:
            print(f"Error saving audio segment to {output_path}: {e}")
            return False
    
    def process_disfluency_segments(self, audio_path: str, 
                                  disfluency_data: List[Dict],
                                  output_dir: str) -> List[Dict]:
        """
        Process all disfluency segments from an audio file.
        
        Args:
            audio_path: Path to the source audio file
            disfluency_data: List of disfluency detections with timing
            output_dir: Directory to save clipped segments
            
        Returns:
            List of processed segments with file paths
        """
        results = []
        
        # Load the audio file
        try:
            audio, metadata = self.load_audio(audio_path)
            print(f"Loaded audio: {audio_path}")
            print(f"Duration: {metadata['duration']:.2f}s, Sample rate: {metadata['sample_rate']}Hz")
            
        except Exception as e:
            print(f"Failed to load audio {audio_path}: {e}")
            return results
        
        # Get base filename for naming segments
        base_name = Path(audio_path).stem
        
        # Process each disfluency segment
        for idx, segment_data in enumerate(disfluency_data):
            try:
                # Extract timing information
                start_time = segment_data.get('start_time', 0)
                end_time = segment_data.get('end_time', start_time + 1)  # Default 1 second
                recording_id = segment_data.get('recording_id', base_name)
                
                # Process each disfluency in the segment
                for disfluency_idx, disfluency in enumerate(segment_data.get('disfluencies', [])):
                    # Generate output filename
                    disfluency_type = disfluency['type']
                    output_filename = f"{recording_id}_segment_{idx:03d}_disfluency_{disfluency_idx:03d}_{disfluency_type}.{self.audio_format}"
                    output_path = os.path.join(output_dir, disfluency_type, output_filename)
                    
                    # Clip the audio segment
                    segment = self.clip_audio_segment(audio, start_time, end_time)
                    
                    # Save the segment
                    if self.save_audio_segment(segment, output_path):
                        result = {
                            'recording_id': recording_id,
                            'segment_index': idx,
                            'disfluency_index': disfluency_idx,
                            'disfluency_type': disfluency_type,
                            'matched_text': disfluency['matched_text'],
                            'pattern': disfluency['pattern'],
                            'start_time': start_time,
                            'end_time': end_time,
                            'duration': end_time - start_time,
                            'audio_file_path': output_path,
                            'original_audio': audio_path
                        }
                        results.append(result)
                        print(f"Saved: {output_filename}")
                    else:
                        print(f"Failed to save: {output_filename}")
                        
            except Exception as e:
                print(f"Error processing segment {idx}: {e}")
                continue
        
        return results
    
    def batch_process_audio_files(self, audio_files: List[str], 
                                disfluency_results: List[List[Dict]],
                                output_base_dir: str) -> List[Dict]:
        """
        Process multiple audio files with their disfluency detection results.
        
        Args:
            audio_files: List of audio file paths
            disfluency_results: List of disfluency detection results for each file
            output_base_dir: Base directory for output files
            
        Returns:
            Combined list of all processed segments
        """
        all_results = []
        
        for audio_file, disfluency_data in zip(audio_files, disfluency_results):
            print(f"\nProcessing: {audio_file}")
            
            # Create output directory for this recording
            recording_name = Path(audio_file).stem
            output_dir = os.path.join(output_base_dir, recording_name)
            
            # Process this audio file
            results = self.process_disfluency_segments(
                audio_file, disfluency_data, output_dir
            )
            
            all_results.extend(results)
            print(f"Processed {len(results)} disfluency segments from {audio_file}")
        
        return all_results
    
    def create_audio_summary(self, results: List[Dict]) -> Dict:
        """Create summary statistics of processed audio segments."""
        summary = {
            'total_segments': len(results),
            'by_type': {},
            'total_duration': 0,
            'recordings_processed': set()
        }
        
        for result in results:
            # Count by type
            disfluency_type = result['disfluency_type']
            if disfluency_type not in summary['by_type']:
                summary['by_type'][disfluency_type] = 0
            summary['by_type'][disfluency_type] += 1
            
            # Add duration
            summary['total_duration'] += result['duration']
            
            # Track recordings
            summary['recordings_processed'].add(result['recording_id'])
        
        summary['recordings_processed'] = len(summary['recordings_processed'])
        return summary

# Example usage
if __name__ == "__main__":
    # Initialize segmenter
    segmenter = AudioSegmenter()
    
    # Example data structure
    sample_disfluency_data = [
        {
            'recording_id': 'hindi_audio_001',
            'start_time': 10.5,
            'end_time': 12.0,
            'disfluencies': [
                {
                    'type': 'filled_pause',
                    'matched_text': 'उम्',
                    'pattern': 'उम्'
                }
            ]
        }
    ]
    
    # This would be called with actual audio file and detection results
    print("Audio Segmenter initialized successfully!")
    print("Use process_disfluency_segments() or batch_process_audio_files() to process your data.")