"""
Data Format Converter for Hindi Audio Dataset
Converts the existing JSON transcription format to match our pipeline requirements
"""

import json
import os
from pathlib import Path
from typing import List, Dict

def convert_transcription_format(json_file_path: str) -> List[Dict]:
    """
    Convert transcription format from existing format to pipeline format.
    
    Input format:
    {
        "start": 37.54,
        "end": 42.7,
        "speaker_id": 93626,
        "text": "ओके।"
    }
    
    Output format:
    {
        "recording_id": "238079",
        "segment_id": "seg_001", 
        "start_time": 37.54,
        "end_time": 42.7,
        "text": "ओके।"
    }
    """
    
    # Extract recording ID from filename
    recording_id = Path(json_file_path).stem
    
    # Load original data
    with open(json_file_path, 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    
    # Convert format
    converted_data = []
    for idx, segment in enumerate(original_data):
        # Skip segments with REDACTED text
        if segment.get('text') == 'REDACTED':
            continue
            
        converted_segment = {
            'recording_id': recording_id,
            'segment_id': f'seg_{idx:03d}',
            'start_time': segment['start'],
            'end_time': segment['end'],
            'text': segment['text'],
            'speaker_id': segment.get('speaker_id', None)
        }
        converted_data.append(converted_segment)
    
    return converted_data

def convert_all_transcriptions(input_dir: str, output_dir: str):
    """Convert all transcription files in a directory."""
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    json_files = list(input_path.glob('*.json'))
    print(f"Found {len(json_files)} JSON files to convert")
    
    for json_file in json_files:
        try:
            converted_data = convert_transcription_format(str(json_file))
            
            # Save converted data
            output_file = output_path / json_file.name
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(converted_data, f, indent=2, ensure_ascii=False)
            
            print(f"Converted {json_file.name}: {len(converted_data)} segments")
            
        except Exception as e:
            print(f"Error converting {json_file.name}: {e}")
    
    print(f"\nConversion complete! Converted files saved to {output_dir}")

def quick_test_detection(converted_file: str):
    """Quick test of disfluency detection on converted data."""
    
    from disfluency_detector import HindiDisfluencyDetector
    
    # Load converted data
    with open(converted_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Initialize detector
    detector = HindiDisfluencyDetector("Speech Disfluencies List - Sheet1.csv")
    
    # Test detection on a few segments
    disfluency_count = 0
    for segment in data[:10]:  # Test first 10 segments
        text = segment['text']
        detections = detector.detect_disfluencies(text)
        if detections:
            disfluency_count += len(detections)
            print(f"Segment: '{text[:50]}...'")
            for detection in detections:
                print(f"  → {detection['type']}: '{detection['matched_text']}'")
    
    print(f"\nDetected {disfluency_count} disfluencies in first 10 segments")

if __name__ == "__main__":
    # Convert all transcription files
    input_directory = "downloads/transcriptions"
    output_directory = "downloads/transcriptions_converted"
    
    print("Converting transcription format...")
    convert_all_transcriptions(input_directory, output_directory)
    
    # Test detection on one converted file
    test_file = "downloads/transcriptions_converted/238079.json"
    if os.path.exists(test_file):
        print(f"\nTesting disfluency detection on {test_file}...")
        quick_test_detection(test_file)
    else:
        print("Test file not found, skipping detection test")