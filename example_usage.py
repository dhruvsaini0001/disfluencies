"""
Example Usage Script for Hindi Speech Disfluency Detection System

This script demonstrates how to use the disfluency detection and segmentation pipeline
with sample data and various use cases.
"""

import os
import json
from pathlib import Path
from disfluency_detector import HindiDisfluencyDetector
from audio_segmenter import AudioSegmenter
from main_pipeline import DisfluencyDatasetProcessor

def example_1_basic_detection():
    """Example 1: Basic disfluency detection on text"""
    print("=== Example 1: Basic Disfluency Detection ===")
    
    # Initialize detector with the disfluency list
    detector = HindiDisfluencyDetector("Speech Disfluencies List - Sheet1.csv")
    
    # Sample Hindi text with various disfluencies
    sample_texts = [
        "मैं मैं सोच रहा था कि उम् ये काम अच्छ्छ्छा है",
        "वो वो जा— कर रहे हैं और हम्म्म हम भी जाएंगे", 
        "अं जी हाँ नहीं नहीं ये तो ठीक है",
        "आप आप कह रहे थे कि हूँ हूँ हूँ ये सब"
    ]
    
    for i, text in enumerate(sample_texts, 1):
        print(f"\nText {i}: {text}")
        detections = detector.detect_disfluencies(text)
        
        if detections:
            for detection in detections:
                print(f"  → {detection['type']}: '{detection['matched_text']}' (pattern: {detection['pattern']})")
        else:
            print("  → No disfluencies detected")
    
    print(f"\nDetection Statistics: {detector.get_statistics()}")

def example_2_create_sample_data():
    """Example 2: Create sample transcription data for testing"""
    print("\n=== Example 2: Creating Sample Data ===")
    
    # Create sample transcription data
    sample_transcription = [
        {
            "recording_id": "sample_hindi_001",
            "segment_id": "seg_001",
            "start_time": 0.0,
            "end_time": 3.5,
            "text": "नमस्ते मैं मैं आपसे बात करना चाहता हूँ"
        },
        {
            "recording_id": "sample_hindi_001", 
            "segment_id": "seg_002",
            "start_time": 3.5,
            "end_time": 7.2,
            "text": "उम् ये बहुत अच्छ्छ्छा काम है जो आप कर रहे हैं"
        },
        {
            "recording_id": "sample_hindi_001",
            "segment_id": "seg_003", 
            "start_time": 7.2,
            "end_time": 10.8,
            "text": "हम्म्म वो वो भी ठीक है लेकिन हमें और भी चाहिए"
        }
    ]
    
    # Save sample data
    with open("sample_transcription.json", "w", encoding="utf-8") as f:
        json.dump(sample_transcription, f, indent=2, ensure_ascii=False)
    
    print("Sample transcription saved to 'sample_transcription.json'")
    print(f"Created {len(sample_transcription)} sample segments")
    
    return sample_transcription

def example_3_processing_pipeline():
    """Example 3: Demonstrate the complete processing pipeline"""
    print("\n=== Example 3: Complete Processing Pipeline ===")
    
    # Create sample data first
    sample_data = example_2_create_sample_data()
    
    # Initialize the complete processor
    processor = DisfluencyDatasetProcessor(
        disfluency_list_path="Speech Disfluencies List - Sheet1.csv",
        output_base_dir="example_output"
    )
    
    # Process the sample transcription data (without audio for this example)
    segments_with_disfluencies = processor.detector.process_transcription_file(sample_data)
    
    print(f"\nProcessed {len(sample_data)} segments")
    print(f"Found disfluencies in {len(segments_with_disfluencies)} segments")
    
    for i, segment in enumerate(segments_with_disfluencies):
        print(f"\nSegment {i+1} (ID: {segment['segment_id']}):")
        print(f"  Text: {segment['text']}")
        print(f"  Disfluencies found: {segment['disfluency_count']}")
        for j, disfluency in enumerate(segment['disfluencies']):
            print(f"    {j+1}. {disfluency['type']}: '{disfluency['matched_text']}'")

def example_4_pattern_analysis():
    """Example 4: Analyze the loaded disfluency patterns"""
    print("\n=== Example 4: Pattern Analysis ===")
    
    detector = HindiDisfluencyDetector("Speech Disfluencies List - Sheet1.csv")
    
    # Export and analyze patterns
    detector.export_patterns("pattern_analysis.json")
    
    print("Loaded Disfluency Patterns:")
    for category, patterns in detector.disfluency_patterns.items():
        print(f"\n{category.upper()} ({len(patterns)} patterns):")
        # Show first 5 patterns as examples
        for pattern in patterns[:5]:
            print(f"  - {pattern}")
        if len(patterns) > 5:
            print(f"  ... and {len(patterns) - 5} more")

def example_5_usage_instructions():
    """Example 5: Show complete usage instructions"""
    print("\n=== Example 5: Usage Instructions ===")
    
    instructions = """
To use this system with your 10-hour Hindi audio dataset:

1. PREPARE YOUR DATA:
   - Audio files: Place in one directory (e.g., 'audio/')
   - Transcription files: Place in another directory (e.g., 'transcriptions/')
   - Ensure transcription files have timing information (start_time, end_time)

2. RUN THE PIPELINE:
   
   Command line:
   python main_pipeline.py --audio-dir audio/ --transcription-dir transcriptions/ --output-dir results/
   
   Or Python script:
   from main_pipeline import DisfluencyDatasetProcessor
   processor = DisfluencyDatasetProcessor("Speech Disfluencies List - Sheet1.csv", "results")
   outputs = processor.run_complete_pipeline("audio/", "transcriptions/")

3. EXPECTED OUTPUTS:
   - results/disfluency_dataset.csv (main output with all detected disfluencies)
   - results/audio_segments/ (folders with clipped audio files by type)
   - results/reports/processing_summary.md (statistics and summary)
   - results/logs/processing_log.json (detailed processing information)

4. OUTPUT CSV SCHEMA:
   Each row = one disfluency occurrence with:
   - Disfluency Type, Audio Clip Link, Recording ID
   - Segment Start/End Time, Duration, Transcription Snippet
   - Detected Pattern, Original Audio File, etc.
"""
    
    print(instructions)

def run_all_examples():
    """Run all examples in sequence"""
    print("Hindi Speech Disfluency Detection - Example Usage\n")
    
    try:
        example_1_basic_detection()
        example_2_create_sample_data() 
        example_3_processing_pipeline()
        example_4_pattern_analysis()
        example_5_usage_instructions()
        
        print("\n=== All Examples Completed Successfully! ===")
        print("\nGenerated files:")
        files = ["sample_transcription.json", "pattern_analysis.json", "loaded_patterns.json"]
        for file in files:
            if os.path.exists(file):
                print(f"  ✓ {file}")
    
    except Exception as e:
        print(f"Error running examples: {e}")
        print("\nMake sure you have installed the required dependencies:")
        print("pip install -r requirements.txt")

if __name__ == "__main__":
    run_all_examples()