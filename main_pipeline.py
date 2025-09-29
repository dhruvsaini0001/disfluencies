"""
Main Processing Pipeline for Hindi Speech Disfluency Detection and Segmentation

This script combines disfluency detection and audio segmentation into a complete workflow.
It processes the 10-hour Hindi audio dataset to create a structured disfluency dataset.
"""

import os
import json
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
import argparse
from datetime import datetime

# Import our custom modules
from disfluency_detector import HindiDisfluencyDetector
from audio_segmenter import AudioSegmenter

class DisfluencyDatasetProcessor:
    def __init__(self, disfluency_list_path: str, output_base_dir: str = "output"):
        """
        Initialize the complete processing pipeline.
        
        Args:
            disfluency_list_path: Path to CSV file with disfluency patterns
            output_base_dir: Base directory for all outputs
        """
        self.detector = HindiDisfluencyDetector(disfluency_list_path)
        self.segmenter = AudioSegmenter()
        self.output_base_dir = output_base_dir
        self.processing_log = []
        
        # Create output directory structure
        self.setup_output_directories()
    
    def setup_output_directories(self):
        """Create necessary output directories."""
        dirs_to_create = [
            self.output_base_dir,
            os.path.join(self.output_base_dir, "audio_segments"),
            os.path.join(self.output_base_dir, "audio_segments", "filled_pause"),
            os.path.join(self.output_base_dir, "audio_segments", "repetition"), 
            os.path.join(self.output_base_dir, "audio_segments", "false_start"),
            os.path.join(self.output_base_dir, "audio_segments", "prolongation"),
            os.path.join(self.output_base_dir, "audio_segments", "self_correction"),
            os.path.join(self.output_base_dir, "reports"),
            os.path.join(self.output_base_dir, "logs")
        ]
        
        for dir_path in dirs_to_create:
            os.makedirs(dir_path, exist_ok=True)
            print(f"Created directory: {dir_path}")
    
    def load_transcription_data(self, transcription_file: str) -> List[Dict]:
        """
        Load transcription data from various formats.
        
        Expected format for each segment:
        {
            'recording_id': 'hindi_audio_001',
            'segment_id': 'seg_001', 
            'start_time': 10.5,
            'end_time': 15.2,
            'text': 'मैं मैं सोच रहा था कि उम् ये काम...'
        }
        """
        file_ext = Path(transcription_file).suffix.lower()
        
        try:
            if file_ext == '.json':
                with open(transcription_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            elif file_ext == '.csv':
                df = pd.read_csv(transcription_file)
                data = df.to_dict('records')
            else:
                raise ValueError(f"Unsupported file format: {file_ext}")
            
            print(f"Loaded {len(data)} transcription segments from {transcription_file}")
            return data
            
        except Exception as e:
            print(f"Error loading transcription data: {e}")
            return []
    
    def validate_transcription_data(self, data: List[Dict]) -> List[Dict]:
        """Validate and clean transcription data."""
        valid_data = []
        required_fields = ['recording_id', 'start_time', 'end_time', 'text']
        
        for idx, segment in enumerate(data):
            # Check required fields
            if all(field in segment for field in required_fields):
                # Ensure timing is valid
                if segment['end_time'] > segment['start_time']:
                    valid_data.append(segment)
                else:
                    print(f"Warning: Invalid timing in segment {idx}")
            else:
                missing = [f for f in required_fields if f not in segment]
                print(f"Warning: Segment {idx} missing fields: {missing}")
        
        print(f"Validated {len(valid_data)} segments out of {len(data)}")
        return valid_data
    
    def process_single_recording(self, audio_file: str, transcription_data: List[Dict]) -> List[Dict]:
        """
        Process a single audio recording with its transcription segments.
        
        Args:
            audio_file: Path to the audio file
            transcription_data: List of transcription segments for this recording
            
        Returns:
            List of processed disfluency segments with audio file paths
        """
        print(f"\nProcessing recording: {Path(audio_file).name}")
        
        # Step 1: Detect disfluencies in transcription segments
        segments_with_disfluencies = self.detector.process_transcription_file(transcription_data)
        
        if not segments_with_disfluencies:
            print("No disfluencies detected in this recording.")
            return []
        
        print(f"Found disfluencies in {len(segments_with_disfluencies)} segments")
        
        # Step 2: Clip audio segments 
        output_dir = os.path.join(self.output_base_dir, "audio_segments")
        processed_segments = self.segmenter.process_disfluency_segments(
            audio_file, segments_with_disfluencies, output_dir
        )
        
        # Log processing results
        self.processing_log.append({
            'audio_file': audio_file,
            'segments_processed': len(segments_with_disfluencies),
            'audio_clips_created': len(processed_segments),
            'timestamp': datetime.now().isoformat()
        })
        
        return processed_segments
    
    def process_dataset(self, audio_files: List[str], transcription_files: List[str]) -> pd.DataFrame:
        """
        Process the complete dataset.
        
        Args:
            audio_files: List of audio file paths
            transcription_files: List of transcription file paths (should match audio files)
            
        Returns:
            DataFrame with all detected disfluencies and their audio segments
        """
        all_results = []
        
        print(f"Processing {len(audio_files)} audio files...")
        
        for audio_file, transcription_file in zip(audio_files, transcription_files):
            try:
                # Load transcription data
                transcription_data = self.load_transcription_data(transcription_file)
                if not transcription_data:
                    continue
                
                # Validate data
                transcription_data = self.validate_transcription_data(transcription_data)
                if not transcription_data:
                    continue
                
                # Process this recording
                results = self.process_single_recording(audio_file, transcription_data)
                all_results.extend(results)
                
            except Exception as e:
                print(f"Error processing {audio_file}: {e}")
                continue
        
        # Convert to DataFrame
        if all_results:
            df = pd.DataFrame(all_results)
            print(f"\nTotal processing complete: {len(all_results)} disfluency segments created")
        else:
            print("No disfluencies were processed successfully.")
            df = pd.DataFrame()
        
        return df
    
    def create_output_csv(self, df: pd.DataFrame) -> str:
        """Create the structured CSV output with the required schema."""
        if df.empty:
            print("No data to export to CSV")
            return ""
        
        # Prepare the output DataFrame with required schema
        output_data = []
        
        for _, row in df.iterrows():
            output_data.append({
                'Disfluency Type': row['disfluency_type'],
                'Audio Clip Link': row['audio_file_path'],
                'Recording ID': row['recording_id'], 
                'Segment Start Time': row['start_time'],
                'Segment End Time': row['end_time'],
                'Duration (seconds)': row['duration'],
                'Transcription Snippet': row['matched_text'],
                'Detected Pattern': row['pattern'],
                'Original Audio File': row['original_audio'],
                'Segment Index': row['segment_index'],
                'Processing Date': datetime.now().isoformat()
            })
        
        output_df = pd.DataFrame(output_data)
        
        # Save to CSV
        csv_path = os.path.join(self.output_base_dir, "disfluency_dataset.csv")
        output_df.to_csv(csv_path, index=False, encoding='utf-8')
        
        print(f"Output CSV saved to: {csv_path}")
        return csv_path
    
    def generate_summary_report(self, df: pd.DataFrame) -> str:
        """Generate a comprehensive summary report."""
        if df.empty:
            return ""
        
        # Calculate statistics
        total_clips = len(df)
        total_duration = df['duration'].sum()
        
        type_counts = df['disfluency_type'].value_counts()
        recording_counts = df['recording_id'].nunique()
        
        # Detection statistics from detector
        detection_stats = self.detector.get_statistics()
        
        # Audio processing statistics
        audio_summary = self.segmenter.create_audio_summary(df.to_dict('records'))
        
        # Create report
        report = f"""
# Hindi Speech Disfluency Dataset Processing Report

## Overview
- **Processing Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Total Disfluency Clips**: {total_clips}
- **Total Duration**: {total_duration:.2f} seconds ({total_duration/60:.2f} minutes)
- **Recordings Processed**: {recording_counts}

## Disfluency Type Distribution
"""
        
        for disfluency_type, count in type_counts.items():
            percentage = (count / total_clips) * 100
            report += f"- **{disfluency_type}**: {count} clips ({percentage:.1f}%)\n"
        
        report += f"""
## Detection Statistics
- **Filled Pauses**: {detection_stats.get('filled_pause', 0)}
- **Repetitions**: {detection_stats.get('repetition', 0)} 
- **False Starts**: {detection_stats.get('false_start', 0)}
- **Prolongations**: {detection_stats.get('prolongation', 0)}
- **Self-Corrections**: {detection_stats.get('self_correction', 0)}

## Processing Log
"""
        
        for log_entry in self.processing_log:
            report += f"- {log_entry['audio_file']}: {log_entry['segments_processed']} segments → {log_entry['audio_clips_created']} clips\n"
        
        # Save report
        report_path = os.path.join(self.output_base_dir, "reports", "processing_summary.md")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"Summary report saved to: {report_path}")
        return report_path
    
    def run_complete_pipeline(self, audio_directory: str, transcription_directory: str) -> Dict[str, str]:
        """
        Run the complete processing pipeline on a dataset.
        
        Args:
            audio_directory: Directory containing audio files
            transcription_directory: Directory containing transcription files
            
        Returns:
            Dictionary with paths to generated outputs
        """
        # Find matching audio and transcription files
        audio_files = []
        transcription_files = []
        
        audio_extensions = ['.wav', '.mp3', '.flac', '.m4a']
        transcription_extensions = ['.json', '.csv']
        
        for audio_ext in audio_extensions:
            audio_files.extend(Path(audio_directory).glob(f"*{audio_ext}"))
        
        for trans_ext in transcription_extensions:
            transcription_files.extend(Path(transcription_directory).glob(f"*{trans_ext}"))
        
        # Sort files for consistent matching
        audio_files = sorted([str(f) for f in audio_files])
        transcription_files = sorted([str(f) for f in transcription_files])
        
        print(f"Found {len(audio_files)} audio files and {len(transcription_files)} transcription files")
        
        if not audio_files or not transcription_files:
            print("Error: No matching audio or transcription files found")
            return {}
        
        # Process the dataset
        results_df = self.process_dataset(audio_files, transcription_files)
        
        # Generate outputs
        outputs = {}
        
        if not results_df.empty:
            # Create CSV
            outputs['csv'] = self.create_output_csv(results_df)
            
            # Generate report
            outputs['report'] = self.generate_summary_report(results_df)
            
            # Save processing log
            log_path = os.path.join(self.output_base_dir, "logs", "processing_log.json")
            with open(log_path, 'w', encoding='utf-8') as f:
                json.dump(self.processing_log, f, indent=2, ensure_ascii=False)
            outputs['log'] = log_path
        
        return outputs

def main():
    """Command-line interface for the processing pipeline."""
    parser = argparse.ArgumentParser(description="Process Hindi speech dataset for disfluency detection")
    parser.add_argument("--audio-dir", required=True, help="Directory containing audio files")
    parser.add_argument("--transcription-dir", required=True, help="Directory containing transcription files")
    parser.add_argument("--disfluency-list", default="Speech Disfluencies List - Sheet1.csv", 
                       help="CSV file with disfluency patterns")
    parser.add_argument("--output-dir", default="output", help="Output directory")
    
    args = parser.parse_args()
    
    # Initialize processor
    processor = DisfluencyDatasetProcessor(args.disfluency_list, args.output_dir)
    
    # Run pipeline
    outputs = processor.run_complete_pipeline(args.audio_dir, args.transcription_dir)
    
    print("\nProcessing Complete!")
    for output_type, path in outputs.items():
        print(f"{output_type.upper()}: {path}")

if __name__ == "__main__":
    main()