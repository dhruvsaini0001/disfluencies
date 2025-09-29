# Hindi Speech Disfluency Detection and Segmentation

This project provides a complete pipeline for detecting speech disfluencies in Hindi audio recordings and creating a structured dataset of segmented disfluency clips.

## Overview

The system processes 10 hours of Hindi audio with transcriptions to:
1. **Detect disfluencies** using pattern matching with provided disfluency lists
2. **Segment audio** clips containing only the disfluency occurrences  
3. **Generate structured dataset** with metadata in CSV format

## Files Structure

```
joshtalkQ3/
├── Speech Disfluencies List - Sheet1.csv    # Input: Disfluency patterns
├── disfluency_detector.py                   # Core: Disfluency detection logic
├── audio_segmenter.py                       # Core: Audio clipping functionality
├── main_pipeline.py                         # Main: Complete processing pipeline
├── disfluency_dataset_template.csv          # Output: Expected CSV format
├── requirements.txt                         # Dependencies
├── README.md                                # This file
└── example_usage.py                         # Usage demonstration
```

## Methodology Summary

### Disfluency Detection
- **Pattern Matching**: Uses the provided list of Hindi disfluencies (fillers, repetitions, false starts, prolongations, hesitations)
- **Text Processing**: Normalizes transcription text and applies regex-based detection
- **Categories Detected**:
  - **Filled Pauses**: अं, उम्, हम्म, etc.
  - **Repetitions**: मैं-मैं, वो-वो, etc.
  - **False Starts**: जा—, कर—, etc.
  - **Prolongations**: अच्छ्छ्छा, हम्म्म, etc.
  - **Self-Corrections**: कल—, नहीं—, etc.

### Audio Clipping
- **Timestamp-based**: Extracts segments using start/end timestamps from transcription
- **Buffer Addition**: Adds small buffer (100ms) before/after for context
- **Format Standardization**: Normalizes to 16kHz WAV format
- **Libraries**: Uses `pydub` and `librosa` for robust audio processing

### Preprocessing/Normalization
- **Audio**: Consistent sample rate (16kHz), format (WAV)
- **Text**: Lowercasing, whitespace normalization
- **Timing**: Validation of segment timestamps
- **Quality**: Clips trimmed to disfluency events only

## Installation

1. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

2. **Install FFmpeg (for audio processing):**
   - Windows: Download from https://ffmpeg.org/download.html
   - Linux: `sudo apt-get install ffmpeg`
   - Mac: `brew install ffmpeg`

## Usage

### Option 1: Command Line Interface

```bash
python main_pipeline.py --audio-dir /path/to/audio/files --transcription-dir /path/to/transcription/files --output-dir output
```

### Option 2: Python Script

```python
from main_pipeline import DisfluencyDatasetProcessor

# Initialize processor
processor = DisfluencyDatasetProcessor("Speech Disfluencies List - Sheet1.csv", "output")

# Process dataset
outputs = processor.run_complete_pipeline("audio_directory", "transcription_directory")

print("Generated files:", outputs)
```

## Input Data Format

### Audio Files
- **Formats**: WAV, MP3, FLAC, M4A
- **Quality**: Any sample rate (will be normalized to 16kHz)
- **Naming**: Consistent with transcription files

### Transcription Files (JSON format)
```json
[
  {
    "recording_id": "hindi_audio_001",
    "segment_id": "seg_001",
    "start_time": 10.5,
    "end_time": 15.2,
    "text": "मैं मैं सोच रहा था कि उम् ये काम अच्छ्छ्छा है"
  }
]
```

### Transcription Files (CSV format)
```csv
recording_id,segment_id,start_time,end_time,text
hindi_audio_001,seg_001,10.5,15.2,मैं मैं सोच रहा था कि उम् ये काम अच्छ्छ्छा है
```

## Output Dataset Schema

The generated CSV file contains these columns:

| Column | Description |
|--------|-------------|
| **Disfluency Type** | Category: filled_pause, repetition, false_start, prolongation, self_correction |
| **Audio Clip Link** | Path to the segmented audio file |
| **Recording ID** | Original recording identifier |
| **Segment Start Time** | Start timestamp (seconds) |
| **Segment End Time** | End timestamp (seconds) |
| **Duration (seconds)** | Length of the disfluency clip |
| **Transcription Snippet** | Text of the disfluency |
| **Detected Pattern** | Matching pattern from disfluency list |
| **Original Audio File** | Source audio file path |
| **Segment Index** | Position in original recording |
| **Processing Date** | When the clip was processed |

## Output Directory Structure

```
output/
├── disfluency_dataset.csv              # Main output CSV
├── audio_segments/                     # Segmented audio files
│   ├── filled_pause/
│   ├── repetition/
│   ├── false_start/
│   ├── prolongation/
│   └── self_correction/
├── reports/
│   └── processing_summary.md           # Statistics and summary
└── logs/
    └── processing_log.json             # Detailed processing log
```

## Example Output

Sample rows from the generated dataset:

```csv
Disfluency Type,Audio Clip Link,Recording ID,Segment Start Time,Segment End Time,Duration (seconds),Transcription Snippet
filled_pause,output/audio_segments/filled_pause/hindi_audio_001_segment_001_disfluency_001_filled_pause.wav,hindi_audio_001,10.5,12.0,1.5,उम्
repetition,output/audio_segments/repetition/hindi_audio_001_segment_002_disfluency_001_repetition.wav,hindi_audio_001,15.2,17.8,2.6,मैं-मैं
```

## Key Features

- ✅ **Comprehensive Detection**: Covers all 5 major disfluency categories
- ✅ **Robust Audio Processing**: Handles multiple formats with fallback options
- ✅ **Structured Output**: CSV format ready for analysis and modeling
- ✅ **Quality Control**: Validation and error handling throughout
- ✅ **Detailed Reporting**: Statistics and processing logs
- ✅ **Scalable**: Designed for large datasets (10+ hours)

## Performance Notes

- **Processing Speed**: ~1-2x real-time (depends on CPU and storage)
- **Memory Usage**: Optimized for streaming processing of large files
- **Storage**: Output clips typically 1-3 seconds each (~50-150KB per clip)

## Troubleshooting

1. **FFmpeg not found**: Install FFmpeg and ensure it's in your PATH
2. **Import errors**: Run `pip install -r requirements.txt`
3. **Audio format issues**: Try converting to WAV first
4. **Memory issues**: Process files in smaller batches

## Future Enhancements

- [ ] Machine learning model for automatic disfluency detection
- [ ] Real-time processing capabilities
- [ ] Support for other Indian languages
- [ ] Integration with speech recognition APIs
- [ ] Advanced acoustic feature analysis

## Contact

For questions or issues, please refer to the project documentation or create an issue in the repository.