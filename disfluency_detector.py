"""
Speech Disfluency Detection Script for Hindi Audio Dataset
Detects various types of disfluencies including fillers, repetitions, false starts, etc.
"""

import pandas as pd
import re
from typing import List, Tuple, Dict
import json

class HindiDisfluencyDetector:
    def __init__(self, disfluency_list_path: str):
        """
        Initialize the detector with the disfluency list CSV file.
        
        Args:
            disfluency_list_path: Path to the CSV file containing disfluency patterns
        """
        self.disfluency_patterns = self._load_disfluency_patterns(disfluency_list_path)
        self.detection_stats = {
            'filled_pause': 0,
            'repetition': 0,
            'false_start': 0,
            'prolongation': 0,
            'self_correction': 0
        }
    
    def _load_disfluency_patterns(self, csv_path: str) -> Dict[str, List[str]]:
        """Load and organize disfluency patterns from CSV file."""
        df = pd.read_csv(csv_path)
        
        patterns = {
            'filled_pause': [],
            'repetition': [],
            'false_start': [],
            'prolongation': [],
            'self_correction': []
        }
        
        # Process each column
        for idx, column in enumerate(df.columns):
            category_map = {
                0: 'filled_pause',
                1: 'repetition', 
                2: 'false_start',
                3: 'prolongation',
                4: 'self_correction'
            }
            
            if idx in category_map:
                category = category_map[idx]
                # Clean and add non-empty patterns
                for value in df[column].dropna():
                    if str(value).strip() and str(value) != 'nan':
                        patterns[category].append(str(value).strip())
        
        return patterns
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text for better pattern matching."""
        # Basic normalization
        text = text.strip()
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text)
        return text
    
    def _detect_filled_pauses(self, text: str) -> List[Tuple[str, int, int]]:
        """Detect filled pauses like 'अं', 'उम्', 'हम्म' etc."""
        detections = []
        
        for pattern in self.disfluency_patterns['filled_pause']:
            # Escape special regex characters
            escaped_pattern = re.escape(pattern)
            matches = re.finditer(escaped_pattern, text, re.IGNORECASE)
            
            for match in matches:
                detections.append((
                    'filled_pause',
                    match.start(),
                    match.end(),
                    match.group(),
                    pattern
                ))
                self.detection_stats['filled_pause'] += 1
        
        return detections
    
    def _detect_repetitions(self, text: str) -> List[Tuple[str, int, int]]:
        """Detect repetitions like 'मैं-मैं', 'वो-वो' etc."""
        detections = []
        
        for pattern in self.disfluency_patterns['repetition']:
            # Handle different repetition formats
            if '-' in pattern:
                # Direct pattern matching for hyphenated repetitions
                escaped_pattern = re.escape(pattern)
                matches = re.finditer(escaped_pattern, text, re.IGNORECASE)
                
                for match in matches:
                    detections.append((
                        'repetition',
                        match.start(),
                        match.end(),
                        match.group(),
                        pattern
                    ))
                    self.detection_stats['repetition'] += 1
            
            # Also check for space-separated repetitions
            if ' ' in pattern:
                words = pattern.split()
                if len(set(words)) < len(words):  # Has repeated words
                    escaped_pattern = re.escape(pattern)
                    matches = re.finditer(escaped_pattern, text, re.IGNORECASE)
                    
                    for match in matches:
                        detections.append((
                            'repetition',
                            match.start(),
                            match.end(),
                            match.group(),
                            pattern
                        ))
                        self.detection_stats['repetition'] += 1
        
        return detections
    
    def _detect_false_starts(self, text: str) -> List[Tuple[str, int, int]]:
        """Detect false starts like 'जा—', 'कर—' etc."""
        detections = []
        
        for pattern in self.disfluency_patterns['false_start']:
            escaped_pattern = re.escape(pattern)
            matches = re.finditer(escaped_pattern, text, re.IGNORECASE)
            
            for match in matches:
                detections.append((
                    'false_start',
                    match.start(),
                    match.end(),
                    match.group(),
                    pattern
                ))
                self.detection_stats['false_start'] += 1
        
        return detections
    
    def _detect_prolongations(self, text: str) -> List[Tuple[str, int, int]]:
        """Detect prolongations like 'अच्छ्छ्छा', 'हम्म्म' etc."""
        detections = []
        
        for pattern in self.disfluency_patterns['prolongation']:
            escaped_pattern = re.escape(pattern)
            matches = re.finditer(escaped_pattern, text, re.IGNORECASE)
            
            for match in matches:
                detections.append((
                    'prolongation',
                    match.start(),
                    match.end(),
                    match.group(),
                    pattern
                ))
                self.detection_stats['prolongation'] += 1
        
        # Also detect patterns with repeated characters (like आाा, ईईई)
        prolongation_regex = r'([अ-ह])\1{2,}|([ा-्])\2{2,}'
        matches = re.finditer(prolongation_regex, text)
        
        for match in matches:
            detections.append((
                'prolongation',
                match.start(),
                match.end(),
                match.group(),
                'auto_detected_prolongation'
            ))
            self.detection_stats['prolongation'] += 1
        
        return detections
    
    def _detect_self_corrections(self, text: str) -> List[Tuple[str, int, int]]:
        """Detect self-corrections like 'कल—', 'नहीं—' etc."""
        detections = []
        
        for pattern in self.disfluency_patterns['self_correction']:
            escaped_pattern = re.escape(pattern)
            matches = re.finditer(escaped_pattern, text, re.IGNORECASE)
            
            for match in matches:
                detections.append((
                    'self_correction',
                    match.start(),
                    match.end(),
                    match.group(),
                    pattern
                ))
                self.detection_stats['self_correction'] += 1
        
        return detections
    
    def detect_disfluencies(self, text: str) -> List[Dict]:
        """
        Detect all types of disfluencies in the given text.
        
        Args:
            text: The transcription text to analyze
            
        Returns:
            List of detected disfluencies with their positions and types
        """
        text = self._normalize_text(text)
        all_detections = []
        
        # Detect each type of disfluency
        detections = []
        detections.extend(self._detect_filled_pauses(text))
        detections.extend(self._detect_repetitions(text))
        detections.extend(self._detect_false_starts(text))
        detections.extend(self._detect_prolongations(text))
        detections.extend(self._detect_self_corrections(text))
        
        # Convert to structured format
        for detection in detections:
            all_detections.append({
                'type': detection[0],
                'start_char': detection[1],
                'end_char': detection[2],
                'matched_text': detection[3],
                'pattern': detection[4]
            })
        
        # Sort by position
        all_detections.sort(key=lambda x: x['start_char'])
        
        return all_detections
    
    def process_transcription_file(self, transcription_data: List[Dict]) -> List[Dict]:
        """
        Process a list of transcription segments and detect disfluencies.
        
        Args:
            transcription_data: List of segments with transcription and timing info
            
        Returns:
            List of segments with detected disfluencies
        """
        results = []
        
        for segment in transcription_data:
            segment_text = segment.get('text', '')
            disfluencies = self.detect_disfluencies(segment_text)
            
            if disfluencies:  # Only include segments with disfluencies
                segment_result = segment.copy()
                segment_result['disfluencies'] = disfluencies
                segment_result['disfluency_count'] = len(disfluencies)
                results.append(segment_result)
        
        return results
    
    def get_statistics(self) -> Dict:
        """Get detection statistics."""
        total = sum(self.detection_stats.values())
        stats = self.detection_stats.copy()
        stats['total'] = total
        return stats
    
    def export_patterns(self, output_path: str):
        """Export loaded patterns for verification."""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.disfluency_patterns, f, ensure_ascii=False, indent=2)

# Example usage and testing
if __name__ == "__main__":
    # Initialize detector
    detector = HindiDisfluencyDetector("Speech Disfluencies List - Sheet1.csv")
    
    # Test with sample text
    sample_text = "मैं मैं सोच रहा था कि उम् ये काम अच्छ्छ्छा है और हम्म्म वो भी ठीक है"
    
    print("Sample text:", sample_text)
    print("\nDetected disfluencies:")
    
    detections = detector.detect_disfluencies(sample_text)
    for detection in detections:
        print(f"- {detection['type']}: '{detection['matched_text']}' at position {detection['start_char']}-{detection['end_char']}")
    
    print(f"\nStatistics: {detector.get_statistics()}")
    
    # Export patterns for verification
    detector.export_patterns("loaded_patterns.json")
    print("\nPatterns exported to 'loaded_patterns.json'")