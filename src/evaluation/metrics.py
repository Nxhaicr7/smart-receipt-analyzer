"""
Evaluation Metrics for Receipt Analysis Pipeline
================================================
Provides comprehensive metrics for evaluating OCR and pipeline performance.
"""

import time
import json
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict


@dataclass
class OCRMetrics:
    """Metrics for OCR performance evaluation."""
    
    # Accuracy metrics
    character_accuracy: float = 0.0  # Character-level accuracy
    word_accuracy: float = 0.0       # Word-level accuracy
    line_accuracy: float = 0.0       # Line-level accuracy
    
    # Error metrics
    character_error_rate: float = 0.0  # CER
    word_error_rate: float = 0.0       # WER
    
    # Speed metrics
    inference_time: float = 0.0        # seconds
    characters_per_second: float = 0.0
    pages_per_minute: float = 0.0
    
    # Quality metrics
    confidence_score: float = 0.0
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    def __str__(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


class ReceiptEvaluator:
    """
    Evaluator for receipt analysis pipeline.
    
    Provides methods to calculate:
    - OCR accuracy (CER, WER)
    - Detection metrics (IoU, mAP)
    - End-to-end pipeline metrics
    - Field extraction accuracy
    """
    
    def __init__(self):
        self.results = []
        self.aggregate_metrics = defaultdict(list)
    
    @staticmethod
    def levenshtein_distance(s1: str, s2: str) -> int:
        """Calculate Levenshtein (edit) distance between two strings."""
        if len(s1) < len(s2):
            return ReceiptEvaluator.levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    @staticmethod
    def character_error_rate(predicted: str, ground_truth: str) -> float:
        """
        Calculate Character Error Rate (CER).
        
        CER = (Substitutions + Insertions + Deletions) / Total Characters in Ground Truth
        """
        if not ground_truth:
            return 0.0 if not predicted else 1.0
        
        distance = ReceiptEvaluator.levenshtein_distance(predicted, ground_truth)
        return distance / len(ground_truth)
    
    @staticmethod
    def word_error_rate(predicted: str, ground_truth: str) -> float:
        """
        Calculate Word Error Rate (WER).
        
        WER = (Substitutions + Insertions + Deletions) / Total Words in Ground Truth
        """
        pred_words = predicted.split()
        gt_words = ground_truth.split()
        
        if not gt_words:
            return 0.0 if not pred_words else 1.0
        
        distance = ReceiptEvaluator.levenshtein_distance(
            " ".join(pred_words), 
            " ".join(gt_words)
        )
        return distance / len(" ".join(gt_words))
    
    def evaluate_ocr(
        self,
        predicted_text: str,
        ground_truth: str,
        inference_time: float = 0.0
    ) -> OCRMetrics:
        """
        Evaluate OCR output against ground truth.
        
        Args:
            predicted_text: OCR output text
            ground_truth: Ground truth text
            inference_time: Time taken for OCR inference
            
        Returns:
            OCRMetrics object with all calculated metrics
        """
        metrics = OCRMetrics()
        
        # Calculate error rates
        metrics.character_error_rate = self.character_error_rate(predicted_text, ground_truth)
        metrics.word_error_rate = self.word_error_rate(predicted_text, ground_truth)
        
        # Calculate accuracy (1 - error rate)
        metrics.character_accuracy = max(0, 1 - metrics.character_error_rate)
        metrics.word_accuracy = max(0, 1 - metrics.word_error_rate)
        
        # Speed metrics
        metrics.inference_time = inference_time
        if inference_time > 0:
            metrics.characters_per_second = len(predicted_text) / inference_time
            metrics.pages_per_minute = 60 / inference_time  # Assuming 1 image = 1 page
        
        # Store for aggregation
        self.results.append(metrics)
        self.aggregate_metrics["cer"].append(metrics.character_error_rate)
        self.aggregate_metrics["wer"].append(metrics.word_error_rate)
        self.aggregate_metrics["inference_time"].append(inference_time)
        
        return metrics
    
    def evaluate_field_extraction(
        self,
        predicted: Dict,
        ground_truth: Dict,
        fields: List[str] = None
    ) -> Dict:
        """
        Evaluate field extraction accuracy.
        
        Args:
            predicted: Predicted structured data
            ground_truth: Ground truth structured data
            fields: List of fields to evaluate (default: all)
            
        Returns:
            Dictionary with per-field and overall accuracy
        """
        if fields is None:
            fields = ["store_name", "date", "total", "items"]
        
        results = {
            "per_field": {},
            "correct_fields": 0,
            "total_fields": len(fields),
            "field_accuracy": 0.0
        }
        
        for field in fields:
            pred_value = self._get_nested_value(predicted, field)
            gt_value = self._get_nested_value(ground_truth, field)
            
            is_correct = self._compare_values(pred_value, gt_value)
            results["per_field"][field] = {
                "predicted": pred_value,
                "ground_truth": gt_value,
                "correct": is_correct
            }
            
            if is_correct:
                results["correct_fields"] += 1
        
        results["field_accuracy"] = results["correct_fields"] / results["total_fields"]
        
        return results
    
    def _get_nested_value(self, data: Dict, field: str):
        """Get value from nested dictionary using dot notation."""
        keys = field.split(".")
        value = data
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
            else:
                return None
        return value
    
    def _compare_values(self, pred, gt) -> bool:
        """Compare predicted and ground truth values."""
        if pred is None or gt is None:
            return pred == gt
        
        # Normalize strings
        if isinstance(pred, str) and isinstance(gt, str):
            pred = pred.lower().strip()
            gt = gt.lower().strip()
        
        # Numeric comparison with tolerance
        if isinstance(pred, (int, float)) and isinstance(gt, (int, float)):
            return abs(pred - gt) / max(abs(gt), 1) < 0.01  # 1% tolerance
        
        return pred == gt
    
    def get_aggregate_metrics(self) -> Dict:
        """Get aggregated metrics across all evaluations."""
        if not self.results:
            return {}
        
        return {
            "num_samples": len(self.results),
            "mean_cer": np.mean(self.aggregate_metrics["cer"]),
            "std_cer": np.std(self.aggregate_metrics["cer"]),
            "mean_wer": np.mean(self.aggregate_metrics["wer"]),
            "std_wer": np.std(self.aggregate_metrics["wer"]),
            "mean_inference_time": np.mean(self.aggregate_metrics["inference_time"]),
            "total_inference_time": sum(self.aggregate_metrics["inference_time"]),
            "throughput_pages_per_min": 60 / np.mean(self.aggregate_metrics["inference_time"]) if self.aggregate_metrics["inference_time"] else 0
        }
    
    def generate_report(self) -> str:
        """Generate a formatted evaluation report."""
        agg = self.get_aggregate_metrics()
        
        report = [
            "=" * 60,
            "RECEIPT ANALYSIS EVALUATION REPORT",
            "=" * 60,
            "",
            f"Samples Evaluated: {agg.get('num_samples', 0)}",
            "",
            "OCR ACCURACY METRICS",
            "-" * 40,
            f"Character Error Rate (CER): {agg.get('mean_cer', 0):.4f} ± {agg.get('std_cer', 0):.4f}",
            f"Word Error Rate (WER):      {agg.get('mean_wer', 0):.4f} ± {agg.get('std_wer', 0):.4f}",
            f"Character Accuracy:         {(1 - agg.get('mean_cer', 0)) * 100:.2f}%",
            f"Word Accuracy:              {(1 - agg.get('mean_wer', 0)) * 100:.2f}%",
            "",
            "PERFORMANCE METRICS",
            "-" * 40,
            f"Mean Inference Time:  {agg.get('mean_inference_time', 0):.3f}s",
            f"Total Processing Time: {agg.get('total_inference_time', 0):.3f}s",
            f"Throughput:           {agg.get('throughput_pages_per_min', 0):.1f} pages/min",
            "",
            "=" * 60
        ]
        
        return "\n".join(report)
    
    @staticmethod
    def calculate_iou(box1: List[int], box2: List[int]) -> float:
        """
        Calculate Intersection over Union (IoU) between two boxes.
        
        Args:
            box1, box2: Bounding boxes in [x1, y1, x2, y2] format
            
        Returns:
            IoU score (0-1)
        """
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0


def benchmark_ocr(ocr_engine, test_images: List[str], ground_truths: List[str] = None) -> Dict:
    """
    Benchmark OCR engine on a set of test images.
    
    Args:
        ocr_engine: OCR engine instance with extract_text method
        test_images: List of image paths
        ground_truths: Optional list of ground truth texts
        
    Returns:
        Benchmark results dictionary
    """
    evaluator = ReceiptEvaluator()
    results = []
    
    print(f"Benchmarking on {len(test_images)} images...")
    
    for i, image_path in enumerate(test_images):
        print(f"  Processing {i+1}/{len(test_images)}: {image_path}")
        
        # Run OCR
        start = time.time()
        ocr_result = ocr_engine.extract_text(image_path)
        inference_time = time.time() - start
        
        result = {
            "image": image_path,
            "text_length": len(ocr_result.get("text", "")),
            "inference_time": inference_time
        }
        
        # Evaluate against ground truth if available
        if ground_truths and i < len(ground_truths):
            metrics = evaluator.evaluate_ocr(
                ocr_result.get("text", ""),
                ground_truths[i],
                inference_time
            )
            result["metrics"] = metrics.to_dict()
        
        results.append(result)
    
    # Generate report
    report = {
        "num_images": len(test_images),
        "results": results,
        "aggregate": evaluator.get_aggregate_metrics() if ground_truths else {},
        "summary": {
            "total_time": sum(r["inference_time"] for r in results),
            "avg_time": np.mean([r["inference_time"] for r in results]),
            "throughput": len(test_images) / sum(r["inference_time"] for r in results) * 60  # pages/min
        }
    }
    
    print("\n" + evaluator.generate_report())
    
    return report


if __name__ == "__main__":
    # Demo usage
    evaluator = ReceiptEvaluator()
    
    # Test CER/WER calculation
    gt = "TOTAL: 150,000 VND"
    pred = "TOTAL: 150.000 VND"
    
    metrics = evaluator.evaluate_ocr(pred, gt, inference_time=0.5)
    
    print("Sample Evaluation:")
    print(f"  Ground Truth: {gt}")
    print(f"  Predicted:    {pred}")
    print(f"  CER: {metrics.character_error_rate:.4f}")
    print(f"  WER: {metrics.word_error_rate:.4f}")
    print(f"  Character Accuracy: {metrics.character_accuracy * 100:.2f}%")
