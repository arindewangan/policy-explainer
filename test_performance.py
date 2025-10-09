#!/usr/bin/env python3
"""
Combined RAG Chatbot Performance Analysis & Summary
==================================================

This comprehensive script combines performance testing analysis capabilities
with the latest performance summary data for the RAG chatbot system.

Features:
- Performance data analysis and benchmarking
- Automated report generation
- Current performance metrics and recommendations
- Historical performance tracking

Usage:
    python combined_performance_analysis.py [--input performance_report.json] [--output summary.md]
    python combined_performance_analysis.py --show-current  # Display current performance data
"""

import json
import sys
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
import statistics

# ============================================================================
# CURRENT PERFORMANCE DATA (Latest Test Results)
# ============================================================================

CURRENT_PERFORMANCE_DATA = {
    "timestamp": "2025-10-09T20:03:09.296317",
    "system_info": {
        "cpu_count": 12,
        "memory_total_gb": 31.7
    },
    "summary": {
        "success_rate": 100.0,
        "total_operations": 19,
        "successful_operations": 19,
        "total_duration": 19.53,
        "peak_memory_mb": 843.0
    },
    "metrics": {
        "vector_search_avg": 0.011,
        "text_splitting": 0.00,
        "embedding_generation": 0.11,
        "embedding_per_text": 0.018,
        "vector_storage": 0.11,
        "storage_rate": 56.6,
        "chunks_created": 6,
        "avg_chunk_size": 664,
        "texts_processed": 6,
        "documents_stored": 6,
        "queries_tested": 5,
        "search_min_time": 0.007,
        "search_max_time": 0.024
    },
    "ratings": {
        "vector_search": "excellent",
        "peak_memory": "good",
        "embedding_generation": "excellent",
        "storage_rate": "poor"
    }
}

class PerformanceSummaryGenerator:
    """Generate comprehensive performance summaries and recommendations"""
    
    def __init__(self, report_data: Dict[str, Any]):
        self.data = report_data
        self.benchmarks = self._load_benchmarks()
        
    def _load_benchmarks(self) -> Dict[str, Dict[str, float]]:
        """Load performance benchmarks for comparison"""
        return {
            "excellent": {
                "ai_generation_time": 1.0,
                "vector_search_time": 0.1,
                "end_to_end_time": 2.0,
                "memory_usage_mb": 500,
                "storage_rate_docs_per_sec": 50,
                "embedding_time_per_text": 0.1
            },
            "good": {
                "ai_generation_time": 3.0,
                "vector_search_time": 0.5,
                "end_to_end_time": 5.0,
                "memory_usage_mb": 1000,
                "storage_rate_docs_per_sec": 20,
                "embedding_time_per_text": 0.3
            },
            "acceptable": {
                "ai_generation_time": 5.0,
                "vector_search_time": 1.0,
                "end_to_end_time": 8.0,
                "memory_usage_mb": 2000,
                "storage_rate_docs_per_sec": 10,
                "embedding_time_per_text": 0.5
            },
            "poor": {
                "ai_generation_time": 10.0,
                "vector_search_time": 2.0,
                "end_to_end_time": 15.0,
                "memory_usage_mb": 4000,
                "storage_rate_docs_per_sec": 5,
                "embedding_time_per_text": 1.0
            }
        }
    
    def _get_performance_rating(self, metric_name: str, value: float) -> str:
        """Get performance rating for a specific metric"""
        for rating in ["excellent", "good", "acceptable", "poor"]:
            if metric_name in self.benchmarks[rating]:
                if value <= self.benchmarks[rating][metric_name]:
                    return rating
        return "poor"
    
    def _get_rating_emoji(self, rating: str) -> str:
        """Get emoji for performance rating"""
        emojis = {
            "excellent": "🟢",
            "good": "🟡", 
            "acceptable": "🟠",
            "poor": "🔴"
        }
        return emojis.get(rating, "⚪")
    
    def generate_executive_summary(self) -> str:
        """Generate executive summary of performance"""
        summary = []
        summary.append("# RAG Chatbot Performance Summary")
        summary.append("=" * 50)
        summary.append("")
        
        # Test metadata
        if "timestamp" in self.data:
            summary.append(f"**Test Date:** {self.data['timestamp']}")
        
        if "system_info" in self.data:
            sys_info = self.data["system_info"]
            summary.append(f"**System:** {sys_info.get('cpu_count', 'N/A')} CPUs, {sys_info.get('memory_total_gb', 0):.1f}GB RAM")
        
        summary.append("")
        
        # Overall performance assessment
        if "summary" in self.data:
            s = self.data["summary"]
            summary.append("## 📊 Overall Performance")
            summary.append(f"- **Success Rate:** {s.get('success_rate', 0):.1f}% ({s.get('successful_operations', 0)}/{s.get('total_operations', 0)} operations)")
            summary.append(f"- **Total Test Duration:** {s.get('total_duration', 0):.2f} seconds")
            summary.append(f"- **Peak Memory Usage:** {s.get('peak_memory_mb', 0):.1f} MB")
        
        summary.append("")
        return "\n".join(summary)
    
    def generate_key_metrics(self) -> str:
        """Generate key performance metrics section"""
        metrics = []
        metrics.append("## 🎯 Key Performance Metrics")
        metrics.append("")
        
        if "metrics" in self.data:
            m = self.data["metrics"]
            
            # Vector search performance
            if "vector_search_avg" in m:
                rating = self._get_performance_rating("vector_search_time", m["vector_search_avg"])
                emoji = self._get_rating_emoji(rating)
                metrics.append(f"- **Vector Search:** {m['vector_search_avg']:.3f}s avg {emoji} ({rating.title()})")
            
            # Add other key metrics as available
            if "embedding_per_text" in m:
                rating = self._get_performance_rating("embedding_time_per_text", m["embedding_per_text"])
                emoji = self._get_rating_emoji(rating)
                metrics.append(f"- **Embedding Generation:** {m['embedding_per_text']:.3f}s per text {emoji} ({rating.title()})")
        
        metrics.append("")
        return "\n".join(metrics)
    
    def generate_benchmark_comparison(self) -> str:
        """Generate benchmark comparison table"""
        comparison = []
        comparison.append("## 📈 Performance Benchmarks")
        comparison.append("")
        comparison.append("| Metric | Your Result | Excellent | Good | Acceptable | Rating |")
        comparison.append("|--------|-------------|-----------|------|------------|--------|")
        
        if "metrics" in self.data:
            m = self.data["metrics"]
            
            # Vector Search
            if "vector_search_avg" in m:
                value = m["vector_search_avg"]
                rating = self._get_performance_rating("vector_search_time", value)
                emoji = self._get_rating_emoji(rating)
                comparison.append(f"| Vector Search (s) | {value:.3f} | ≤{self.benchmarks['excellent']['vector_search_time']} | ≤{self.benchmarks['good']['vector_search_time']} | ≤{self.benchmarks['acceptable']['vector_search_time']} | {emoji} {rating.title()} |")
            
            # Peak Memory
            if "peak_memory_mb" in self.data.get("summary", {}):
                value = self.data["summary"]["peak_memory_mb"]
                rating = self._get_performance_rating("memory_usage_mb", value)
                emoji = self._get_rating_emoji(rating)
                comparison.append(f"| Peak Memory (MB) | {value:.0f} | ≤{self.benchmarks['excellent']['memory_usage_mb']} | ≤{self.benchmarks['good']['memory_usage_mb']} | ≤{self.benchmarks['acceptable']['memory_usage_mb']} | {emoji} {rating.title()} |")
            
            # Storage Rate
            if "storage_rate" in m:
                value = m["storage_rate"]
                rating = self._get_performance_rating("storage_rate_docs_per_sec", value)
                emoji = self._get_rating_emoji(rating)
                comparison.append(f"| Storage Rate (docs/s) | {value:.1f} | ≥{self.benchmarks['excellent']['storage_rate_docs_per_sec']} | ≥{self.benchmarks['good']['storage_rate_docs_per_sec']} | ≥{self.benchmarks['acceptable']['storage_rate_docs_per_sec']} | {emoji} {rating.title()} |")
        
        comparison.append("")
        return "\n".join(comparison)
    
    def generate_detailed_analysis(self) -> str:
        """Generate detailed performance analysis"""
        analysis = []
        analysis.append("## 🔍 Detailed Performance Analysis")
        analysis.append("")
        
        if "metrics" in self.data:
            m = self.data["metrics"]
            
            # Document Processing
            analysis.append("### 📄 Document Processing")
            if "text_splitting" in m:
                analysis.append(f"- **Text Splitting:** {m['text_splitting']:.2f}s")
            if "chunks_created" in m:
                analysis.append(f"  - Total chunks created: {m['chunks_created']}")
            if "avg_chunk_size" in m:
                analysis.append(f"  - Average chunk size: {m['avg_chunk_size']} characters")
            
            if "embedding_generation" in m:
                rating = self._get_performance_rating("embedding_time_per_text", m.get("embedding_per_text", 1.0))
                emoji = self._get_rating_emoji(rating)
                analysis.append(f"- **Embedding Generation:** {m['embedding_generation']:.2f}s total {emoji}")
            
            if "texts_processed" in m:
                analysis.append(f"  - Texts processed: {m['texts_processed']}")
            if "embedding_per_text" in m:
                analysis.append(f"  - Average time per text: {m['embedding_per_text']:.3f}s ({self._get_performance_rating('embedding_time_per_text', m['embedding_per_text']).title()})")
            
            analysis.append("")
            
            # Vector Database Operations
            analysis.append("### 🔍 Vector Database Operations")
            if "vector_storage" in m:
                rating = self._get_performance_rating("storage_rate_docs_per_sec", m.get("storage_rate", 0))
                emoji = self._get_rating_emoji(rating)
                analysis.append(f"- **Document Storage:** {m['vector_storage']:.2f}s {emoji}")
            
            if "documents_stored" in m:
                analysis.append(f"  - Documents stored: {m['documents_stored']}")
            if "storage_rate" in m:
                rating = self._get_performance_rating("storage_rate_docs_per_sec", m["storage_rate"])
                analysis.append(f"  - Storage rate: {m['storage_rate']:.1f} docs/sec ({rating.title()})")
            
            analysis.append("- **Similarity Search:**")
            if "vector_search_avg" in m:
                analysis.append(f"  - Average time: {m['vector_search_avg']:.3f}s")
            if "search_min_time" in m:
                analysis.append(f"  - Min time: {m['search_min_time']:.3f}s")
            if "search_max_time" in m:
                analysis.append(f"  - Max time: {m['search_max_time']:.3f}s")
            if "queries_tested" in m:
                analysis.append(f"  - Queries tested: {m['queries_tested']}")
            
            analysis.append("")
            analysis.append("### 🤖 AI Generation Performance")
            analysis.append("")
        
        return "\n".join(analysis)
    
    def generate_recommendations(self) -> str:
        """Generate performance recommendations"""
        recommendations = []
        recommendations.append("## 💡 Performance Recommendations")
        recommendations.append("")
        
        if "metrics" in self.data:
            m = self.data["metrics"]
            
            # Specific recommendations based on performance
            if "storage_rate" in m and m["storage_rate"] < 20:
                recommendations.append("### 🚨 Storage Performance")
                recommendations.append("- Consider optimizing document storage operations")
                recommendations.append("- Implement batch processing for multiple documents")
                recommendations.append("- Review vector database configuration")
                recommendations.append("")
            
            if "vector_search_avg" in m and m["vector_search_avg"] < 0.1:
                recommendations.append("### ✅ Vector Search Optimization")
                recommendations.append("- Vector search performance is excellent!")
                recommendations.append("- Current configuration is optimal")
                recommendations.append("")
        
        # General recommendations
        recommendations.append("### 🚀 General Performance Tips")
        recommendations.append("- Monitor performance metrics in production")
        recommendations.append("- Implement health checks and alerting")
        recommendations.append("- Regular performance testing with realistic data")
        recommendations.append("- Consider CDN for static assets")
        recommendations.append("- Implement proper logging and monitoring")
        recommendations.append("")
        
        return "\n".join(recommendations)
    
    def generate_full_summary(self) -> str:
        """Generate complete performance summary"""
        summary_parts = [
            self.generate_executive_summary(),
            self.generate_key_metrics(),
            self.generate_benchmark_comparison(),
            self.generate_detailed_analysis(),
            self.generate_recommendations()
        ]
        
        # Add footer
        footer = [
            "---",
            "",
            f"*Report generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*",
            "",
            "**Legend:**",
            "- 🟢 Excellent: Top-tier performance",
            "- 🟡 Good: Above average performance", 
            "- 🟠 Acceptable: Meets basic requirements",
            "- 🔴 Poor: Needs optimization"
        ]
        
        summary_parts.append("\n".join(footer))
        return "\n".join(summary_parts)

def display_current_performance():
    """Display the current performance data"""
    print("\n" + "="*60)
    print("🚀 CURRENT RAG CHATBOT PERFORMANCE DATA")
    print("="*60)
    
    generator = PerformanceSummaryGenerator(CURRENT_PERFORMANCE_DATA)
    print(generator.generate_full_summary())

def analyze_performance_file(input_file: str, output_file: str):
    """Analyze performance data from JSON file"""
    try:
        with open(input_file, 'r') as f:
            data = json.load(f)
        
        generator = PerformanceSummaryGenerator(data)
        summary = generator.generate_full_summary()
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(summary)
        
        print(f"✅ Performance summary generated: {output_file}")
        
    except FileNotFoundError:
        print(f"❌ Error: Input file '{input_file}' not found")
        sys.exit(1)
    except json.JSONDecodeError:
        print(f"❌ Error: Invalid JSON in '{input_file}'")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error generating summary: {e}")
        sys.exit(1)

def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Combined RAG Chatbot Performance Analysis & Summary",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python combined_performance_analysis.py --show-current
  python combined_performance_analysis.py --input performance_report.json
  python combined_performance_analysis.py --input data.json --output custom_summary.md
        """
    )
    
    parser.add_argument(
        "--input", "-i",
        default="performance_report.json",
        help="Input JSON file with performance data (default: performance_report.json)"
    )
    
    parser.add_argument(
        "--output", "-o", 
        default="performance_summary.md",
        help="Output markdown file for summary (default: performance_summary.md)"
    )
    
    parser.add_argument(
        "--show-current",
        action="store_true",
        help="Display current performance data"
    )
    
    args = parser.parse_args()
    
    if args.show_current:
        display_current_performance()
    else:
        analyze_performance_file(args.input, args.output)

if __name__ == "__main__":
    main()