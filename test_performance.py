#!/usr/bin/env python3
"""
Performance Testing for Policy Regulation Explainer RAG System
============================================================

Simplified performance testing script for the RAG chatbot system.
Provides essential performance metrics without unnecessary complexity.

Usage:
    python test_performance.py --test-live     # Run live performance tests
    python test_performance.py --analyze       # Analyze performance data
    python test_performance.py --benchmark     # Run benchmark tests
"""

import json
import sys
import argparse
import time
import psutil
from datetime import datetime
from typing import Dict, List, Any, Optional
import statistics

# Import RAG system components
try:
    from rag_system import PolicyExplainerRAG
    from config import Config
    LIVE_TESTING_AVAILABLE = True
except ImportError:
    LIVE_TESTING_AVAILABLE = False
    print("Warning: Live testing not available - RAG components not found")


class PerformanceTester:
    """Simplified performance testing for RAG system"""
    
    def __init__(self):
        self.rag = None
        self.results = {}
        self.process = psutil.Process()
        
    def initialize_system(self) -> bool:
        """Initialize RAG system for testing"""
        if not LIVE_TESTING_AVAILABLE:
            print("Error: Live testing not available")
            return False
            
        try:
            print("Initializing RAG system...")
            self.rag = PolicyExplainerRAG()
            
            start_time = time.time()
            if not self.rag.initialize_components():
                print("Error: Failed to initialize components")
                return False
                
            if not self.rag.setup_database():
                print("Error: Failed to setup database")
                return False
                
            init_time = time.time() - start_time
            self.results['initialization_time'] = init_time
            print(f"System initialized in {init_time:.2f}s")
            return True
            
        except Exception as e:
            print(f"Error initializing system: {e}")
            return False
    
    def test_document_processing(self) -> bool:
        """Test document processing performance"""
        print("Testing document processing...")
        
        # Use the real test PDF file
        import os
        test_pdf_path = "test_policy.pdf"
        
        if not os.path.exists(test_pdf_path):
            print(f"Error: Test PDF file {test_pdf_path} not found")
            return False
        
        # Create a file-like object from the real PDF
        class TestPDFFile:
            def __init__(self, filepath):
                self.name = os.path.basename(filepath)
                with open(filepath, 'rb') as f:
                    self._content = f.read()
                self.size = len(self._content)
            
            def getvalue(self):
                return self._content
        
        test_file = TestPDFFile(test_pdf_path)
        memory_before = self.process.memory_info().rss / 1024 / 1024
        
        start_time = time.time()
        chunks_added = self.rag.process_pdf(test_file)
        processing_time = time.time() - start_time
        
        memory_after = self.process.memory_info().rss / 1024 / 1024
        memory_used = memory_after - memory_before
        
        self.results['document_processing'] = {
            'processing_time': processing_time,
            'chunks_created': chunks_added,
            'memory_used_mb': memory_used,
            'processing_rate': chunks_added / processing_time if processing_time > 0 else 0
        }
        
        print(f"Processed {chunks_added} chunks in {processing_time:.2f}s")
        return chunks_added > 0
    
    def test_query_performance(self) -> bool:
        """Test query processing performance"""
        print("Testing query performance...")
        
        test_queries = [
            "What is this policy about?",
            "What are the terms and conditions?",
            "How do I file a claim?",
            "What is covered?",
            "Who can I contact?"
        ]
        
        query_times = []
        retrieval_times = []
        
        for query in test_queries:
            # Test retrieval
            start_time = time.time()
            relevant_docs = self.rag.retrieve_relevant_chunks(query)
            retrieval_time = time.time() - start_time
            retrieval_times.append(retrieval_time)
            
            if relevant_docs:
                # Test response generation
                start_time = time.time()
                response = self.rag.generate_response(query, relevant_docs)
                generation_time = time.time() - start_time
                
                total_time = retrieval_time + generation_time
                query_times.append(total_time)
        
        if query_times:
            self.results['query_performance'] = {
                'total_queries': len(test_queries),
                'successful_queries': len(query_times),
                'avg_query_time': statistics.mean(query_times),
                'avg_retrieval_time': statistics.mean(retrieval_times),
                'success_rate': len(query_times) / len(test_queries) * 100
            }
            
            print(f"Query performance: {statistics.mean(query_times):.3f}s avg")
            return True
        
        return False
    
    def test_database_performance(self) -> bool:
        """Test database operations performance"""
        print("Testing database performance...")
        
        stats = self.rag.get_database_stats()
        search_times = []
        
        # Test multiple searches
        for _ in range(5):
            start_time = time.time()
            results = self.rag.retrieve_relevant_chunks("test query", k=5)
            search_time = time.time() - start_time
            search_times.append(search_time)
        
        self.results['database_performance'] = {
            'total_documents': stats['total_documents'],
            'avg_search_time': statistics.mean(search_times),
            'searches_per_second': len(search_times) / sum(search_times) if sum(search_times) > 0 else 0
        }
        
        print(f"Database search: {statistics.mean(search_times):.3f}s avg")
        return True
    
    def run_full_test(self) -> Optional[Dict]:
        """Run complete performance test suite"""
        print("Starting performance test...")
        print("-" * 40)
        
        start_time = time.time()
        
        if not self.initialize_system():
            return None
        
        tests_passed = 0
        total_tests = 3
        
        if self.test_document_processing():
            tests_passed += 1
            
        if self.test_query_performance():
            tests_passed += 1
            
        if self.test_database_performance():
            tests_passed += 1
        
        total_time = time.time() - start_time
        memory_info = self.process.memory_info()
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'system_info': {
                'cpu_count': psutil.cpu_count(),
                'memory_total_gb': psutil.virtual_memory().total / (1024**3)
            },
            'summary': {
                'tests_passed': tests_passed,
                'total_tests': total_tests,
                'success_rate': (tests_passed / total_tests) * 100,
                'total_duration': total_time,
                'peak_memory_mb': memory_info.rss / 1024 / 1024
            },
            'details': self.results
        }
        
        print("-" * 40)
        print(f"Test completed: {tests_passed}/{total_tests} passed")
        print(f"Total time: {total_time:.2f}s")
        print(f"Peak memory: {memory_info.rss / 1024 / 1024:.1f}MB")
        
        return results


class PerformanceAnalyzer:
    """Analyze performance data and generate reports"""
    
    def __init__(self, data: Dict[str, Any]):
        self.data = data
        
    def get_performance_rating(self, metric: str, value: float) -> str:
        """Get simple performance rating"""
        thresholds = {
            'query_time': {'excellent': 1.0, 'good': 3.0, 'poor': 5.0},
            'search_time': {'excellent': 0.1, 'good': 0.5, 'poor': 1.0},
            'memory_mb': {'excellent': 500, 'good': 1000, 'poor': 2000}
        }
        
        if metric in thresholds:
            t = thresholds[metric]
            if value <= t['excellent']:
                return 'excellent'
            elif value <= t['good']:
                return 'good'
            elif value <= t['poor']:
                return 'acceptable'
        return 'poor'
    
    def generate_report(self) -> str:
        """Generate performance report"""
        report = []
        report.append("# Performance Test Report")
        report.append(f"Generated: {self.data.get('timestamp', 'Unknown')}")
        report.append("")
        
        # Summary
        if 'summary' in self.data:
            s = self.data['summary']
            report.append("## Summary")
            report.append(f"- Success Rate: {s.get('success_rate', 0):.1f}%")
            report.append(f"- Total Duration: {s.get('total_duration', 0):.2f}s")
            report.append(f"- Peak Memory: {s.get('peak_memory_mb', 0):.1f}MB")
            report.append("")
        
        # Key Metrics
        if 'details' in self.data:
            details = self.data['details']
            report.append("## Key Metrics")
            
            if 'query_performance' in details:
                qp = details['query_performance']
                avg_time = qp.get('avg_query_time', 0)
                rating = self.get_performance_rating('query_time', avg_time)
                report.append(f"- Query Performance: {avg_time:.3f}s ({rating})")
            
            if 'database_performance' in details:
                dp = details['database_performance']
                search_time = dp.get('avg_search_time', 0)
                rating = self.get_performance_rating('search_time', search_time)
                report.append(f"- Search Performance: {search_time:.3f}s ({rating})")
            
            if 'document_processing' in details:
                doc = details['document_processing']
                rate = doc.get('processing_rate', 0)
                report.append(f"- Processing Rate: {rate:.1f} chunks/sec")
        
        return "\n".join(report)


def run_live_test():
    """Run live performance test"""
    if not LIVE_TESTING_AVAILABLE:
        print("Error: Cannot run live test - RAG components not available")
        return
    
    tester = PerformanceTester()
    results = tester.run_full_test()
    
    if results:
        # Display results in terminal only
        print("\n" + "=" * 50)
        print("PERFORMANCE TEST RESULTS")
        print("=" * 50)
        
        analyzer = PerformanceAnalyzer(results)
        report = analyzer.generate_report()
        print(report)


def analyze_performance(input_file: str):
    """Analyze performance data from file"""
    try:
        with open(input_file, 'r') as f:
            data = json.load(f)
        
        analyzer = PerformanceAnalyzer(data)
        report = analyzer.generate_report()
        
        print(report)
        
    except FileNotFoundError:
        print(f"Error: File {input_file} not found")
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON in {input_file}")


def run_benchmark():
    """Run benchmark tests"""
    print("Running benchmark tests...")
    run_live_test()


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Performance testing for RAG system")
    parser.add_argument('--test-live', action='store_true', help='Run live performance tests')
    parser.add_argument('--analyze', help='Analyze performance data from file')
    parser.add_argument('--benchmark', action='store_true', help='Run benchmark tests')
    
    args = parser.parse_args()
    
    if args.test_live:
        run_live_test()
    elif args.analyze:
        analyze_performance(args.analyze)
    elif args.benchmark:
        run_benchmark()
    else:
        # Default: show help and available options
        print("RAG System Performance Testing")
        print("=" * 40)
        print()
        print("Available commands:")
        print("  --test-live    Run live performance tests")
        print("  --analyze FILE Analyze performance data from JSON file")
        print("  --benchmark    Run benchmark tests")
        print()
        print("Examples:")
        print("  python test_performance.py --test-live")
        print("  python test_performance.py --analyze results.json")
        print()
        print("Run 'python test_performance.py --test-live' to test your system.")


if __name__ == "__main__":
    main()