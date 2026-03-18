#!/usr/bin/env python3
"""
Dependency Test Script

This script verifies that all Week 2 dependencies are correctly installed
and can be imported without errors.

Usage:
    python test_dependencies.py
"""

import sys
from typing import List, Tuple

def test_imports() -> List[Tuple[str, bool, str]]:
    """
    Test all critical imports for Week 2 modules.

    Returns:
        List of tuples (module_name, success, error_message)
    """
    results = []

    # Test Core Dependencies
    print("Testing Core Dependencies...")
    tests = [
        ("python-dotenv", "dotenv"),
        ("pydantic", "pydantic"),
        ("typing-extensions", "typing_extensions"),
    ]

    for package_name, import_name in tests:
        try:
            __import__(import_name)
            results.append((package_name, True, ""))
            print(f"  ✓ {package_name}")
        except ImportError as e:
            results.append((package_name, False, str(e)))
            print(f"  ✗ {package_name}: {e}")

    # Test RAG Engine Dependencies
    print("\nTesting RAG Engine Dependencies...")
    tests = [
        ("sentence-transformers", "sentence_transformers"),
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("numpy", "numpy"),
        ("chromadb", "chromadb"),
    ]

    for package_name, import_name in tests:
        try:
            module = __import__(import_name)
            version = getattr(module, "__version__", "unknown")
            results.append((package_name, True, ""))
            print(f"  ✓ {package_name} (version: {version})")
        except ImportError as e:
            results.append((package_name, False, str(e)))
            print(f"  ✗ {package_name}: {e}")

    # Test LLM Client Dependencies
    print("\nTesting LLM Client Dependencies...")
    tests = [
        ("openai", "openai"),
        ("anthropic", "anthropic"),
        ("ollama", "ollama"),
    ]

    for package_name, import_name in tests:
        try:
            module = __import__(import_name)
            version = getattr(module, "__version__", "unknown")
            results.append((package_name, True, ""))
            print(f"  ✓ {package_name} (version: {version})")
        except ImportError as e:
            results.append((package_name, False, str(e)))
            print(f"  ✗ {package_name}: {e}")

    # Test Document Processing Dependencies
    print("\nTesting Document Processing Dependencies...")
    tests = [
        ("pypdf", "pypdf"),
        ("pdfplumber", "pdfplumber"),
    ]

    for package_name, import_name in tests:
        try:
            module = __import__(import_name)
            version = getattr(module, "__version__", "unknown")
            results.append((package_name, True, ""))
            print(f"  ✓ {package_name} (version: {version})")
        except ImportError as e:
            results.append((package_name, False, str(e)))
            print(f"  ✗ {package_name}: {e}")

    # Test Async Dependencies
    print("\nTesting Async Dependencies...")
    tests = [
        ("aiofiles", "aiofiles"),
        ("asyncio", "asyncio"),  # Standard library
    ]

    for package_name, import_name in tests:
        try:
            __import__(import_name)
            results.append((package_name, True, ""))
            print(f"  ✓ {package_name}")
        except ImportError as e:
            results.append((package_name, False, str(e)))
            print(f"  ✗ {package_name}: {e}")

    return results


def test_module_imports():
    """Test that Week 2 modules can be imported."""
    print("\n" + "="*60)
    print("Testing Week 2 Module Imports...")
    print("="*60)

    # Add parent directory to path
    import os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Initial_core")))
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

    modules = [
        "rag_engine.embeddings",
        "rag_engine.vector_store",
        "rag_engine.llm_client",
        "rag_engine.chunking",
        "document_processors.base_processor",
        "document_processors.pdf_processor",
        "knowledge_tools.rag_query_tool",
        "knowledge_tools.document_upload_tool",
        "knowledge_tools.knowledge_index_tool",
    ]

    all_success = True
    for module_name in modules:
        try:
            __import__(module_name)
            print(f"  ✓ {module_name}")
        except Exception as e:
            print(f"  ✗ {module_name}: {e}")
            all_success = False

    return all_success


def main():
    """Main test function."""
    print("="*60)
    print("Week 2 Dependency Test")
    print("="*60)

    # Test package imports
    results = test_imports()

    # Calculate success rate
    total = len(results)
    successful = sum(1 for _, success, _ in results if success)
    failed = total - successful

    print("\n" + "="*60)
    print("Package Import Summary")
    print("="*60)
    print(f"Total packages tested: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    if failed > 0:
        print("\n❌ Some dependencies are missing!")
        print("Install with: pip install -r requirements-week2-minimal.txt")
        print("\nFailed packages:")
        for package, success, error in results:
            if not success:
                print(f"  - {package}")
    else:
        print("\n✅ All dependencies are installed!")

    # Test module imports
    modules_ok = test_module_imports()

    print("\n" + "="*60)
    if failed == 0 and modules_ok:
        print("✅ ALL TESTS PASSED - Week 2 dependencies are ready!")
        print("="*60)
        return 0
    else:
        print("❌ SOME TESTS FAILED - Please install missing dependencies")
        print("="*60)
        return 1


if __name__ == "__main__":
    sys.exit(main())
