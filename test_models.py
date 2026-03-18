#!/usr/bin/env python3
"""
Test script for Web API models.

This script validates that all Pydantic models are correctly defined
and can be instantiated, serialized, and validated.

Usage:
    python test_models.py
"""

import sys
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_request_models():
    """Test all request models."""
    print("Testing Request Models...")
    print("=" * 60)

    from web_api.models import (
        QueryRequest,
        DocumentUploadRequest,
        IndexRequest,
        IndexAction
    )

    # Test QueryRequest
    try:
        query_req = QueryRequest(
            query="What is the vacation policy?",
            theme="hr_policies",
            max_chunks=5,
            session_id="test_session"
        )
        print("✓ QueryRequest: Valid")
        print(f"  Query: {query_req.query}")
        print(f"  Theme: {query_req.theme}")
        print(f"  JSON: {query_req.model_dump_json()[:100]}...")
    except Exception as e:
        print(f"✗ QueryRequest: {e}")
        return False

    # Test DocumentUploadRequest
    try:
        doc_req = DocumentUploadRequest(
            filename="handbook.pdf",
            theme="hr_policies",
            metadata={"department": "HR"}
        )
        print("\n✓ DocumentUploadRequest: Valid")
        print(f"  Filename: {doc_req.filename}")
        print(f"  Theme: {doc_req.theme}")
    except Exception as e:
        print(f"\n✗ DocumentUploadRequest: {e}")
        return False

    # Test IndexRequest - List action
    try:
        index_req = IndexRequest(
            action=IndexAction.LIST,
            limit=100,
            offset=0
        )
        print("\n✓ IndexRequest (list): Valid")
        print(f"  Action: {index_req.action}")
    except Exception as e:
        print(f"\n✗ IndexRequest (list): {e}")
        return False

    # Test IndexRequest - Delete action (should validate document_id)
    try:
        index_req = IndexRequest(
            action=IndexAction.DELETE,
            document_id="doc_123"
        )
        print("✓ IndexRequest (delete): Valid")
    except Exception as e:
        print(f"✗ IndexRequest (delete): {e}")
        return False

    # Test validation - empty query should fail
    try:
        invalid_req = QueryRequest(query="   ")
        print("\n✗ Validation: Empty query should fail but passed")
        return False
    except Exception:
        print("\n✓ Validation: Empty query correctly rejected")

    print("\n" + "=" * 60)
    print("✓ All Request Model Tests Passed!\n")
    return True


def test_response_models():
    """Test all response models."""
    print("Testing Response Models...")
    print("=" * 60)

    from web_api.models import (
        QueryResponse,
        DocumentUploadResponse,
        IndexResponse,
        HealthCheckResponse,
        Citation,
        DocumentInfo,
        CollectionStats,
        ResponseStatus
    )

    # Test Citation
    try:
        citation = Citation(
            document_id="doc_123",
            filename="handbook.pdf",
            page_number=5,
            similarity_score=0.89
        )
        print("✓ Citation: Valid")
    except Exception as e:
        print(f"✗ Citation: {e}")
        return False

    # Test QueryResponse
    try:
        query_resp = QueryResponse(
            answer="The company provides 15 days of vacation.",
            citations=[citation],
            chunks_used=3,
            status=ResponseStatus.SUCCESS
        )
        print("✓ QueryResponse: Valid")
        print(f"  Answer length: {len(query_resp.answer)}")
        print(f"  Citations: {len(query_resp.citations)}")
    except Exception as e:
        print(f"✗ QueryResponse: {e}")
        return False

    # Test DocumentUploadResponse
    try:
        upload_resp = DocumentUploadResponse(
            document_id="doc_123",
            status=ResponseStatus.SUCCESS,
            chunks_created=42,
            processing_time=5.67,
            file_size_bytes=1024000
        )
        print("\n✓ DocumentUploadResponse: Valid")
        print(f"  Document ID: {upload_resp.document_id}")
        print(f"  Chunks: {upload_resp.chunks_created}")
    except Exception as e:
        print(f"\n✗ DocumentUploadResponse: {e}")
        return False

    # Test DocumentInfo
    try:
        doc_info = DocumentInfo(
            document_id="doc_123",
            filename="handbook.pdf",
            theme="hr_policies"
        )
        print("\n✓ DocumentInfo: Valid")
    except Exception as e:
        print(f"\n✗ DocumentInfo: {e}")
        return False

    # Test CollectionStats
    try:
        stats = CollectionStats(
            collection_name="knowledge_base",
            total_chunks=1250,
            unique_documents=30,
            distance_metric="cosine"
        )
        print("✓ CollectionStats: Valid")
    except Exception as e:
        print(f"✗ CollectionStats: {e}")
        return False

    # Test IndexResponse
    try:
        index_resp = IndexResponse(
            status=ResponseStatus.SUCCESS,
            action="list",
            documents=[doc_info],
            count=1
        )
        print("✓ IndexResponse: Valid")
    except Exception as e:
        print(f"✗ IndexResponse: {e}")
        return False

    # Test HealthCheckResponse
    try:
        health_resp = HealthCheckResponse(
            status="healthy",
            version="1.0.0",
            services={"vector_db": "connected"}
        )
        print("✓ HealthCheckResponse: Valid")
    except Exception as e:
        print(f"✗ HealthCheckResponse: {e}")
        return False

    print("\n" + "=" * 60)
    print("✓ All Response Model Tests Passed!\n")
    return True


def test_json_serialization():
    """Test JSON serialization and deserialization."""
    print("Testing JSON Serialization...")
    print("=" * 60)

    from web_api.models import QueryRequest, QueryResponse, Citation

    # Create and serialize request
    request = QueryRequest(
        query="Test query",
        theme="test",
        max_chunks=5
    )

    try:
        # Serialize to JSON
        json_str = request.model_dump_json()
        print("✓ Request serialization to JSON")

        # Deserialize from JSON
        request_copy = QueryRequest.model_validate_json(json_str)
        print("✓ Request deserialization from JSON")

        # Verify data integrity
        assert request.query == request_copy.query
        print("✓ Data integrity preserved")

    except Exception as e:
        print(f"✗ JSON serialization: {e}")
        return False

    # Test response with nested models
    response = QueryResponse(
        answer="Test answer",
        citations=[
            Citation(
                document_id="doc_1",
                filename="test.pdf",
                similarity_score=0.95
            )
        ],
        chunks_used=3
    )

    try:
        json_str = response.model_dump_json()
        response_copy = QueryResponse.model_validate_json(json_str)
        assert len(response.citations) == len(response_copy.citations)
        print("✓ Nested model serialization")

    except Exception as e:
        print(f"✗ Nested serialization: {e}")
        return False

    print("\n" + "=" * 60)
    print("✓ All Serialization Tests Passed!\n")
    return True


def print_model_schemas():
    """Print JSON schemas for all models."""
    print("Model JSON Schemas...")
    print("=" * 60)

    from web_api.models import QueryRequest, QueryResponse

    print("\nQueryRequest Schema:")
    print(json.dumps(QueryRequest.model_json_schema(), indent=2)[:500] + "...")

    print("\nQueryResponse Schema:")
    print(json.dumps(QueryResponse.model_json_schema(), indent=2)[:500] + "...")

    print("\n" + "=" * 60)


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Web API Models Test Suite")
    print("=" * 60 + "\n")

    tests = [
        ("Request Models", test_request_models),
        ("Response Models", test_response_models),
        ("JSON Serialization", test_json_serialization),
    ]

    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ {test_name} crashed: {e}")
            results.append((test_name, False))

    # Print summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    all_passed = True
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")
        if not result:
            all_passed = False

    print("=" * 60)

    if all_passed:
        print("\n✅ ALL TESTS PASSED - Models are ready!")
        print_model_schemas()
        return 0
    else:
        print("\n❌ SOME TESTS FAILED - Please fix the models")
        return 1


if __name__ == "__main__":
    sys.exit(main())
